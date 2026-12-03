"""Liger-Kernel modulated RMSNorm (`LigerModulatedRMSNormFunction`).

Fused AdaLN-style norm: ``y = (1 + scale) * RMSNorm(x) + shift``.
``scale`` / ``shift`` broadcast by row count (per token, per batch, or
global). ``rows_per_modulation == 1`` stores ``dScale`` / ``dShift``;
otherwise the backward accumulates them with ``tl.atomic_add`` into an
fp32 buffer and casts back. Default ``in_place=True`` writes ``dX`` over
``dY``. Distinct from 0022 (plain RMSNorm, no modulation).

Liger-Kernel is imported unmodified from the submodule.
"""
import gc
import inspect
import json
import math
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LIGER_SRC = ROOT / "upstream" / "Liger-Kernel" / "src"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIGER_SRC))

from lab import gpu_guard  # noqa: E402

GPU = gpu_guard.acquire()

import torch  # noqa: E402
import triton  # noqa: E402
from triton.testing import do_bench  # noqa: E402
from liger_kernel.ops.modulated_rms_norm import (  # noqa: E402
    LigerModulatedRMSNormFunction,
    modulated_rms_norm_backward,
    modulated_rms_norm_forward,
)
from liger_kernel.ops.rms_norm import LigerRMSNormFunction  # noqa: E402
from liger_kernel.ops.utils import calculate_settings  # noqa: E402
from liger_kernel.transformers.modulated_rms_norm import LigerModulatedRMSNorm  # noqa: E402

SEED = 0
DEV = "cuda"
EPS = 1e-6
DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
CASTS = ("llama", "gemma", "none")

# (name, B, T, H) — AdaLN shapes. scale is per batch (B, H).
MEM_SHAPES = [
    ("DiT-XL", 2, 1024, 1152),
    ("SD3", 2, 4096, 1536),
    ("Flux", 1, 4096, 3072),
]
BW_HS = [256, 1024, 1536, 2048, 3072, 4096, 4097]
BW_B, BW_T = 2, 2048

torch._dynamo.config.recompile_limit = 64
torch._functorch.config.donated_buffer = False


def fmt(x, digits=4):
    if x is None:
        return "-"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, str):
        return x.splitlines()[0][:160]
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return "nan" if math.isnan(x) else ("inf" if x > 0 else "-inf")
    if isinstance(x, float) and x != 0 and (abs(x) < 1e-3 or abs(x) >= 1e5):
        return f"{x:.{digits - 1}e}"
    if isinstance(x, float):
        return f"{x:.{digits}g}"
    return str(x)


def err_text(exc):
    return f"{type(exc).__name__}: {exc}".splitlines()[0][:300]


def rel(a, b):
    a = a.detach().double()
    b = b.detach().double()
    den = b.norm().clamp_min(1e-300)
    return float((a - b).norm() / den)


def max_abs(a, b=None):
    a = a.detach().double()
    if b is None:
        return float(a.abs().max())
    return float((a - b.detach().double()).abs().max())


def finite_frac(t):
    return float(torch.isfinite(t).float().mean())


def table(headers, rows):
    cells = [[fmt(c) for c in row] for row in rows]
    widths = [len(h) for h in headers]
    for row in cells:
        for i, c in enumerate(row):
            widths[i] = max(widths[i], len(c))
    sep = "| " + " | ".join("-" * w for w in widths) + " |"
    out = ["| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |", sep]
    for row in cells:
        out.append("| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(widths))) + " |")
    return "\n".join(out)


def scrub(obj, depth=0):
    if depth > 8:
        return str(type(obj).__name__)
    if isinstance(obj, dict):
        return {str(k): scrub(v, depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [scrub(v, depth + 1) for v in obj]
    if isinstance(obj, float):
        return round(obj, 8) if math.isfinite(obj) else obj
    if isinstance(obj, (int, str, bool)) or obj is None:
        return obj
    return str(obj)


_PEAK_MIB = 0.0


def cleanup():
    global _PEAK_MIB
    _PEAK_MIB = max(_PEAK_MIB, gpu_guard.peak_memory_mib())
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def randn(shape, dtype, g, scale=1.0):
    return scale * torch.randn(*shape, device=DEV, dtype=dtype, generator=g)


def make_inputs(
    B, T, H, dtype, broadcast, seed, x_scale=1.0, mod_scale=0.1, with_shift=True, with_weight=True
):
    g = torch.Generator(device=DEV)
    g.manual_seed(seed)
    x = randn((B, T, H), dtype, g, x_scale)
    if broadcast == "token":
        sshape = (B, T, H)
    elif broadcast == "batch":
        sshape = (B, H)
    elif broadcast == "global":
        sshape = (H,)
    else:
        raise ValueError(broadcast)
    scale = randn(sshape, dtype, g, mod_scale)
    shift = randn(sshape, dtype, g, mod_scale) if with_shift else None
    w = randn((H,), dtype, g, 1.0) if with_weight else None
    dy = randn((B, T, H), dtype, g, 0.1)
    return x, w, scale, shift, dy


def math_modulated(x, w, scale, shift, eps, offset):
    """Dtype-native modulated RMSNorm. ``1`` and ``eps`` stay in ``x.dtype``."""
    h = x.shape[-1]
    n = x.numel() // h
    xv = x.reshape(n, h)
    sc = scale.reshape(-1, h)
    sr = sc.shape[0]
    rpm = n // sr
    xv = xv.reshape(sr, rpm, h)
    one = torch.ones((), device=x.device, dtype=x.dtype)
    eps_t = torch.tensor(eps, device=x.device, dtype=x.dtype)
    off_t = torch.tensor(float(offset), device=x.device, dtype=x.dtype)
    y = xv * torch.rsqrt(xv.square().mean(dim=-1, keepdim=True) + eps_t)
    if w is not None:
        y = y * (w.reshape(1, 1, h) + off_t)
    y = y * (one + sc.reshape(sr, 1, h))
    if shift is not None:
        y = y + shift.reshape(sr, 1, h)
    return y.reshape(x.shape)


def eager_upcast(x, w, scale, shift, eps, offset):
    dt = x.dtype
    y = math_modulated(
        x.float(),
        None if w is None else w.float(),
        scale.float(),
        None if shift is None else shift.float(),
        eps,
        offset,
    )
    return y.to(dt)


def liger_apply(x, w, scale, shift, eps, offset, casting, in_place):
    return LigerModulatedRMSNormFunction.apply(
        x, w, scale, shift, eps, offset, casting, in_place
    )


def separate_apply(x, w, scale, shift, eps, offset, casting, row_mode):
    """Liger RMSNorm, then ``(1+scale)*y+shift`` in the activation dtype."""
    y = LigerRMSNormFunction.apply(x, w, eps, offset, casting, False, row_mode)
    h = y.shape[-1]
    n = y.numel() // h
    sc = scale.reshape(-1, h)
    sr = sc.shape[0]
    rpm = n // sr
    yv = y.reshape(sr, rpm, h)
    one = torch.ones((), device=y.device, dtype=y.dtype)
    yv = yv * (one + sc.reshape(sr, 1, h))
    if shift is not None:
        yv = yv + shift.reshape(sr, 1, h)
    return yv.reshape(y.shape)


def execute(fn, x, w, scale, shift, dy):
    y = fn(x, w, scale, shift)
    torch.autograd.backward(y, dy)
    return {
        "y": y.detach(),
        "dx": x.grad.detach(),
        "dw": None if w is None else w.grad.detach(),
        "dscale": scale.grad.detach(),
        "dshift": None if shift is None else shift.grad.detach(),
    }


def leaves(x, w, scale, shift, dtype=None):
    def one(t):
        if t is None:
            return None
        z = t.detach()
        if dtype is not None:
            z = z.to(dtype)
        return z.requires_grad_(True)

    return one(x), one(w), one(scale), one(shift)


def run_liger(x, w, scale, shift, dy, eps, offset, casting, in_place):
    xx, ww, ss, hh = leaves(x, w, scale, shift)
    return execute(
        lambda a, b, c, d: liger_apply(a, b, c, d, eps, offset, casting, in_place),
        xx, ww, ss, hh, dy,
    )


def run_upcast(x, w, scale, shift, dy, eps, offset):
    xx, ww, ss, hh = leaves(x, w, scale, shift)
    return execute(lambda a, b, c, d: eager_upcast(a, b, c, d, eps, offset), xx, ww, ss, hh, dy)


def run_dtype(x, w, scale, shift, dy, eps, offset):
    xx, ww, ss, hh = leaves(x, w, scale, shift)
    return execute(lambda a, b, c, d: math_modulated(a, b, c, d, eps, offset), xx, ww, ss, hh, dy)


def run_fp64(x, w, scale, shift, dy, eps, offset):
    xx, ww, ss, hh = leaves(x, w, scale, shift, torch.float64)
    return execute(
        lambda a, b, c, d: math_modulated(a, b, c, d, eps, offset),
        xx, ww, ss, hh, dy.double(),
    )


def run_separate(x, w, scale, shift, dy, eps, offset, casting, row_mode):
    xx, ww, ss, hh = leaves(x, w, scale, shift)
    return execute(
        lambda a, b, c, d: separate_apply(a, b, c, d, eps, offset, casting, row_mode),
        xx, ww, ss, hh, dy,
    )


def pack_vs(got, ref, dtype):
    out = {}
    for key in ("y", "dx", "dw", "dscale", "dshift"):
        g, r = got[key], ref[key]
        if g is None and r is None:
            continue
        if g is None or r is None or g.shape != r.shape:
            out[key + "_shape"] = {
                "got": None if g is None else list(g.shape),
                "ref": None if r is None else list(r.shape),
            }
            continue
        out[key + "_rel"] = rel(g, r)
        out[key + "_max"] = max_abs(g, r)
    if ref["y"] is not None:
        out["y_floor"] = rel(ref["y"].to(dtype), ref["y"])
        out["dx_floor"] = rel(ref["dx"].to(dtype), ref["dx"])
    out["y_finite"] = finite_frac(got["y"])
    out["dx_finite"] = finite_frac(got["dx"])
    return out


def max_pairwise(ts):
    m = 0.0
    for i in range(len(ts)):
        for j in range(i + 1, len(ts)):
            m = max(m, max_abs(ts[i], ts[j]))
    return m


# ---------------------------------------------------------------- 1. numerics
def sec_numerics():
    rows = []
    B, T, H = 2, 32, 128
    cases = []
    for dtype in DTYPES:
        for casting in CASTS:
            offsets = (0.0, 1.0) if casting == "gemma" else (0.0,)
            for offset in offsets:
                for broadcast in ("token", "batch", "global"):
                    cases.append((dtype, casting, offset, broadcast, True, True, H, "grid"))
    cases.append(("bf16", "llama", 0.0, "batch", False, True, H, "no_shift"))
    cases.append(("bf16", "llama", 0.0, "batch", True, False, H, "no_weight"))
    cases.append(("bf16", "llama", 0.0, "batch", True, True, 100, "odd_h"))
    for i, (dtype, casting, offset, broadcast, with_shift, with_weight, width, tag) in enumerate(cases):
        cell = {
            "tag": tag,
            "dtype": dtype,
            "casting": casting,
            "offset": offset,
            "broadcast": broadcast,
            "shift": with_shift,
            "weight": with_weight,
            "H": width,
        }
        try:
            x, w, scale, shift, dy = make_inputs(
                B, T, width, DTYPES[dtype], broadcast, SEED + 100 + i,
                with_shift=with_shift, with_weight=with_weight,
            )
            ref = run_fp64(x, w, scale, shift, dy, EPS, offset)
            got = run_liger(x, w, scale, shift, dy, EPS, offset, casting, False)
            up = run_upcast(x, w, scale, shift, dy, EPS, offset)
            native = run_dtype(x, w, scale, shift, dy, EPS, offset)
            cell["liger"] = pack_vs(got, ref, DTYPES[dtype])
            cell["upcast"] = pack_vs(up, ref, DTYPES[dtype])
            cell["native"] = pack_vs(native, ref, DTYPES[dtype])
            cell["liger_vs_upcast_y"] = rel(got["y"], up["y"])
            cell["liger_vs_upcast_dx"] = rel(got["dx"], up["dx"])
            cell["liger_vs_upcast_dscale"] = rel(got["dscale"], up["dscale"])
            cell["liger_vs_native_y"] = rel(got["y"], native["y"])
        except Exception as exc:
            cell["error"] = err_text(exc)
        rows.append(cell)
        lig = cell.get("liger") or {}
        print(
            "num", tag, dtype, casting, offset, broadcast,
            "y", lig.get("y_rel"), "dx", lig.get("dx_rel"),
            "vs_up", cell.get("liger_vs_upcast_y"),
            cell.get("error", ""),
            flush=True,
        )
        cleanup()
    return {"rows": rows, "shape": [B, T, H]}


# ---------------------------------------------------------------- 2. reduction + broadcast agreement
def sec_reduction():
    rows = []
    # Identical per-token addends would hide atomic order. Random data is in
    # sec_determinism. Here the question is whether the fp32 atomic buffer
    # actually sums T terms before the dtype cast (bf16 atomics would stall).
    for dtype in ("fp16", "bf16", "fp32"):
        B, T, H = 1, 3000, 32
        dt = DTYPES[dtype]
        x = torch.ones(B, T, H, device=DEV, dtype=dt)
        w = torch.ones(H, device=DEV, dtype=dt)
        scale = torch.zeros(B, H, device=DEV, dtype=dt)
        shift = torch.zeros(B, H, device=DEV, dtype=dt)
        dy = torch.ones_like(x)
        cell = {"dtype": dtype, "T": T, "broadcast": "batch", "pattern": "ones"}
        try:
            got = run_liger(x, w, scale, shift, dy, EPS, 0.0, "llama", False)
            ref = run_fp64(x, w, scale, shift, dy, EPS, 0.0)
            cell["y_mean"] = float(got["y"].float().mean())
            cell["dscale_mean"] = float(got["dscale"].float().mean())
            cell["dscale_ref_mean"] = float(ref["dscale"].float().mean())
            cell["dscale_rel"] = rel(got["dscale"], ref["dscale"])
            cell["y_rel"] = rel(got["y"], ref["y"])
            cell["dx_rel"] = rel(got["dx"], ref["dx"])
            rounded = ref["dscale"].to(dt)
            cell["dscale_vs_rounded_ref"] = rel(got["dscale"], rounded)
        except Exception as exc:
            cell["error"] = err_text(exc)
        rows.append(cell)
        print("reduce ones", dtype, cell.get("dscale_mean"), cell.get("dscale_rel"), cell.get("error", ""), flush=True)
        cleanup()

    # Per-token store of the same ones pattern: each dScale entry is one term.
    dt = torch.bfloat16
    B, T, H = 1, 3000, 32
    x = torch.ones(B, T, H, device=DEV, dtype=dt)
    w = torch.ones(H, device=DEV, dtype=dt)
    scale = torch.zeros(B, T, H, device=DEV, dtype=dt)
    shift = torch.zeros(B, T, H, device=DEV, dtype=dt)
    dy = torch.ones_like(x)
    cell = {"dtype": "bf16", "T": T, "broadcast": "token", "pattern": "ones"}
    try:
        got = run_liger(x, w, scale, shift, dy, EPS, 0.0, "llama", False)
        cell["dscale_mean"] = float(got["dscale"].float().mean())
        cell["dscale_max"] = float(got["dscale"].float().abs().max())
    except Exception as exc:
        cell["error"] = err_text(exc)
    rows.append(cell)
    print("reduce token", cell.get("dscale_mean"), cell.get("error", ""), flush=True)
    cleanup()

    agree = []
    for dtype in ("fp32", "bf16", "fp16"):
        B, T, H = 2, 512, 128
        dt = DTYPES[dtype]
        g = torch.Generator(device=DEV)
        g.manual_seed(SEED + 7)
        x = randn((B, T, H), dt, g)
        w = randn((H,), dt, g)
        scale_b = randn((B, H), dt, g, 0.1)
        shift_b = randn((B, H), dt, g, 0.1)
        scale_t = scale_b[:, None, :].expand(B, T, H).contiguous()
        shift_t = shift_b[:, None, :].expand(B, T, H).contiguous()
        dy = randn((B, T, H), dt, g, 0.1)
        cell = {"dtype": dtype, "T": T, "H": H}
        try:
            batch = run_liger(x, w, scale_b, shift_b, dy, EPS, 0.0, "llama", False)
            token = run_liger(x, w, scale_t, shift_t, dy, EPS, 0.0, "llama", False)
            ref = run_fp64(x, w, scale_b, shift_b, dy, EPS, 0.0)
            summed = token["dscale"].float().sum(dim=1)
            cell["y_token_vs_batch"] = rel(token["y"], batch["y"])
            cell["dx_token_vs_batch"] = rel(token["dx"], batch["dx"])
            cell["dscale_sum_vs_batch"] = rel(summed, batch["dscale"].float())
            cell["batch_dscale_rel_fp64"] = rel(batch["dscale"], ref["dscale"])
            cell["token_sum_dscale_rel_fp64"] = rel(summed, ref["dscale"].float())
            cell["batch_dshift_rel_fp64"] = rel(batch["dshift"], ref["dshift"])
            cell["y_rel_fp64"] = rel(batch["y"], ref["y"])
        except Exception as exc:
            cell["error"] = err_text(exc)
        agree.append(cell)
        print("agree", dtype, cell.get("dscale_sum_vs_batch"), cell.get("batch_dscale_rel_fp64"), cell.get("error", ""), flush=True)
        cleanup()
    return {"rows": rows, "agree": agree}


# ---------------------------------------------------------------- 3. determinism
def sec_determinism():
    sm = torch.cuda.get_device_properties(0).multi_processor_count
    specs = [
        ("sm_global", 1, sm, 64, "global", "fp32"),
        ("sm_global_bf16", 1, sm, 64, "global", "bf16"),
        ("batch_fp32", 2, 1024, 256, "batch", "fp32"),
        ("batch_bf16", 2, 1024, 256, "batch", "bf16"),
        ("token_fp32", 2, 128, 128, "token", "fp32"),
        ("token_bf16", 2, 128, 128, "token", "bf16"),
    ]
    rows = []
    repeats = 6
    for name, B, T, H, broadcast, dtype in specs:
        cell = {"case": name, "B": B, "T": T, "H": H, "broadcast": broadcast, "dtype": dtype, "repeats": repeats, "sm": sm}
        try:
            x, w, scale, shift, dy = make_inputs(
                B, T, H, DTYPES[dtype], broadcast, SEED + 21 + H + T
            )
            packs = [
                run_liger(x, w, scale, shift, dy, EPS, 0.0, "llama", False)
                for _ in range(repeats)
            ]
            for key in ("y", "dx", "dw", "dscale", "dshift"):
                cell[key + "_pair"] = max_pairwise([p[key] for p in packs])
            cell["y_equal"] = cell["y_pair"] == 0.0
            cell["dscale_equal"] = cell["dscale_pair"] == 0.0
            cell["dscale_absmax"] = max_abs(packs[0]["dscale"])
            cell["dscale_pair_frac"] = cell["dscale_pair"] / max(cell["dscale_absmax"], 1e-30)
        except Exception as exc:
            cell["error"] = err_text(exc)
        rows.append(cell)
        print("det", name, "dscale", cell.get("dscale_pair"), "dx", cell.get("dx_pair"), cell.get("error", ""), flush=True)
        cleanup()
    return {"rows": rows, "sm": sm}


# ---------------------------------------------------------------- 4. in_place
def sec_inplace():
    info = {}
    try:
        sig = inspect.signature(inspect.unwrap(LigerModulatedRMSNormFunction.forward))
        info["function_default"] = sig.parameters["in_place"].default
        info["module_default"] = inspect.signature(LigerModulatedRMSNorm.__init__).parameters["in_place"].default
        mod = LigerModulatedRMSNorm(32)
        info["module_attr"] = mod.in_place
        info["module_casting"] = mod.casting_mode
        info["extra_repr"] = mod.extra_repr()
        info["doc_mentions_false_default"] = "default is False" in (LigerModulatedRMSNorm.__doc__ or "")
    except Exception as exc:
        info["error_defaults"] = err_text(exc)

    B, T, H = 2, 32, 128
    x, w, scale, shift, dy = make_inputs(B, T, H, torch.bfloat16, "batch", SEED + 33)
    # Contiguous dy, default in_place (omit the flag by passing True, and also
    # the signature default). Compare against an explicit out-of-place run.
    try:
        xx, ww, ss, hh = leaves(x, w, scale, shift)
        dy1 = dy.detach().clone()
        dy1_orig = dy1.clone()
        y = LigerModulatedRMSNormFunction.apply(xx, ww, ss, hh, EPS, 0.0, "llama", True)
        y.backward(dy1, retain_graph=True)
        g1 = xx.grad.detach().clone()
        info["dy_mutated"] = not torch.equal(dy1, dy1_orig)
        info["grad_aliases_dy"] = xx.grad.data_ptr() == dy1.data_ptr()
        xx.grad = None
        y.backward(dy1)
        g2 = xx.grad.detach().clone()
        ref = run_liger(x, w, scale, shift, dy1_orig, EPS, 0.0, "llama", False)
        info["first_vs_oop"] = rel(g1, ref["dx"])
        info["second_vs_oop"] = rel(g2, ref["dx"])
        info["second_vs_first"] = rel(g2, g1)
    except Exception as exc:
        info["error_retain"] = err_text(exc)

    try:
        xx, ww, ss, hh = leaves(x, w, scale, shift)
        dy_nc_storage = torch.randn(B, T, H * 2, device=DEV, dtype=torch.bfloat16)
        dy_nc = dy_nc_storage[..., 1::2]
        canary = dy_nc_storage[..., ::2].clone()
        assert not dy_nc.is_contiguous()
        y = liger_apply(xx, ww, ss, hh, EPS, 0.0, "llama", True)
        y.backward(dy_nc)
        info["noncontig_dy_storage_untouched"] = torch.equal(dy_nc_storage[..., ::2], canary)
        info["noncontig_dx_vs_oop"] = rel(
            xx.grad, run_liger(x, w, scale, shift, dy_nc.contiguous(), EPS, 0.0, "llama", False)["dx"]
        )
    except Exception as exc:
        info["error_noncontig"] = err_text(exc)

    try:
        xx, ww, ss, hh = leaves(x, w, scale, shift)
        dy_f = dy.detach().clone()
        dy_f_orig = dy_f.clone()
        y = liger_apply(xx, ww, ss, hh, EPS, 0.0, "llama", False)
        y.backward(dy_f)
        info["oop_dy_mutated"] = not torch.equal(dy_f, dy_f_orig)
    except Exception as exc:
        info["error_oop"] = err_text(exc)

    print("inplace", {k: info[k] for k in info if not str(k).startswith("error") or info.get(k)}, flush=True)
    cleanup()
    return info


# ---------------------------------------------------------------- 5. layouts / API
def sec_layouts():
    rows = []
    B, T, H = 2, 16, 64
    dt = torch.bfloat16
    x, w, scale, shift, dy = make_inputs(B, T, H, dt, "batch", SEED + 41)

    def check(label, xx, ww, ss, hh, yy):
        cell = {
            "case": label,
            "x_contig": bool(xx.is_contiguous()),
            "scale_contig": None if ss is None else bool(ss.is_contiguous()),
        }
        try:
            got = run_liger(xx, ww, ss, hh, yy, EPS, 0.0, "llama", False)
            ref = run_fp64(xx.contiguous(), ww, ss.contiguous() if ss is not None else None,
                           None if hh is None else hh.contiguous(), yy.contiguous(), EPS, 0.0)
            # fp64 path reshapes; values must match the contiguous tensors.
            cell["y_rel"] = rel(got["y"], ref["y"])
            cell["dx_rel"] = rel(got["dx"], ref["dx"])
            cell["dscale_rel"] = rel(got["dscale"], ref["dscale"])
        except Exception as exc:
            cell["error"] = err_text(exc)
        rows.append(cell)
        print("layout", label, cell.get("y_rel"), cell.get("error", ""), flush=True)
        cleanup()

    storage = torch.randn(B, T, H * 2, device=DEV, dtype=dt)
    x_strided = storage[..., 1::2]
    check("strided_x", x_strided, w, scale, shift, dy)

    # A leading-dim expand can stay contiguous; take a stride-2 slice instead.
    scale_store = torch.randn(B, H * 2, device=DEV, dtype=dt)
    shift_store = torch.randn(B, H * 2, device=DEV, dtype=dt)
    scale_nc = scale_store[:, 1::2]
    shift_nc = shift_store[:, 1::2]
    check("strided_scale", x, w, scale_nc, shift_nc, dy)

    check("scale_B1H", x, w, scale.reshape(B, 1, H), shift.reshape(B, 1, H), dy)
    check("2d_x", x.reshape(B * T, H), w, scale[0], shift[0], dy.reshape(B * T, H))

    x4 = x.reshape(B, 2, T // 2, H)
    dy4 = dy.reshape(B, 2, T // 2, H)
    check("4d_x", x4, w, scale, shift, dy4)

    # raw forward has no ensure_contiguous and only threads the row stride
    cell = {"case": "raw_forward_strided_x", "x_contig": False}
    try:
        raw, *_ = modulated_rms_norm_forward(x_strided, w, scale, shift, EPS, 0.0, "llama")
        dense, *_ = modulated_rms_norm_forward(
            x_strided.contiguous(), w, scale, shift, EPS, 0.0, "llama"
        )
        cell["raised"] = False
        cell["y_rel"] = rel(raw, dense)
        cell["y_max"] = max_abs(raw, dense)
    except Exception as exc:
        cell["raised"] = True
        cell["error"] = err_text(exc)
    rows.append(cell)
    print("layout raw", cell.get("y_rel"), cell.get("y_max"), cell.get("error"), flush=True)

    cell = {"case": "scale_rows_do_not_divide"}
    try:
        bad = torch.randn(3, H, device=DEV, dtype=dt)
        liger_apply(x, w, bad, bad, EPS, 0.0, "llama", False)
        cell["raised"] = False
    except Exception as exc:
        cell["raised"] = True
        cell["error"] = err_text(exc)
    rows.append(cell)
    print("layout divide", cell.get("error"), flush=True)

    cell = {"case": "module_vs_function"}
    try:
        mod = LigerModulatedRMSNorm(H, eps=EPS, offset=0.0, casting_mode="llama", in_place=False).to(device=DEV, dtype=dt)
        with torch.no_grad():
            mod.weight.copy_(w)
        xx, ww, ss, hh = leaves(x, w, scale, shift)
        y_m = mod(xx, ss, hh)
        torch.autograd.backward(y_m, dy)
        y_f = run_liger(x, w, scale, shift, dy, EPS, 0.0, "llama", False)
        cell["y_rel"] = rel(y_m, y_f["y"])
        cell["dx_rel"] = rel(xx.grad, y_f["dx"])
        cell["dw_rel"] = rel(mod.weight.grad, y_f["dw"])
        cell["dscale_rel"] = rel(ss.grad, y_f["dscale"])
    except Exception as exc:
        cell["error"] = err_text(exc)
    rows.append(cell)
    print("layout module", cell.get("y_rel"), cell.get("error", ""), flush=True)
    cleanup()

    cell = {"case": "no_affine_module"}
    try:
        mod = LigerModulatedRMSNorm(
            H, eps=EPS, elementwise_affine=False, in_place=False
        ).to(device=DEV, dtype=dt)
        got_x, _, ss, hh = leaves(x, None, scale, shift)
        y = mod(got_x, ss, hh)
        torch.autograd.backward(y, dy)
        ref = run_liger(x, None, scale, shift, dy, EPS, 0.0, "llama", False)
        cell["y_rel"] = rel(y, ref["y"])
        cell["dx_rel"] = rel(got_x.grad, ref["dx"])
        cell["weight_is_none"] = mod.weight is None
    except Exception as exc:
        cell["error"] = err_text(exc)
    rows.append(cell)
    print("layout no_affine", cell.get("y_rel"), cell.get("error", ""), flush=True)
    cleanup()

    cell = {"case": "scale_fp32_x_bf16"}
    try:
        scale32 = scale.float()
        shift32 = shift.float()
        got = run_liger(x, w, scale32, shift32, dy, EPS, 0.0, "llama", False)
        ref = run_fp64(x, w, scale32, shift32, dy, EPS, 0.0)
        cell["y_rel"] = rel(got["y"], ref["y"])
        cell["dscale_dtype"] = str(got["dscale"].dtype).replace("torch.", "")
        cell["y_dtype"] = str(got["y"].dtype).replace("torch.", "")
    except Exception as exc:
        cell["error"] = err_text(exc)
    rows.append(cell)
    print("layout mixed", cell.get("y_rel"), cell.get("error", ""), flush=True)
    cleanup()
    return {"rows": rows}


# ---------------------------------------------------------------- 6. limits
def sec_limits():
    rows = []
    for H, label in ((1024, "ok_1k"), (65536, "boundary_64k"), (65537, "over_64k")):
        cell = {"label": label, "H": H}
        try:
            block, warps = calculate_settings(H)
            cell["BLOCK"] = block
            cell["num_warps"] = warps
        except Exception as exc:
            cell["calculate_settings"] = err_text(exc)
        try:
            x, w, scale, shift, dy = make_inputs(1, 2, H, torch.bfloat16, "batch", SEED + H)
            got = run_liger(x, w, scale, shift, dy, EPS, 0.0, "llama", False)
            up = run_upcast(x, w, scale, shift, dy, EPS, 0.0)
            cell["y_vs_upcast"] = rel(got["y"], up["y"])
            cell["dx_vs_upcast"] = rel(got["dx"], up["dx"])
            cell["ran"] = True
        except Exception as exc:
            cell["ran"] = False
            cell["error"] = err_text(exc)
        rows.append(cell)
        print("limit", label, cell.get("y_vs_upcast"), cell.get("error") or cell.get("calculate_settings"), flush=True)
        cleanup()

    # The public path rejects H > 65536 inside calculate_settings, before the
    # backward's "64KB" check. Call the backward with a too-small BLOCK.
    cell = {"label": "backward_block_smaller_than_H"}
    try:
        x, w, scale, shift, dy = make_inputs(1, 4, 128, torch.float32, "token", SEED + 9)
        _Y, RSTD, BLOCK, nwarps, mode, rpm = modulated_rms_norm_forward(
            x, w, scale, shift, EPS, 0.0, "llama"
        )
        cell["real_BLOCK"] = BLOCK
        modulated_rms_norm_backward(
            dy, x, w, scale, shift, RSTD, 0.0, mode, 32, nwarps, rpm, False
        )
        cell["raised"] = False
    except Exception as exc:
        cell["raised"] = True
        cell["error"] = err_text(exc)
    rows.append(cell)
    print("limit guard", cell.get("error"), flush=True)
    cleanup()
    return {"rows": rows}


# ---------------------------------------------------------------- 7. edges
def sec_edges():
    rows = []
    B, T, H = 2, 16, 64
    dt = torch.bfloat16
    base, w, scale, shift, dy = make_inputs(B, T, H, dt, "batch", SEED + 51)
    cases = {
        "normal": base,
        "zeros": torch.zeros_like(base),
        "scale_minus_one": base,
        "x_large": base * 64,
        "nan_x": base.clone(),
        "inf_x": base.clone(),
        "nan_scale": base,
    }
    cases["nan_x"][0, 0, 0] = float("nan")
    cases["inf_x"][0, 0, 0] = float("inf")
    for name, x in cases.items():
        sc, sh = scale, shift
        if name == "scale_minus_one":
            sc = torch.full_like(scale, -1.0)
            sh = torch.full_like(shift, 0.25)
        if name == "nan_scale":
            sc = scale.clone()
            sc[0, 0] = float("nan")
        cell = {"case": name}
        try:
            got = run_liger(x, w, sc, sh, dy, EPS, 0.0, "llama", False)
            cell["y_finite"] = finite_frac(got["y"])
            cell["dx_finite"] = finite_frac(got["dx"])
            cell["dscale_finite"] = finite_frac(got["dscale"])
            if name == "scale_minus_one":
                cell["y_max_abs_vs_shift"] = max_abs(got["y"] - 0.25)
            elif name not in ("nan_x", "inf_x", "nan_scale"):
                ref = run_fp64(x, w, sc, sh, dy, EPS, 0.0)
                cell["y_rel"] = rel(got["y"], ref["y"])
                cell["dx_rel"] = rel(got["dx"], ref["dx"])
        except Exception as exc:
            cell["error"] = err_text(exc)
        rows.append(cell)
        print("edge", name, cell.get("y_rel", cell.get("y_finite")), cell.get("error", ""), flush=True)
        cleanup()

    # fp16 / bf16 activation range, llama vs none, per-token.
    range_rows = []
    for dtype, x_scale in (
        ("fp16", 1.0), ("fp16", 8.0), ("fp16", 64.0),
        ("bf16", 1.0), ("bf16", 64.0),
        ("fp32", 64.0),
    ):
        for casting in ("llama", "none"):
            cell = {"dtype": dtype, "x_scale": x_scale, "casting": casting}
            try:
                x, w, scale, shift, dy = make_inputs(
                    2, 32, 128, DTYPES[dtype], "token", SEED + 77,
                    x_scale=x_scale, mod_scale=0.1,
                )
                got = run_liger(x, w, scale, shift, dy, EPS, 0.0, casting, False)
                ref = run_fp64(x, w, scale, shift, dy, EPS, 0.0)
                cell["y_rel"] = rel(got["y"], ref["y"])
                cell["dx_rel"] = rel(got["dx"], ref["dx"])
                cell["y_finite"] = finite_frac(got["y"])
                cell["max_abs_x"] = float(x.float().abs().max())
            except Exception as exc:
                cell["error"] = err_text(exc)
            range_rows.append(cell)
            print("range", dtype, casting, x_scale, cell.get("y_rel"), cell.get("y_finite"), flush=True)
            cleanup()
    return {"rows": rows, "range": range_rows, "eps_fp16": float(torch.tensor(EPS, dtype=torch.float16)),
            "eps_bf16": float(torch.tensor(EPS, dtype=torch.bfloat16))}


# ---------------------------------------------------------------- 8. fusion vs separate RMSNorm
def sec_fusion():
    rows = []
    specs = [
        ("sd3ish", 2, 128, 1536, None),
        ("row_forced", 2, 128, 1536, True),
        ("block_path", 1, 32768, 128, None),
        ("block_forced_row", 1, 32768, 128, True),
    ]
    for label, B, T, H, row_mode in specs:
        cell = {"label": label, "shape": [B, T, H], "row_mode": row_mode}
        try:
            x, w, scale, shift, dy = make_inputs(B, T, H, torch.bfloat16, "batch", SEED + H + T)
            fused = run_liger(x, w, scale, shift, dy, EPS, 0.0, "llama", False)
            sep = run_separate(x, w, scale, shift, dy, EPS, 0.0, "llama", row_mode)
            cell["y_rel"] = rel(fused["y"], sep["y"])
            cell["dx_rel"] = rel(fused["dx"], sep["dx"])
            cell["dw_rel"] = rel(fused["dw"], sep["dw"])
            cell["dscale_rel"] = rel(fused["dscale"], sep["dscale"])
            cell["dshift_rel"] = rel(fused["dshift"], sep["dshift"])
            # fp64 only for the smaller hidden (block path is wide in tokens, still fine)
            ref = run_fp64(x, w, scale, shift, dy, EPS, 0.0)
            cell["fused_y_rel"] = rel(fused["y"], ref["y"])
            cell["sep_y_rel"] = rel(sep["y"], ref["y"])
            cell["fused_dx_rel"] = rel(fused["dx"], ref["dx"])
            cell["sep_dx_rel"] = rel(sep["dx"], ref["dx"])
        except Exception as exc:
            cell["error"] = err_text(exc)
        rows.append(cell)
        print("fusion", label, cell.get("y_rel"), cell.get("fused_y_rel"), cell.get("error", ""), flush=True)
        cleanup()
    return {"rows": rows}


# ---------------------------------------------------------------- 9. memory / latency
def _profile(fn, x, w, scale, shift, dy):
    def call(a, b, c, d):
        return fn(a, b, c, d)

    # Warm both directions so the peak is not a Triton compile.
    xx, ww, ss, hh = leaves(x, w, scale, shift)
    y = call(xx, ww, ss, hh)
    torch.autograd.backward(y, dy.detach().clone())
    torch.cuda.synchronize()
    del xx, ww, ss, hh, y
    gc.collect()
    torch.cuda.empty_cache()

    torch.cuda.reset_peak_memory_stats()
    xx, ww, ss, hh = leaves(x, w, scale, shift)
    after = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    y = call(xx, ww, ss, hh)
    torch.cuda.synchronize()
    peak_fwd = torch.cuda.max_memory_allocated()
    held = torch.cuda.memory_allocated()
    torch.autograd.backward(y, dy.detach().clone())
    torch.cuda.synchronize()
    peak_fb = torch.cuda.max_memory_allocated()

    def fwd():
        with torch.no_grad():
            call(x, w, scale, shift)

    def fwd_bwd():
        a, b, c, d = leaves(x, w, scale, shift)
        out = call(a, b, c, d)
        torch.autograd.backward(out, dy)

    fwd_ms = float(do_bench(fwd, warmup=5, rep=20))
    fb_ms = float(do_bench(fwd_bwd, warmup=5, rep=10))
    return {
        "fwd_ms": round(fwd_ms, 4),
        "fwd_bwd_ms": round(fb_ms, 4),
        "extra_fwd_mib": round((peak_fwd - after) / 2**20, 2),
        "held_fwd_mib": round((held - after) / 2**20, 2),
        "extra_fb_mib": round((peak_fb - after) / 2**20, 2),
    }


def sec_memory():
    rows = []
    for label, B, T, H in MEM_SHAPES:
        x, w, scale, shift, dy = make_inputs(B, T, H, torch.bfloat16, "batch", SEED + 60 + H)
        cell = {
            "label": label,
            "shape": [B, T, H],
            "x_mib": round(x.nbytes / 2**20, 2),
            "broadcast": "batch",
        }
        variants = {
            "liger_ip": lambda a, b, c, d: liger_apply(a, b, c, d, EPS, 0.0, "llama", True),
            "liger_oop": lambda a, b, c, d: liger_apply(a, b, c, d, EPS, 0.0, "llama", False),
            "separate": lambda a, b, c, d: separate_apply(a, b, c, d, EPS, 0.0, "llama", None),
            "eager": lambda a, b, c, d: eager_upcast(a, b, c, d, EPS, 0.0),
        }
        for name, fn in variants.items():
            try:
                cell[name] = _profile(fn, x, w, scale, shift, dy)
            except Exception as exc:
                cell[name] = {"error": err_text(exc)}
            cleanup()
            print("mem", label, name, cell[name], flush=True)
        try:
            compiled = torch.compile(lambda a, b, c, d: eager_upcast(a, b, c, d, EPS, 0.0))
            cell["compile"] = _profile(compiled, x, w, scale, shift, dy)
        except Exception as exc:
            cell["compile"] = {"error": err_text(exc)}
        cleanup()
        print("mem", label, "compile", cell["compile"], flush=True)
        rows.append(cell)
    return {"rows": rows}


# ---------------------------------------------------------------- 10. bandwidth
def sec_bandwidth():
    buf_n = 64 << 20
    buf = torch.randn(buf_n, device=DEV, dtype=torch.bfloat16)
    dst = torch.empty_like(buf)

    def copy_fn():
        dst.copy_(buf)

    copy_ms = float(do_bench(copy_fn, warmup=5, rep=20))
    copy_gbs = (buf.numel() * buf.element_size() * 2) / (copy_ms * 1e-3) / 1e9
    copy_info = {"ms": round(copy_ms, 4), "gbs": round(copy_gbs, 1), "bytes": int(buf.nbytes)}
    del buf, dst
    cleanup()

    # Cold launch at SD3 width, per-batch modulation.
    x, w, scale, shift, _dy = make_inputs(BW_B, BW_T, 1536, torch.bfloat16, "batch", SEED + 80)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        liger_apply(x, w, scale, shift, EPS, 0.0, "llama", False)
    torch.cuda.synchronize()
    cold_s = time.perf_counter() - t0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        liger_apply(x, w, scale, shift, EPS, 0.0, "llama", False)
    torch.cuda.synchronize()
    warm_s = time.perf_counter() - t0
    cold = {"H": 1536, "cold_s": round(cold_s, 4), "warm_s": round(warm_s, 6)}
    print("cold", cold, flush=True)
    cleanup()

    rows = []
    for H in BW_HS:
        x, w, scale, shift, dy = make_inputs(BW_B, BW_T, H, torch.bfloat16, "batch", SEED + 90 + H)
        traffic = x.nbytes + x.nbytes + scale.nbytes + shift.nbytes
        cell = {"H": H, "traffic": int(traffic), "broadcast": "batch"}
        try:
            got = run_liger(x, w, scale, shift, dy, EPS, 0.0, "llama", False)
            up = run_upcast(x, w, scale, shift, dy, EPS, 0.0)
            cell["y_vs_upcast"] = rel(got["y"], up["y"])
            cell["dx_vs_upcast"] = rel(got["dx"], up["dx"])
        except Exception as exc:
            cell["correctness_error"] = err_text(exc)
        cleanup()

        def bench(fn):
            def fwd():
                with torch.no_grad():
                    fn(x, w, scale, shift)

            def fwd_bwd():
                a, b, c, d = leaves(x, w, scale, shift)
                out = fn(a, b, c, d)
                torch.autograd.backward(out, dy)

            # one warmup for triton
            fwd()
            torch.cuda.synchronize()
            fwd_ms = float(do_bench(fwd, warmup=5, rep=20))
            fb_ms = float(do_bench(fwd_bwd, warmup=3, rep=10))
            return {
                "fwd_ms": round(fwd_ms, 4),
                "fwd_bwd_ms": round(fb_ms, 4),
                "fwd_gbs": round(traffic / (fwd_ms * 1e-3) / 1e9, 1),
            }

        try:
            cell["liger"] = bench(lambda a, b, c, d: liger_apply(a, b, c, d, EPS, 0.0, "llama", False))
        except Exception as exc:
            cell["liger"] = {"error": err_text(exc)}
        try:
            cell["eager"] = bench(lambda a, b, c, d: eager_upcast(a, b, c, d, EPS, 0.0))
        except Exception as exc:
            cell["eager"] = {"error": err_text(exc)}
        rows.append(cell)
        print("bw", H, cell.get("liger"), cell.get("y_vs_upcast"), flush=True)
        cleanup()

    # Per-token modulation reads scale and shift at full length.
    H = 1536
    x, w, scale, shift, dy = make_inputs(BW_B, BW_T, H, torch.bfloat16, "token", SEED + 99)
    traffic = x.nbytes * 4
    cell = {"H": H, "traffic": int(traffic), "broadcast": "token"}
    try:
        def fwd():
            with torch.no_grad():
                liger_apply(x, w, scale, shift, EPS, 0.0, "llama", False)

        fwd()
        torch.cuda.synchronize()
        fwd_ms = float(do_bench(fwd, warmup=5, rep=20))
        cell["liger"] = {
            "fwd_ms": round(fwd_ms, 4),
            "fwd_gbs": round(traffic / (fwd_ms * 1e-3) / 1e9, 1),
        }
    except Exception as exc:
        cell["liger"] = {"error": err_text(exc)}
    rows.append(cell)
    print("bw token", cell.get("liger"), flush=True)
    cleanup()
    return {"rows": rows, "copy": copy_info, "cold": cold}


def write_results(data):
    payload = scrub(data)
    (HERE / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    lines = [
        "# 0036 Liger modulated RMSNorm results",
        "",
        f"- seed: {SEED}",
        f"- eps: {EPS}",
        f"- wall_s: {data.get('wall_s')}",
        f"- peak_mib: {data.get('peak_mib')}",
        f"- gpu: `{scrub(data.get('gpu'))}`",
        f"- triton: {data.get('triton')}",
        "",
    ]

    def add(title, body):
        lines.append(f"## {title}")
        lines.append("")
        if body:
            lines.append(body)
            lines.append("")

    num = data.get("numerics") or {}
    if num.get("rows"):
        add("1. Numerics vs fp64", table(
            ["tag", "dt", "cast", "off", "bcast", "lig_y", "floor", "lig_dx", "lig_ds",
             "up_y", "native_y", "vs_up_y", "vs_up_dx", "err"],
            [[
                r.get("tag"), r.get("dtype"), r.get("casting"), r.get("offset"), r.get("broadcast"),
                (r.get("liger") or {}).get("y_rel"),
                (r.get("liger") or {}).get("y_floor"),
                (r.get("liger") or {}).get("dx_rel"),
                (r.get("liger") or {}).get("dscale_rel"),
                (r.get("upcast") or {}).get("y_rel"),
                (r.get("native") or {}).get("y_rel"),
                r.get("liger_vs_upcast_y"),
                r.get("liger_vs_upcast_dx"),
                r.get("error"),
            ] for r in num["rows"]],
        ))

    red = data.get("reduction") or {}
    if red.get("rows"):
        add("2. Ones-reduction (per-batch T=3000) and per-token store", table(
            ["dt", "bcast", "y_mean", "ds_mean", "ds_ref", "ds_rel", "vs_round", "err"],
            [[
                r.get("dtype"), r.get("broadcast"), r.get("y_mean"), r.get("dscale_mean"),
                r.get("dscale_ref_mean"), r.get("dscale_rel"), r.get("dscale_vs_rounded_ref"),
                r.get("error"),
            ] for r in red["rows"]],
        ))
    if red.get("agree"):
        add("2b. Per-token sum vs per-batch atomic", table(
            ["dt", "y_agree", "dx_agree", "sum_vs_batch", "batch_vs_fp64", "token_sum_vs_fp64", "err"],
            [[
                r.get("dtype"), r.get("y_token_vs_batch"), r.get("dx_token_vs_batch"),
                r.get("dscale_sum_vs_batch"), r.get("batch_dscale_rel_fp64"),
                r.get("token_sum_dscale_rel_fp64"), r.get("error"),
            ] for r in red["agree"]],
        ))

    det = data.get("determinism") or {}
    if det.get("rows"):
        add("3. Determinism (max abs pairwise)", table(
            ["case", "bcast", "dt", "y", "dx", "dw", "dscale", "dshift", "ds_frac", "err"],
            [[
                r.get("case"), r.get("broadcast"), r.get("dtype"),
                r.get("y_pair"), r.get("dx_pair"), r.get("dw_pair"),
                r.get("dscale_pair"), r.get("dshift_pair"), r.get("dscale_pair_frac"),
                r.get("error"),
            ] for r in det["rows"]],
        ))

    inp = data.get("inplace") or {}
    if inp:
        add("4. in_place", "```\n" + json.dumps(scrub(inp), indent=2) + "\n```")

    lay = data.get("layouts") or {}
    if lay.get("rows"):
        add("5. Layouts / API", table(
            ["case", "x_contig", "y", "dx", "dscale", "raised", "err"],
            [[
                r.get("case"), r.get("x_contig"), r.get("y_rel"), r.get("dx_rel"),
                r.get("dscale_rel"), r.get("raised"), r.get("error"),
            ] for r in lay["rows"]],
        ))

    lim = data.get("limits") or {}
    if lim.get("rows"):
        add("6. Column limit", table(
            ["label", "H", "BLOCK", "ran", "y_vs_up", "dx_vs_up", "err"],
            [[
                r.get("label"), r.get("H"), r.get("BLOCK"), r.get("ran"),
                r.get("y_vs_upcast"), r.get("dx_vs_upcast"),
                r.get("error") or r.get("calculate_settings"),
            ] for r in lim["rows"]],
        ))

    ed = data.get("edges") or {}
    if ed.get("rows"):
        add("7. Edges", table(
            ["case", "y_rel", "dx_rel", "y_fin", "dx_fin", "y_vs_0.25", "err"],
            [[
                r.get("case"), r.get("y_rel"), r.get("dx_rel"), r.get("y_finite"),
                r.get("dx_finite"), r.get("y_max_abs_vs_shift"), r.get("error"),
            ] for r in ed["rows"]],
        ))
    if ed.get("range"):
        add("7b. Activation scale, llama vs none", table(
            ["dt", "cast", "x_scale", "max_x", "y_rel", "dx_rel", "y_fin", "err"],
            [[
                r.get("dtype"), r.get("casting"), r.get("x_scale"), r.get("max_abs_x"),
                r.get("y_rel"), r.get("dx_rel"), r.get("y_finite"), r.get("error"),
            ] for r in ed["range"]],
        ))

    fus = data.get("fusion") or {}
    if fus.get("rows"):
        add("8. Fused vs separate Liger RMSNorm + affine", table(
            ["label", "shape", "row_mode", "y", "dx", "dw", "dscale", "fused_y", "sep_y", "err"],
            [[
                r.get("label"), r.get("shape"), r.get("row_mode"),
                r.get("y_rel"), r.get("dx_rel"), r.get("dw_rel"), r.get("dscale_rel"),
                r.get("fused_y_rel"), r.get("sep_y_rel"), r.get("error"),
            ] for r in fus["rows"]],
        ))

    mem = data.get("memory") or {}
    if mem.get("rows"):
        def ms(block, key):
            return (block or {}).get(key) if isinstance(block, dict) else None

        add("9. Memory / latency (bf16, per-batch scale)", table(
            ["label", "lig_fwd", "eager_fwd", "cmp_fwd", "sep_fwd",
             "lig_fb", "eager_fb", "cmp_fb", "lig_peak", "oop_peak", "eager_peak", "sep_peak"],
            [[
                r.get("label"),
                ms(r.get("liger_ip"), "fwd_ms"),
                ms(r.get("eager"), "fwd_ms"),
                ms(r.get("compile"), "fwd_ms"),
                ms(r.get("separate"), "fwd_ms"),
                ms(r.get("liger_ip"), "fwd_bwd_ms"),
                ms(r.get("eager"), "fwd_bwd_ms"),
                ms(r.get("compile"), "fwd_bwd_ms"),
                ms(r.get("liger_ip"), "extra_fb_mib"),
                ms(r.get("liger_oop"), "extra_fb_mib"),
                ms(r.get("eager"), "extra_fb_mib"),
                ms(r.get("separate"), "extra_fb_mib"),
            ] for r in mem["rows"]],
        ))

    bw = data.get("bandwidth") or {}
    if bw.get("rows"):
        add("10. Bandwidth", table(
            ["H", "bcast", "lig_gbs", "eager_gbs", "lig_ms", "eager_ms", "lig_fb", "y_vs_up", "err"],
            [[
                r.get("H"), r.get("broadcast"),
                (r.get("liger") or {}).get("fwd_gbs"),
                (r.get("eager") or {}).get("fwd_gbs"),
                (r.get("liger") or {}).get("fwd_ms"),
                (r.get("eager") or {}).get("fwd_ms"),
                (r.get("liger") or {}).get("fwd_bwd_ms"),
                r.get("y_vs_upcast"),
                r.get("correctness_error") or (r.get("liger") or {}).get("error"),
            ] for r in bw["rows"]],
        ))
        lines.append(f"Copy ceiling: `{scrub(bw.get('copy'))}`")
        lines.append("")
        lines.append(f"Cold launch: `{scrub(bw.get('cold'))}`")
        lines.append("")

    (HERE / "results.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    global _PEAK_MIB
    t0 = time.perf_counter()
    print("GPU", GPU, flush=True)
    data = {
        "gpu": GPU,
        "seed": SEED,
        "eps": EPS,
        "triton": triton.__version__,
        "sm": torch.cuda.get_device_properties(0).multi_processor_count,
    }
    sections = [
        ("numerics", sec_numerics),
        ("reduction", sec_reduction),
        ("determinism", sec_determinism),
        ("inplace", sec_inplace),
        ("layouts", sec_layouts),
        ("limits", sec_limits),
        ("edges", sec_edges),
        ("fusion", sec_fusion),
        ("memory", sec_memory),
        ("bandwidth", sec_bandwidth),
    ]
    for name, fn in sections:
        print(f"== {name}", flush=True)
        ts = time.perf_counter()
        try:
            data[name] = fn()
        except Exception:
            traceback.print_exc()
            data[name] = {"error": traceback.format_exc()[-2000:]}
        if isinstance(data[name], dict):
            data[name]["sec_s"] = round(time.perf_counter() - ts, 2)
        data["wall_s"] = round(time.perf_counter() - t0, 2)
        data["peak_mib"] = max(_PEAK_MIB, gpu_guard.peak_memory_mib())
        write_results(data)
        print(f"== {name} done in {time.perf_counter() - ts:.1f}s", flush=True)
    data["wall_s"] = round(time.perf_counter() - t0, 2)
    data["peak_mib"] = max(_PEAK_MIB, gpu_guard.peak_memory_mib())
    write_results(data)
    print(f"done in {data['wall_s']:.1f}s peak={data['peak_mib']} MiB", flush=True)


if __name__ == "__main__":
    main()
