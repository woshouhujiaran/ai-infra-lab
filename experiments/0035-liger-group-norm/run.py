"""Liger-Kernel GroupNorm (`LigerGroupNormFunction` / `group_norm_forward`).

Fuses per-group mean / rstd + channel affine for NCHW-style inputs
`(N, C, *)`. The forward kernel uses the one-pass identity
`var = E[X^2] - E[X]^2` and stores Mean / RSTD in the *input* dtype
(not fp32). Backward indexes channels with the saved X strides and
accumulates dW / dB via `tl.atomic_add`, casting the atomic payload to
fp32 for fp32 inputs and to **bf16 for every half-precision input**
(including fp16). `MAX_FUSED_SIZE` caps the flattened group width at
65536. Distinct from 0031 (per-row LayerNorm) and 0022 (RMSNorm).

Liger-Kernel is imported unmodified from the submodule.
"""
import gc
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
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from triton.testing import do_bench  # noqa: E402
from liger_kernel.ops.group_norm import (  # noqa: E402
    LigerGroupNormFunction,
    group_norm_backward,
    group_norm_forward,
    MAX_FUSED_SIZE,
)
from liger_kernel.transformers.group_norm import LigerGroupNorm  # noqa: E402

SEED = 0
DEV = "cuda"
EPS = 1e-6
DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
DET_REPEATS = 8

# (label, N, C, groups, spatial) — spatial is a tuple after C
SHAPES = [
    ("tiny_3d", 4, 8, 2, (16,)),
    ("conv_4d", 2, 32, 8, (16, 16)),
    ("wide_3d", 8, 64, 8, (256,)),
    ("instance", 2, 16, 16, (32, 32)),  # groups == channels
    ("layerish", 2, 32, 1, (64, 64)),  # one group = LayerNorm over C*H*W
]

MEM_CASES = [
    ("N2_C32_G8_64x64", 2, 32, 8, (64, 64)),
    ("N4_C64_G8_32x32", 4, 64, 8, (32, 32)),
    ("N8_C128_G16_32x32", 8, 128, 16, (32, 32)),
    ("N2_C64_G8_128x128", 2, 64, 8, (128, 128)),
]

BW_CASES = [
    ("C32_G8_S64", 4, 32, 8, (64, 64)),
    ("C64_G8_S64", 4, 64, 8, (64, 64)),
    ("C128_G16_S64", 4, 128, 16, (64, 64)),
    ("C32_G8_S128", 2, 32, 8, (128, 128)),
    ("C64_G8_S128", 2, 64, 8, (128, 128)),
]

torch._dynamo.config.recompile_limit = 64
torch._functorch.config.donated_buffer = False


def liger(x, w, b, num_channels, num_groups, eps=EPS):
    return LigerGroupNormFunction.apply(x, w, b, num_channels, num_groups, eps)


def torch_gn(x, w, b, num_channels, num_groups, eps=EPS):
    return F.group_norm(x, num_groups, w, b, eps)


def fp64_gn(x, w, b, num_channels, num_groups, eps=EPS):
    """Centered (two-pass) GroupNorm in fp64."""
    x64 = x.to(torch.float64)
    w64 = w.to(torch.float64)
    b64 = b.to(torch.float64)
    n, c = x64.shape[0], x64.shape[1]
    assert c == num_channels
    xg = x64.view(n, num_groups, -1)
    mean = xg.mean(-1, keepdim=True)
    var = ((xg - mean) ** 2).mean(-1, keepdim=True)
    y = (xg - mean) * torch.rsqrt(var + eps)
    y = y.view_as(x64)
    # affine per channel
    shape = [1, c] + [1] * (x64.dim() - 2)
    return y * w64.view(*shape) + b64.view(*shape)


def one_pass_var(xg):
    """Match the kernel's `E[X^2] - E[X]^2` identity in the given dtype."""
    mean = xg.mean(-1, keepdim=True)
    sq = (xg * xg).mean(-1, keepdim=True)
    return mean, sq - mean * mean


def rel(a, b):
    a, b = a.detach().double(), b.detach().double()
    den = b.norm().clamp_min(1e-300)
    return float((a - b).norm() / den)


def max_abs(a, b=None):
    a = a.detach().double()
    if b is None:
        return float(a.abs().max())
    return float((a - b.detach().double()).abs().max())


def finite_frac(t):
    return float(torch.isfinite(t).float().mean())


def fmt(x, digits=4):
    if x is None:
        return "-"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, str):
        return x.splitlines()[0][:120]
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return "nan" if math.isnan(x) else ("inf" if x > 0 else "-inf")
    if isinstance(x, float) and x != 0 and (abs(x) < 1e-3 or abs(x) >= 1e5):
        return f"{x:.{digits - 1}e}"
    if isinstance(x, float):
        return f"{x:.{digits}g}"
    return str(x)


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
    if depth > 6:
        return str(type(obj).__name__)
    if isinstance(obj, dict):
        return {k: scrub(v, depth + 1) for k, v in obj.items()}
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


def make_wb(C, dtype, seed=SEED, bias_scale=1.0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    w = torch.randn(C, device=DEV, dtype=dtype, generator=g)
    b = bias_scale * torch.randn(C, device=DEV, dtype=dtype, generator=g)
    return w, b


def make_x(shape, dtype, seed=SEED, scale=1.0, shift=0.0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = scale * torch.randn(*shape, device=DEV, dtype=dtype, generator=g) + shift
    dy = 0.1 * torch.randn(*shape, device=DEV, dtype=dtype, generator=g)
    return x, dy


def run_variant(fn, x, w, b, num_channels, num_groups, dy):
    xx = x.detach().clone().requires_grad_(True)
    ww = w.detach().clone().requires_grad_(True)
    bb = b.detach().clone().requires_grad_(True)
    y = fn(xx, ww, bb, num_channels, num_groups)
    torch.autograd.backward(y, dy)
    return {
        "y": y.detach(),
        "dx": xx.grad.detach(),
        "dw": ww.grad.detach(),
        "db": bb.grad.detach(),
    }


def pack_vs_ref(r, y_ref, dx_ref, dw_ref, db_ref, floor_y, floor_dx, floor_dw, floor_db):
    return {
        "y_rel": rel(r["y"], y_ref),
        "dx_rel": rel(r["dx"], dx_ref),
        "dw_rel": rel(r["dw"], dw_ref),
        "db_rel": rel(r["db"], db_ref),
        "y_vs_floor": rel(r["y"], floor_y),
        "dx_vs_floor": rel(r["dx"], floor_dx),
        "dw_vs_floor": rel(r["dw"], floor_dw),
        "db_vs_floor": rel(r["db"], floor_db),
        "y_finite": finite_frac(r["y"]),
        "dx_finite": finite_frac(r["dx"]),
    }


# ---------------------------------------------------------------- 1. numerics
def sec_numerics():
    rows = []
    for label, N, C, G, spatial in SHAPES:
        shape = (N, C, *spatial)
        for dname, dt in DTYPES.items():
            x, dy = make_x(shape, dt, seed=SEED + hash(label) % 1000)
            w, b = make_wb(C, dt, seed=SEED + 7)

            y_ref = fp64_gn(x, w, b, C, G)
            xd = x.double().requires_grad_(True)
            wd = w.double().requires_grad_(True)
            bd = b.double().requires_grad_(True)
            yd = fp64_gn(xd, wd, bd, C, G)
            torch.autograd.backward(yd, dy.double())
            floor_y = y_ref.to(dt)
            floor_dx = xd.grad.to(dt)
            floor_dw = wd.grad.to(dt)
            floor_db = bd.grad.to(dt)

            rl = run_variant(liger, x, w, b, C, G, dy)
            rt = run_variant(torch_gn, x, w, b, C, G, dy)
            cell = {
                "label": label,
                "dtype": dname,
                "shape": list(shape),
                "groups": G,
                "group_width": int(math.prod(spatial) * (C // G)),
                "floor": {
                    "y": rel(floor_y, y_ref),
                    "dx": rel(floor_dx, xd.grad),
                    "dw": rel(floor_dw, wd.grad),
                    "db": rel(floor_db, bd.grad),
                },
                "liger": pack_vs_ref(
                    rl, y_ref, xd.grad, wd.grad, bd.grad,
                    floor_y, floor_dx, floor_dw, floor_db,
                ),
                "torch": pack_vs_ref(
                    rt, y_ref, xd.grad, wd.grad, bd.grad,
                    floor_y, floor_dx, floor_dw, floor_db,
                ),
                "liger_vs_torch": {
                    "y": rel(rl["y"], rt["y"]),
                    "dx": rel(rl["dx"], rt["dx"]),
                    "dw": rel(rl["dw"], rt["dw"]),
                    "db": rel(rl["db"], rt["db"]),
                },
            }
            try:
                compiled = torch.compile(
                    lambda a, ww, bb, nc, ng: torch_gn(a, ww, bb, nc, ng),
                    fullgraph=False,
                )
                rc = run_variant(compiled, x, w, b, C, G, dy)
                cell["torch_compile"] = pack_vs_ref(
                    rc, y_ref, xd.grad, wd.grad, bd.grad,
                    floor_y, floor_dx, floor_dw, floor_db,
                )
            except Exception as e:
                cell["torch_compile"] = {"error": f"{type(e).__name__}: {e}"}

            rows.append(cell)
            print(
                "numerics", label, dname,
                "lig_y", cell["liger"]["y_rel"],
                "torch_y", cell["torch"]["y_rel"],
                "vs", cell["liger_vs_torch"]["y"],
                flush=True,
            )
            cleanup()
    return {"rows": rows}


# ---------------------------------------------------------------- 2. mean-shift / one-pass variance
def sec_mean_shift():
    """Large additive shift stresses `E[X^2] - E[X]^2` cancellation."""
    rows = []
    N, C, G, H, W = 2, 16, 4, 32, 32
    shape = (N, C, H, W)
    shifts = [0.0, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5]
    for dname, dt in DTYPES.items():
        w, b = make_wb(C, dt, seed=SEED + 11)
        for shift in shifts:
            x, dy = make_x(shape, dt, seed=SEED + 12, scale=1.0, shift=shift)
            # Also report the one-pass var of the fp32 cast vs centered.
            xg = x.float().view(N, G, -1)
            mean_op, var_op = one_pass_var(xg)
            mean_c = xg.mean(-1, keepdim=True)
            var_c = ((xg - mean_c) ** 2).mean(-1, keepdim=True)

            y_ref = fp64_gn(x, w, b, C, G)
            xd = x.double().requires_grad_(True)
            wd = w.double().requires_grad_(True)
            bd = b.double().requires_grad_(True)
            yd = fp64_gn(xd, wd, bd, C, G)
            torch.autograd.backward(yd, dy.double())

            rl = run_variant(liger, x, w, b, C, G, dy)
            rt = run_variant(torch_gn, x, w, b, C, G, dy)

            # Pull Mean / RSTD from the raw forward for this dtype.
            with torch.no_grad():
                Y, Xc, Mean, RSTD, BLOCK = group_norm_forward(x, C, G, w, b, EPS)
            mean_fp64 = x.double().view(N, G, -1).mean(-1)
            rstd_fp64 = torch.rsqrt(
                ((x.double().view(N, G, -1) - mean_fp64.unsqueeze(-1)) ** 2).mean(-1) + EPS
            )

            cell = {
                "dtype": dname,
                "shift": shift,
                "x_mean": float(x.float().mean()),
                "x_std": float(x.float().std()),
                "one_pass_var_rel_vs_centered": rel(var_op, var_c),
                "one_pass_var_min": float(var_op.min()),
                "centered_var_min": float(var_c.min()),
                "mean_stored_rel_vs_fp64": rel(Mean.float(), mean_fp64.float()),
                "rstd_stored_rel_vs_fp64": rel(RSTD.float(), rstd_fp64.float()),
                "mean_dtype": str(Mean.dtype).replace("torch.", ""),
                "BLOCK": BLOCK,
                "liger_y_rel": rel(rl["y"], y_ref),
                "torch_y_rel": rel(rt["y"], y_ref),
                "liger_dx_rel": rel(rl["dx"], xd.grad),
                "torch_dx_rel": rel(rt["dx"], xd.grad),
                "liger_vs_torch_y": rel(rl["y"], rt["y"]),
                "liger_y_finite": finite_frac(rl["y"]),
                "torch_y_finite": finite_frac(rt["y"]),
            }
            rows.append(cell)
            print(
                "shift", dname, shift,
                "op_var_rel", cell["one_pass_var_rel_vs_centered"],
                "lig_y", cell["liger_y_rel"],
                "torch_y", cell["torch_y_rel"],
                flush=True,
            )
            cleanup()
    return {"rows": rows}


# ---------------------------------------------------------------- 3. Mean/RSTD dtype + backward atomic dtype
def sec_stats_dtype():
    rows = []
    N, C, G, S = 4, 32, 8, 64
    shape = (N, C, S, S)
    for dname, dt in DTYPES.items():
        x, dy = make_x(shape, dt, seed=SEED + 21)
        w, b = make_wb(C, dt, seed=SEED + 22)
        Y, Xc, Mean, RSTD, BLOCK = group_norm_forward(x, C, G, w, b, EPS)
        # Recompute stats in fp32 from the same contiguous X the kernel saw.
        xg = Xc.float().view(N, G, -1)
        mean_fp32 = xg.mean(-1)
        var_fp32 = ((xg - mean_fp32.unsqueeze(-1)) ** 2).mean(-1)
        rstd_fp32 = torch.rsqrt(var_fp32 + EPS)
        # One-pass in fp32
        mean_op, var_op = one_pass_var(xg)
        rstd_op = torch.rsqrt(var_op.clamp_min(0) + EPS)

        cell = {
            "dtype": dname,
            "mean_dtype": str(Mean.dtype).replace("torch.", ""),
            "rstd_dtype": str(RSTD.dtype).replace("torch.", ""),
            "BLOCK": BLOCK,
            "mean_vs_fp32_centered": rel(Mean.float(), mean_fp32),
            "mean_vs_fp32_onepass": rel(Mean.float(), mean_op.squeeze(-1) if mean_op.dim() > 1 else mean_op),
            "rstd_vs_fp32_centered": rel(RSTD.float(), rstd_fp32),
            "rstd_vs_fp32_onepass": rel(RSTD.float(), rstd_op.squeeze(-1)),
            "y_vs_torch": rel(Y, torch_gn(x, w, b, C, G)),
        }
        # What dtype does backward pick for atomic payload?
        # Mirror the source: fp32 -> tl.float32 else tl.bfloat16
        cell["backward_atomic_payload"] = "fp32" if dt == torch.float32 else "bf16"
        cell["weight_dtype"] = dname

        # fp16: confirm DW buffer dtype vs atomic cast by running backward
        xl = x.detach().clone().requires_grad_(True)
        wl = w.detach().clone().requires_grad_(True)
        bl = b.detach().clone().requires_grad_(True)
        yl = liger(xl, wl, bl, C, G)
        yl.backward(dy)
        cell["dw_finite"] = finite_frac(wl.grad)
        cell["db_finite"] = finite_frac(bl.grad)
        cell["dw_rel_vs_torch"] = rel(
            wl.grad,
            run_variant(torch_gn, x, w, b, C, G, dy)["dw"],
        )
        rows.append(cell)
        print("stats", dname, cell["mean_dtype"], cell["mean_vs_fp32_centered"], flush=True)
        cleanup()
    return {
        "rows": rows,
        "note": (
            "group_norm_forward allocates Mean/RSTD with dtype=X.dtype; "
            "group_norm_backward sets triton_dtype = fp32 if X is fp32 else bf16 "
            "(so fp16 inputs atomic_add dW/dB as bf16 into an fp16 buffer)."
        ),
    }


# ---------------------------------------------------------------- 4. determinism (atomic_add)
def sec_determinism():
    rows = []
    N, C, G, H, W = 8, 64, 8, 32, 32
    shape = (N, C, H, W)
    for dname, dt in DTYPES.items():
        x, dy = make_x(shape, dt, seed=SEED + 31)
        w, b = make_wb(C, dt, seed=SEED + 32)
        ys, dxs, dws, dbs = [], [], [], []
        err = None
        try:
            for i in range(DET_REPEATS):
                r = run_variant(liger, x, w, b, C, G, dy)
                ys.append(r["y"])
                dxs.append(r["dx"])
                dws.append(r["dw"])
                dbs.append(r["db"])
            y0, dx0, dw0, db0 = ys[0], dxs[0], dws[0], dbs[0]
            cell = {
                "dtype": dname,
                "repeats": DET_REPEATS,
                "y_equal": all(torch.equal(y0, y) for y in ys),
                "dx_equal": all(torch.equal(dx0, dx) for dx in dxs),
                "dw_equal": all(torch.equal(dw0, dw) for dw in dws),
                "db_equal": all(torch.equal(db0, db) for db in dbs),
                "dw_max_pairwise": max(
                    max_abs(dws[i], dws[j])
                    for i in range(DET_REPEATS)
                    for j in range(i + 1, DET_REPEATS)
                ) if DET_REPEATS > 1 else 0.0,
                "db_max_pairwise": max(
                    max_abs(dbs[i], dbs[j])
                    for i in range(DET_REPEATS)
                    for j in range(i + 1, DET_REPEATS)
                ) if DET_REPEATS > 1 else 0.0,
            }
        except Exception as e:
            cell = {"dtype": dname, "error": f"{type(e).__name__}: {e}"}
        rows.append(cell)
        print("det", cell, flush=True)
        cleanup()
    return {"rows": rows}


# ---------------------------------------------------------------- 5. layouts / module quirks
def sec_layouts():
    rows = []
    C, G = 16, 4
    w, b = make_wb(C, torch.float32, seed=SEED + 41)

    cases = []
    # contiguous 3D / 4D / 5D
    for name, shape in [
        ("3d", (4, C, 64)),
        ("4d", (2, C, 16, 16)),
        ("5d", (2, C, 4, 8, 8)),
    ]:
        x, dy = make_x(shape, torch.float32, seed=SEED + 42)
        cases.append((name, x, dy, None))

    # channels-last 4D (memory_format)
    x_nchw, dy_nchw = make_x((2, C, 16, 16), torch.float32, seed=SEED + 43)
    x_nhwc = x_nchw.contiguous(memory_format=torch.channels_last)
    dy_nhwc = dy_nchw.contiguous(memory_format=torch.channels_last)
    cases.append(("channels_last_4d", x_nhwc, dy_nhwc, None))

    # row-strided via as_strided on a wider buffer (still channel-major after ensure_contiguous)
    base = torch.randn(2, C, 16, 32, device=DEV, dtype=torch.float32)
    x_strided = base[:, :, :, ::2]  # shape (2,C,16,16) with stride gaps
    dy_strided = torch.randn_like(x_strided)
    cases.append(("strided_last_dim", x_strided, dy_strided, None))

    # transposed channels to dim 0 — should fail or be wrong (API wants dim1 = C)
    x_bad = torch.randn(C, 2, 16, 16, device=DEV, dtype=torch.float32)
    dy_bad = torch.randn_like(x_bad)
    cases.append(("channels_on_dim0", x_bad, dy_bad, "expect_assert_or_wrong"))

    # 2D input — module asserts dim >= 3
    x2 = torch.randn(2, C, device=DEV, dtype=torch.float32)
    dy2 = torch.randn_like(x2)
    cases.append(("2d_input", x2, dy2, "expect_assert"))

    for name, x, dy, expect in cases:
        cell = {
            "case": name,
            "shape": list(x.shape),
            "stride": list(x.stride()),
            "contiguous": x.is_contiguous(),
            "expect": expect,
        }
        try:
            if name == "2d_input":
                mod = LigerGroupNorm(C, G, eps=EPS, bias=True).to(DEV)
                with torch.no_grad():
                    mod.weight.copy_(w)
                    mod.bias.copy_(b)
                y = mod(x)  # should assert
                cell["error"] = "no_error"
                cell["y_shape"] = list(y.shape)
            elif name == "channels_on_dim0":
                # Function path with wrong num_channels relative to dim1
                try:
                    r = run_variant(liger, x, w, b, C, G, dy)
                    rt = run_variant(torch_gn, x, w, b, C, G, dy)
                    cell["liger_vs_torch_y"] = rel(r["y"], rt["y"])
                    cell["note"] = "ran with num_channels=C against dim1=2"
                except Exception as e:
                    cell["error"] = f"{type(e).__name__}: {e}"
            else:
                r = run_variant(liger, x, w, b, C, G, dy)
                rt = run_variant(torch_gn, x, w, b, C, G, dy)
                y_ref = fp64_gn(x, w, b, C, G)
                cell["liger_y_rel"] = rel(r["y"], y_ref)
                cell["torch_y_rel"] = rel(rt["y"], y_ref)
                cell["liger_vs_torch_y"] = rel(r["y"], rt["y"])
                cell["liger_vs_torch_dx"] = rel(r["dx"], rt["dx"])
                cell["liger_vs_torch_dw"] = rel(r["dw"], rt["dw"])
        except Exception as e:
            cell["error"] = f"{type(e).__name__}: {e}"
        rows.append(cell)
        print("layout", name, cell.get("error") or cell.get("liger_vs_torch_y"), flush=True)
        cleanup()

    # Module quirks
    quirks = {}
    mod = LigerGroupNorm(C, G, eps=EPS, bias=False)
    quirks["bias_False_is_Parameter"] = isinstance(mod.bias, nn.Parameter)
    quirks["bias_False_all_zero"] = bool((mod.bias == 0).all().item())
    quirks["weight_requires_grad"] = mod.weight.requires_grad
    quirks["bias_requires_grad"] = mod.bias.requires_grad
    try:
        quirks["extra_repr"] = mod.extra_repr()
    except Exception as e:
        quirks["extra_repr_error"] = f"{type(e).__name__}: {e}"
    # bias=True still uses randn init (not zeros) — document
    mod_b = LigerGroupNorm(C, G, eps=EPS, bias=True)
    quirks["bias_True_init_std"] = float(mod_b.bias.float().std())
    quirks["bias_True_init_is_randn_not_zeros"] = bool((mod_b.bias.abs() > 0).any().item())
    # groups must divide channels
    try:
        LigerGroupNorm(15, 4, eps=EPS)
        quirks["groups_not_dividing"] = "no_error"
    except Exception as e:
        quirks["groups_not_dividing"] = f"{type(e).__name__}: {e}"

    return {"rows": rows, "module_quirks": quirks}


# ---------------------------------------------------------------- 6. limits
def sec_limits():
    rows = []
    # Flattened group width = (C/G) * prod(spatial). Cap is MAX_FUSED_SIZE.
    # Use groups=1 so group width = C * H * W... use 3D (N, C, L).
    N = 1
    for C, G, L, label in [
        (8, 1, 1024, "ok_8k"),
        (8, 1, 8192, "ok_65k"),  # 8*8192 = 65536
        (8, 1, 8193, "over_65k"),  # 65544
        (16, 2, 4096, "ok_groups_65k"),  # per group 8*4096=32768
        (16, 2, 8192, "over_groups"),  # per group 65536 — boundary
        (16, 2, 8193, "over_groups_plus"),
    ]:
        shape = (N, C, L)
        width = (C // G) * L
        cell = {
            "label": label,
            "shape": list(shape),
            "groups": G,
            "group_width": width,
            "MAX_FUSED_SIZE": MAX_FUSED_SIZE,
        }
        try:
            x = torch.randn(*shape, device=DEV, dtype=torch.float32)
            w = torch.ones(C, device=DEV, dtype=torch.float32)
            b = torch.zeros(C, device=DEV, dtype=torch.float32)
            Y, Xc, Mean, RSTD, BLOCK = group_norm_forward(x, C, G, w, b, EPS)
            cell["BLOCK"] = BLOCK
            cell["forward_ok"] = True
            y_t = torch_gn(x, w, b, C, G)
            cell["y_vs_torch"] = rel(Y, y_t)
            # backward
            dy = torch.randn_like(x)
            r = run_variant(liger, x, w, b, C, G, dy)
            rt = run_variant(torch_gn, x, w, b, C, G, dy)
            cell["dx_vs_torch"] = rel(r["dx"], rt["dx"])
            cell["backward_ok"] = True
        except Exception as e:
            cell["error"] = f"{type(e).__name__}: {e}"
        rows.append(cell)
        print("limit", label, width, cell.get("error") or cell.get("y_vs_torch"), flush=True)
        cleanup()
    return {"rows": rows, "MAX_FUSED_SIZE": MAX_FUSED_SIZE}


# ---------------------------------------------------------------- 7. memory / latency
def measure_mem_latency(fn, x, w, b, C, G, dy):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    xx = x.detach().clone().requires_grad_(True)
    ww = w.detach().clone().requires_grad_(True)
    bb = b.detach().clone().requires_grad_(True)
    torch.cuda.reset_peak_memory_stats()
    y = fn(xx, ww, bb, C, G)
    torch.cuda.synchronize()
    peak_fwd = torch.cuda.max_memory_allocated()
    held = torch.cuda.memory_allocated()
    torch.autograd.backward(y, dy)
    torch.cuda.synchronize()
    peak_fb = torch.cuda.max_memory_allocated()
    # latency
    def fwd():
        with torch.no_grad():
            fn(x, w, b, C, G)

    def fwd_bwd():
        xx2 = x.detach().clone().requires_grad_(True)
        ww2 = w.detach().clone().requires_grad_(True)
        bb2 = b.detach().clone().requires_grad_(True)
        y2 = fn(xx2, ww2, bb2, C, G)
        torch.autograd.backward(y2, dy)

    fwd_ms = float(do_bench(fwd, warmup=5, rep=20))
    fb_ms = float(do_bench(fwd_bwd, warmup=5, rep=20))
    return {
        "bench_fwd_ms": round(fwd_ms, 4),
        "bench_fwd_bwd_ms": round(fb_ms, 4),
        "extra_peak_fwd_mib": round((peak_fwd - base) / 2**20, 2),
        "extra_peak_mib": round((peak_fb - base) / 2**20, 2),
        "extra_held_mib": round((held - base) / 2**20, 2),
    }


def sec_memory():
    rows = []
    dt = torch.bfloat16
    for label, N, C, G, spatial in MEM_CASES:
        shape = (N, C, *spatial)
        x, dy = make_x(shape, dt, seed=SEED + 51)
        w, b = make_wb(C, dt, seed=SEED + 52)
        # warm compile
        _ = liger(x, w, b, C, G)
        torch.cuda.synchronize()
        cell = {
            "label": label,
            "shape": list(shape),
            "groups": G,
            "nbytes": int(x.numel() * x.element_size()),
        }
        try:
            cell["liger"] = measure_mem_latency(liger, x, w, b, C, G, dy)
        except Exception as e:
            cell["liger"] = {"error": f"{type(e).__name__}: {e}"}
        cleanup()
        try:
            cell["torch"] = measure_mem_latency(torch_gn, x, w, b, C, G, dy)
        except Exception as e:
            cell["torch"] = {"error": f"{type(e).__name__}: {e}"}
        cleanup()
        try:
            compiled = torch.compile(
                lambda a, ww, bb, nc, ng: torch_gn(a, ww, bb, nc, ng),
                fullgraph=False,
            )
            # warm
            _ = compiled(x, w, b, C, G)
            torch.cuda.synchronize()
            cell["compile"] = measure_mem_latency(compiled, x, w, b, C, G, dy)
        except Exception as e:
            cell["compile"] = {"error": f"{type(e).__name__}: {e}"}
        cleanup()
        rows.append(cell)
        print("mem", label, cell.get("liger"), flush=True)
    return {"rows": rows}


# ---------------------------------------------------------------- 8. bandwidth
def sec_bandwidth():
    rows = []
    dt = torch.bfloat16
    # copy ceiling on a representative buffer
    buf = torch.randn(64 << 20, device=DEV, dtype=dt)  # 128 MiB bf16
    out = torch.empty_like(buf)

    def copy_fn():
        out.copy_(buf)

    copy_ms = float(do_bench(copy_fn, warmup=5, rep=20))
    copy_gbs = (buf.numel() * buf.element_size() * 2) / (copy_ms * 1e-3) / 1e9
    copy_info = {"ms": round(copy_ms, 4), "gbs": round(copy_gbs, 1), "bytes": buf.numel() * buf.element_size()}

    for label, N, C, G, spatial in BW_CASES:
        shape = (N, C, *spatial)
        x, dy = make_x(shape, dt, seed=SEED + 61)
        w, b = make_wb(C, dt, seed=SEED + 62)
        _ = liger(x, w, b, C, G)
        torch.cuda.synchronize()
        nbytes = x.numel() * x.element_size()
        # useful traffic approx: read x+w+b, write y (= ~2 * x for large spatial)
        useful = 2 * nbytes

        def measure(fn):
            def fwd():
                with torch.no_grad():
                    fn(x, w, b, C, G)

            def fwd_bwd():
                xx = x.detach().clone().requires_grad_(True)
                ww = w.detach().clone().requires_grad_(True)
                bb = b.detach().clone().requires_grad_(True)
                y = fn(xx, ww, bb, C, G)
                torch.autograd.backward(y, dy)

            fwd_ms = float(do_bench(fwd, warmup=5, rep=20))
            fb_ms = float(do_bench(fwd_bwd, warmup=5, rep=20))
            return {
                "fwd_ms": round(fwd_ms, 4),
                "fwd_bwd_ms": round(fb_ms, 4),
                "fwd_gbs": round(useful / (fwd_ms * 1e-3) / 1e9, 1),
            }

        cell = {"label": label, "shape": list(shape), "groups": G, "nbytes": nbytes}
        try:
            cell["liger"] = measure(liger)
        except Exception as e:
            cell["liger"] = {"error": f"{type(e).__name__}: {e}"}
        try:
            cell["torch"] = measure(torch_gn)
        except Exception as e:
            cell["torch"] = {"error": f"{type(e).__name__}: {e}"}
        try:
            compiled = torch.compile(
                lambda a, ww, bb, nc, ng: torch_gn(a, ww, bb, nc, ng),
                fullgraph=False,
            )
            _ = compiled(x, w, b, C, G)
            torch.cuda.synchronize()
            cell["compile"] = measure(compiled)
        except Exception as e:
            cell["compile"] = {"error": f"{type(e).__name__}: {e}"}
        rows.append(cell)
        print("bw", label, cell.get("liger"), flush=True)
        cleanup()
    return {"rows": rows, "copy": copy_info}


# ---------------------------------------------------------------- 9. edges
def sec_edges():
    rows = []
    N, C, G, H, W = 2, 16, 4, 16, 16
    shape = (N, C, H, W)
    dt = torch.bfloat16
    w, b = make_wb(C, dt, seed=SEED + 71)
    g = torch.Generator(device=DEV).manual_seed(SEED + 72)
    base = torch.randn(*shape, device=DEV, dtype=dt, generator=g)
    cases = {
        "normal": base.clone(),
        "all_zero": torch.zeros(*shape, device=DEV, dtype=dt),
        "all_one": torch.ones(*shape, device=DEV, dtype=dt),
        "large_1e3": 1e3 * base,
        "large_1e5": 1e5 * base,
        "nan_cell": base.clone(),
        "inf_cell": base.clone(),
    }
    cases["nan_cell"][0, 0, 0, 0] = float("nan")
    cases["inf_cell"][0, 1, 0, 0] = float("inf")

    for name, x in cases.items():
        dy = 0.1 * torch.randn_like(x)
        cell = {"case": name}
        try:
            y_ref = fp64_gn(x, w, b, C, G)
            rl = run_variant(liger, x, w, b, C, G, dy)
            rt = run_variant(torch_gn, x, w, b, C, G, dy)
            cell["liger_y_rel"] = rel(rl["y"], y_ref)
            cell["torch_y_rel"] = rel(rt["y"], y_ref)
            cell["liger_vs_torch_y"] = rel(rl["y"], rt["y"])
            cell["liger_y_finite"] = finite_frac(rl["y"])
            cell["torch_y_finite"] = finite_frac(rt["y"])
            cell["liger_dx_finite"] = finite_frac(rl["dx"])
            cell["torch_dx_finite"] = finite_frac(rt["dx"])
        except Exception as e:
            cell["error"] = f"{type(e).__name__}: {e}"
        rows.append(cell)
        print("edge", name, cell, flush=True)
        cleanup()
    return {"rows": rows}


def write_results(data):
    results_json = HERE / "results.json"
    results_md = HERE / "results.md"
    payload = scrub(data)
    results_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        f"# 0035 Liger GroupNorm results",
        "",
        f"- seed: {SEED}",
        f"- eps: {EPS}",
        f"- wall_s: {data.get('wall_s')}",
        f"- peak_mib: {data.get('peak_mib')}",
        f"- gpu: `{data.get('gpu')}`",
        "",
    ]

    def add(title, body):
        lines.append(f"## {title}")
        lines.append("")
        lines.append(body)
        lines.append("")

    num = data.get("numerics") or {}
    if "rows" in num:
        add("1. Numerics vs fp64 / F.group_norm", table(
            ["label", "dtype", "G", "width", "lig_y", "torch_y", "floor_y",
             "lig_dx", "torch_dx", "vs_y", "vs_dx", "vs_dw"],
            [[
                r.get("label"), r.get("dtype"), r.get("groups"), r.get("group_width"),
                (r.get("liger") or {}).get("y_rel"),
                (r.get("torch") or {}).get("y_rel"),
                (r.get("floor") or {}).get("y"),
                (r.get("liger") or {}).get("dx_rel"),
                (r.get("torch") or {}).get("dx_rel"),
                (r.get("liger_vs_torch") or {}).get("y"),
                (r.get("liger_vs_torch") or {}).get("dx"),
                (r.get("liger_vs_torch") or {}).get("dw"),
            ] for r in num["rows"]],
        ))

    ms = data.get("mean_shift") or {}
    if "rows" in ms:
        add("2. Mean-shift / one-pass variance", table(
            ["dtype", "shift", "op_var_rel", "mean_store", "rstd_store",
             "lig_y", "torch_y", "lig_dx", "torch_dx", "vs_y"],
            [[
                r.get("dtype"), r.get("shift"), r.get("one_pass_var_rel_vs_centered"),
                r.get("mean_stored_rel_vs_fp64"), r.get("rstd_stored_rel_vs_fp64"),
                r.get("liger_y_rel"), r.get("torch_y_rel"),
                r.get("liger_dx_rel"), r.get("torch_dx_rel"),
                r.get("liger_vs_torch_y"),
            ] for r in ms["rows"]],
        ))

    st = data.get("stats_dtype") or {}
    if "rows" in st:
        add("3. Mean/RSTD dtype + backward atomic payload", table(
            ["dtype", "mean_dt", "mean_vs_c", "rstd_vs_c", "atomic", "dw_vs_torch"],
            [[
                r.get("dtype"), r.get("mean_dtype"),
                r.get("mean_vs_fp32_centered"), r.get("rstd_vs_fp32_centered"),
                r.get("backward_atomic_payload"), r.get("dw_rel_vs_torch"),
            ] for r in st["rows"]],
        ))
        if st.get("note"):
            lines.append(f"Note: {st['note']}")
            lines.append("")

    det = data.get("determinism") or {}
    if "rows" in det:
        add("4. Determinism (`atomic_add` dW/dB)", table(
            ["dtype", "y", "dx", "dw", "db", "dw_pair", "db_pair", "err"],
            [[
                r.get("dtype"), r.get("y_equal"), r.get("dx_equal"),
                r.get("dw_equal"), r.get("db_equal"),
                r.get("dw_max_pairwise"), r.get("db_max_pairwise"),
                r.get("error"),
            ] for r in det["rows"]],
        ))

    lay = data.get("layouts") or {}
    if "rows" in lay:
        add("5. Layouts", table(
            ["case", "shape", "contig", "vs_torch_y", "vs_torch_dx", "err"],
            [[
                r.get("case"), r.get("shape"), r.get("contiguous"),
                r.get("liger_vs_torch_y"), r.get("liger_vs_torch_dx"),
                r.get("error"),
            ] for r in lay["rows"]],
        ))
        lines.append(f"Module quirks: `{scrub(lay.get('module_quirks'))}`")
        lines.append("")

    lim = data.get("limits") or {}
    if "rows" in lim:
        add("6. Group-width limit", table(
            ["label", "width", "BLOCK", "y_vs_torch", "dx_vs_torch", "err"],
            [[
                r.get("label"), r.get("group_width"), r.get("BLOCK"),
                r.get("y_vs_torch"), r.get("dx_vs_torch"), r.get("error"),
            ] for r in lim["rows"]],
        ))

    ed = data.get("edges") or {}
    if "rows" in ed:
        add("7. Edges", table(
            ["case", "lig_y", "torch_y", "vs", "lig_fin", "torch_fin", "err"],
            [[
                r.get("case"), r.get("liger_y_rel"), r.get("torch_y_rel"),
                r.get("liger_vs_torch_y"), r.get("liger_y_finite"),
                r.get("torch_y_finite"), r.get("error"),
            ] for r in ed["rows"]],
        ))

    mem = data.get("memory") or {}
    if "rows" in mem:
        add("8. Memory / latency (bf16)", table(
            ["label", "lig_fwd", "torch_fwd", "cmp_fwd", "lig_fb", "torch_fb",
             "lig_peak", "torch_peak"],
            [[
                r.get("label"),
                (r.get("liger") or {}).get("bench_fwd_ms"),
                (r.get("torch") or {}).get("bench_fwd_ms"),
                (r.get("compile") or {}).get("bench_fwd_ms"),
                (r.get("liger") or {}).get("bench_fwd_bwd_ms"),
                (r.get("torch") or {}).get("bench_fwd_bwd_ms"),
                (r.get("liger") or {}).get("extra_peak_mib"),
                (r.get("torch") or {}).get("extra_peak_mib"),
            ] for r in mem["rows"]],
        ))

    bw = data.get("bandwidth") or {}
    if "rows" in bw:
        add("9. Bandwidth (bf16, useful ~2·|x|)", table(
            ["label", "lig_GB/s", "torch_GB/s", "cmp_GB/s", "lig_ms", "torch_ms", "lig_fb", "torch_fb"],
            [[
                r.get("label"),
                (r.get("liger") or {}).get("fwd_gbs"),
                (r.get("torch") or {}).get("fwd_gbs"),
                (r.get("compile") or {}).get("fwd_gbs"),
                (r.get("liger") or {}).get("fwd_ms"),
                (r.get("torch") or {}).get("fwd_ms"),
                (r.get("liger") or {}).get("fwd_bwd_ms"),
                (r.get("torch") or {}).get("fwd_bwd_ms"),
            ] for r in bw["rows"]],
        ))
        lines.append(f"Copy ceiling: `{scrub(bw.get('copy'))}`")
        lines.append("")

    results_md.write_text("\n".join(lines), encoding="utf-8")


def main():
    global _PEAK_MIB
    t0 = time.perf_counter()
    print("GPU", GPU, flush=True)
    data = {"gpu": GPU, "seed": SEED, "eps": EPS, "MAX_FUSED_SIZE": MAX_FUSED_SIZE}
    sections = [
        ("numerics", sec_numerics),
        ("mean_shift", sec_mean_shift),
        ("stats_dtype", sec_stats_dtype),
        ("determinism", sec_determinism),
        ("layouts", sec_layouts),
        ("limits", sec_limits),
        ("edges", sec_edges),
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
        data["peak_mib"] = _PEAK_MIB
        write_results(data)
        print(f"== {name} done in {time.perf_counter() - ts:.1f}s", flush=True)
    data["wall_s"] = round(time.perf_counter() - t0, 2)
    data["peak_mib"] = max(_PEAK_MIB, gpu_guard.peak_memory_mib())
    write_results(data)
    print(f"done in {data['wall_s']:.1f}s peak={data['peak_mib']} MiB", flush=True)


if __name__ == "__main__":
    main()
