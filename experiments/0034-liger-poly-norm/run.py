"""Liger-Kernel PolyNorm (`LigerPolyNormFunction` / `poly_norm_forward`).

    y = w0 * rms(x^3) + w1 * rms(x^2) + w2 * rms(x) + b
    rms(u) = u * rsqrt(mean(u^2) + eps)

The forward kernel forms powers and the mean-square in the input dtype
(only `eps` is cast to fp32) and caches three rstds per row. The backward
kernel casts x and dY to fp32 and applies the closed form, with the
correction term using a parenthesized `(rstd * rstd * rstd)`. Default
`in_place=True` writes dX into `grad_output`. `LigerPolyNorm`'s class
docstring says that flag defaults to False; the signature defaults to True.
`calculate_settings` rejects H > 65536. The raw forward reads W as W[0],
W[1], W[2] with no stride. Distinct from 0022 (per-channel RMSNorm).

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
from triton.testing import do_bench  # noqa: E402
from liger_kernel.ops.poly_norm import (  # noqa: E402
    LigerPolyNormFunction,
    _poly_norm_forward_kernel,
    poly_norm_forward,
)
from liger_kernel.ops.utils import calculate_settings  # noqa: E402
from liger_kernel.transformers.functional import liger_poly_norm  # noqa: E402
from liger_kernel.transformers.poly_norm import LigerPolyNorm  # noqa: E402

SEED = 0
DEV = "cuda"
EPS = 1e-6
DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}

torch._dynamo.config.recompile_limit = 64
torch._functorch.config.donated_buffer = False


def eager_poly(x, w, b, eps=EPS):
    def norm(u):
        return u * torch.rsqrt((u * u).mean(dim=-1, keepdim=True) + eps)

    return w[0] * norm(x * x * x) + w[1] * norm(x * x) + w[2] * norm(x) + b


def eager_upcast(x, w, b, eps=EPS):
    y = eager_poly(x.float(), w.float(), b.float(), eps)
    return y.to(x.dtype)


def eager_fp64(x, w, b, eps=EPS):
    return eager_poly(x.double(), w.double(), b.double(), eps)


def stable_fp32_dx(x, w, dy, eps=EPS):
    """Closed-form dX in fp32, multiplying `rstd * S` before `rstd**3`.

    `rstd**3` underflows to a subnormal once rms(x^p) is large, which drops
    the cancellation against `p * x^{p-1} * rstd * dy`. `rstd * S` stays O(n).
    """
    x = x.float()
    w = w.float()
    dy = dy.float()
    n = x.shape[-1]
    dx = torch.zeros_like(x)
    for idx, p in enumerate((3, 2, 1)):
        xp = _power(x, p)
        rstd = torch.rsqrt((xp * xp).mean(dim=-1, keepdim=True) + eps)
        norm = xp * rstd
        half = _power(x, p - 1) * rstd
        sum_dy_xp = (dy * xp).sum(dim=-1, keepdim=True)
        first = p * half * dy
        second = (p / n) * half * norm * (rstd * sum_dy_xp)
        dx = dx + w[idx] * (first - second)
    return dx


def liger_apply(x, w, b, eps=EPS, in_place=False):
    return LigerPolyNormFunction.apply(x, w, b, eps, in_place)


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
        out.append("| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(headers))) + " |")
    return "\n".join(out)


def scrub(o):
    if isinstance(o, dict):
        return {str(k): scrub(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [scrub(v) for v in o]
    if isinstance(o, float):
        if math.isnan(o):
            return "nan"
        if math.isinf(o):
            return "inf" if o > 0 else "-inf"
        return o
    if isinstance(o, (int, str, bool)) or o is None:
        return o
    return str(o)


_PEAK_MIB = 0.0


def cleanup():
    global _PEAK_MIB
    _PEAK_MIB = max(_PEAK_MIB, gpu_guard.peak_memory_mib())
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def master(shape, seed, scale=1.0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return torch.randn(*shape, device=DEV, dtype=torch.float32, generator=g) * scale


def weights(mode, dtype, seed):
    if mode == "init":
        w = torch.full((3,), 1.0 / 3.0, device=DEV, dtype=dtype)
        b = torch.ones((), device=DEV, dtype=dtype)
        return w, b
    g = torch.Generator(device=DEV).manual_seed(seed)
    w = torch.randn(3, device=DEV, dtype=torch.float32, generator=g).to(dtype)
    b = torch.randn((), device=DEV, dtype=torch.float32, generator=g).to(dtype)
    return w, b


def stats(a, b):
    try:
        a = a.detach().reshape(-1).double()
        b = b.detach().reshape(-1).double()
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
    if a.shape != b.shape:
        return {"error": f"shape {tuple(a.shape)} vs {tuple(b.shape)}"}
    a_fin = torch.isfinite(a)
    b_fin = torch.isfinite(b)
    out = {
        "a_finite": float(a_fin.float().mean()) if a.numel() else None,
        "b_finite": float(b_fin.float().mean()) if b.numel() else None,
    }
    if a.numel() == 0:
        return out
    out["a_max"] = float(a[a_fin].abs().max()) if a_fin.any() else None
    out["b_max"] = float(b[b_fin].abs().max()) if b_fin.any() else None
    both = a_fin & b_fin
    out["both_finite"] = float(both.float().mean())
    if both.any():
        out["max_abs_finite"] = float((a[both] - b[both]).abs().max())
    if bool(a_fin.all()) and bool(b_fin.all()):
        diff = a - b
        out["max_abs"] = float(diff.abs().max())
        den = float(b.norm())
        out["abs_l2"] = float(diff.norm())
        if den > 1e-12:
            out["rel"] = float(diff.norm() / den)
        elif out["abs_l2"] < 1e-12:
            out["rel"] = 0.0
        else:
            out["rel"] = None
    return out


def run_case(fn, x, w, b, dy, eps=EPS):
    x = x.detach().clone().requires_grad_(True)
    w = w.detach().clone().requires_grad_(True)
    b = b.detach().clone().requires_grad_(True)
    try:
        y = fn(x, w, b, eps)
        grad = dy.detach().to(dtype=y.dtype)
        y.backward(grad)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
    if x.grad is None or w.grad is None or b.grad is None:
        return {"error": "missing grad", "y_finite": float(torch.isfinite(y).float().mean())}
    return {
        "y": y.detach(),
        "dx": x.grad.detach(),
        "dw": w.grad.detach(),
        "db": b.grad.detach(),
    }


def compare_impls(x, w, b, dy, eps=EPS):
    """x/w/b/dy are the dtype under test. fp64 reference casts those tensors."""
    ref = run_case(eager_fp64, x, w, b, dy, eps)
    if "error" in ref:
        return {"error": f"fp64: {ref['error']}"}
    out = {}
    for name, fn in (
        ("liger", lambda x, w, b, eps: liger_apply(x, w, b, eps, False)),
        ("eager", eager_poly),
        ("upcast", eager_upcast),
    ):
        got = run_case(fn, x, w, b, dy, eps)
        if "error" in got:
            out[name] = got
            continue
        out[name] = {
            "y": stats(got["y"], ref["y"]),
            "dx": stats(got["dx"], ref["dx"]),
            "dw": stats(got["dw"], ref["dw"]),
            "db": stats(got["db"], ref["db"]),
        }
    floor = {}
    for key in ("y", "dx", "dw", "db"):
        floor[key] = stats(ref[key].to(x.dtype), ref[key])
    out["floor"] = floor
    return out


def rel_of(cell, impl, key):
    if not isinstance(cell, dict):
        return None
    block = cell.get(impl)
    if not isinstance(block, dict):
        return None
    part = block.get(key)
    if not isinstance(part, dict):
        return None
    return part.get("rel")


def finite_of(cell, impl, key, field):
    block = cell.get(impl) if isinstance(cell, dict) else None
    if not isinstance(block, dict):
        return None
    if "error" in block and key not in block:
        return block.get("error")
    part = block.get(key)
    if not isinstance(part, dict):
        return None
    return part.get(field)


def sec_compile_cold():
    rows = []
    w = torch.ones(3, device=DEV, dtype=torch.bfloat16)
    b = torch.ones((), device=DEV, dtype=torch.bfloat16)
    for H in (1024, 2048, 4096, 4097, 8192):
        x = torch.randn(128, H, device=DEV, dtype=torch.bfloat16)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            poly_norm_forward(x, w, b, EPS)
            torch.cuda.synchronize()
            cold = time.perf_counter() - t0
            t0 = time.perf_counter()
            poly_norm_forward(x, w, b, EPS)
            torch.cuda.synchronize()
            warm = time.perf_counter() - t0
            block, warps = calculate_settings(H)
            rows.append({
                "H": H, "cold_s": cold, "warm_s": warm,
                "cold_over_warm": cold / warm if warm > 0 else None,
                "BLOCK": block, "warps": warps,
            })
        except Exception as e:
            rows.append({"H": H, "error": f"{type(e).__name__}: {e}"})
        print(" cold", rows[-1], flush=True)
        cleanup()
    return {"rows": rows}


def sec_numerics():
    rows = []
    shape = (256, 1024)
    cases = []
    for dtype_name in ("fp32", "fp16", "bf16"):
        for scale in (0.5, 2.0):
            for mode in ("init", "random"):
                cases.append((dtype_name, scale, mode, shape))
    cases.append(("bf16", 1.0, "init", (128, 2049)))
    cases.append(("fp32", 1.0, "init", (128, 768)))
    for i, (dtype_name, scale, mode, (T, H)) in enumerate(cases):
        dtype = DTYPES[dtype_name]
        x32 = master((T, H), SEED + i, scale)
        x = x32.to(dtype)
        w, b = weights(mode, dtype, SEED + 100 + i)
        dy = master((T, H), SEED + 200 + i).to(dtype)
        cell = compare_impls(x, w, b, dy)
        cell.update({
            "dtype": dtype_name, "scale": scale, "weights": mode,
            "T": T, "H": H,
            "x_max": float(x32.abs().max()),
            "x_finite": float(torch.isfinite(x).float().mean()),
        })
        rows.append(cell)
        print(
            " num", dtype_name, "scale", scale, mode, "H", H,
            "y", rel_of(cell, "liger", "y"),
            "dx", rel_of(cell, "liger", "dx"),
            "eager_y", rel_of(cell, "eager", "y"),
            "up_y", rel_of(cell, "upcast", "y"),
            flush=True,
        )
        cleanup()
    return {"rows": rows}


def _power(x, p):
    y = torch.ones_like(x)
    for _ in range(p):
        y = y * x
    return y


def sec_rstd():
    """Cached forward rstd vs dtype-native and fp32-accumulation references."""
    rows = []
    T, H = 64, 512
    for dtype_name, scale in (
        ("fp32", 1.0), ("fp16", 1.0), ("fp16", 8.0), ("bf16", 1.0), ("bf16", 32.0),
    ):
        dtype = DTYPES[dtype_name]
        x = master((T, H), SEED + 7, scale).to(dtype)
        w, b = weights("init", dtype, SEED)
        cell = {"dtype": dtype_name, "scale": scale, "x_max": float(x.float().abs().max())}
        try:
            _Y, _X, rstd, block, warps = poly_norm_forward(x, w, b, EPS)
            cell["BLOCK"] = block
            cell["warps"] = warps
        except Exception as e:
            cell["error"] = f"{type(e).__name__}: {e}"
            rows.append(cell)
            continue
        for pi, p in enumerate((3, 2, 1)):
            # dtype powers vs powers formed after an fp32 cast of x
            xp = _power(x, p)
            xp32 = _power(x.float(), p)
            r_dt = torch.rsqrt((xp * xp).mean(dim=-1) + EPS).float()
            r32 = torch.rsqrt((xp32 * xp32).mean(dim=-1) + EPS)
            cell[f"p{p}"] = {
                "liger_vs_dtype": stats(rstd[:, pi], r_dt),
                "liger_vs_fp32": stats(rstd[:, pi], r32),
                "dtype_finite": float(torch.isfinite(r_dt).float().mean()),
                "fp32_finite": float(torch.isfinite(r32).float().mean()),
                "liger_finite": float(torch.isfinite(rstd[:, pi]).float().mean()),
            }
        rows.append(cell)
        p3 = cell["p3"]
        print(
            " rstd", dtype_name, scale,
            "vs_dt", p3["liger_vs_dtype"].get("rel"),
            "vs_fp32", p3["liger_vs_fp32"].get("rel"),
            "dt_fin", p3["dtype_finite"],
            flush=True,
        )
        cleanup()
    return {"rows": rows}


def sec_scale():
    rows = []
    T, H = 32, 128
    scales = (0.5, 1, 2, 4, 8, 16, 32, 64, 128)
    for dtype_name in ("fp16", "bf16", "fp32"):
        dtype = DTYPES[dtype_name]
        for s_i, scale in enumerate(scales):
            x32 = master((T, H), SEED + 3, scale)
            x = x32.to(dtype)
            w, b = weights("init", dtype, SEED)
            dy = torch.ones(T, H, device=DEV, dtype=dtype)
            cell = compare_impls(x, w, b, dy)
            cell.update({
                "dtype": dtype_name, "scale": scale,
                "x_max": float(x32.abs().max()),
                "x_finite": float(torch.isfinite(x).float().mean()),
            })
            # fp64 term RMS on the real-valued master (init weights, cast to fp64)
            w64 = w.double()
            try:
                def nrm(u):
                    return u * torch.rsqrt((u * u).mean(dim=-1, keepdim=True) + EPS)

                z = x32.double()
                terms = [w64[0] * nrm(z * z * z), w64[1] * nrm(z * z), w64[2] * nrm(z)]
                cell["term_rms_fp64"] = [
                    None if not torch.isfinite(t).all() else float(t.square().mean().sqrt())
                    for t in terms
                ]
            except Exception as e:
                cell["term_rms_fp64"] = f"{type(e).__name__}: {e}"
            rows.append(cell)
            print(
                " scale", dtype_name, scale,
                "xfin", cell["x_finite"],
                "liger_yfin", finite_of(cell, "liger", "y", "a_finite"),
                "up_yfin", finite_of(cell, "upcast", "y", "a_finite"),
                "liger_y", rel_of(cell, "liger", "y"),
                "liger_dx", rel_of(cell, "liger", "dx"),
                flush=True,
            )
            cleanup()
    # one outlier in an otherwise O(1) fp32 / bf16 row
    for dtype_name, outlier in (("fp32", 1e5), ("bf16", 65536.0), ("fp16", 32.0)):
        dtype = DTYPES[dtype_name]
        x32 = master((16, 128), SEED + 9, 1.0)
        x32 = x32.clone()
        x32[0, 0] = outlier
        x = x32.to(dtype)
        w, b = weights("init", dtype, SEED)
        dy = torch.ones_like(x)
        cell = compare_impls(x, w, b, dy)
        cell.update({
            "dtype": dtype_name, "scale": "outlier", "outlier": outlier,
            "x_finite": float(torch.isfinite(x).float().mean()),
        })
        rows.append(cell)
        print(" outlier", dtype_name, outlier, "dx", rel_of(cell, "liger", "dx"), flush=True)
        cleanup()
    return {"rows": rows}


def _assoc(fill, power):
    c = torch.tensor(float(fill), dtype=torch.float32)
    xp = torch.ones((), dtype=torch.float32)
    for _ in range(power):
        xp = xp * c
    r = torch.rsqrt(xp * xp + EPS)
    r3 = (r * r) * r
    xodd = torch.ones((), dtype=torch.float32)
    for _ in range(2 * power - 1):
        xodd = xodd * c
    paren = xodd * r3
    chain = xodd * r * r * r

    def pack(t):
        if not torch.isfinite(t):
            return "nonfinite"
        v = float(t)
        if v == 0.0:
            return 0.0
        return v

    return {"rstd": pack(r), "rstd3": pack(r3), "paren_xodd_r3": pack(paren), "chain": pack(chain)}


def _first_term(fill, power):
    """fp64 |p * x^{p-1} * rstd| for dy = 1 on a constant row (the uncancelled piece)."""
    c = abs(float(fill))
    if c == 0:
        return None
    xp = c ** power
    r = (xp * xp + EPS) ** -0.5
    return abs(power * (c ** (power - 1)) * r)


def sec_cancel():
    rows = []
    fills = (1.0, 10.0, 100.0, 1e3, 1e4, 3e4, 1e5, 3e5, 1e6, 2e6, 4e6)
    modes = {
        "p1": (0.0, 0.0, 1.0),
        "p2": (0.0, 1.0, 0.0),
        "p3": (1.0, 0.0, 0.0),
        "mix": (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
    }
    T, H = 4, 128
    for fill in fills:
        assoc = {f"p{p}": _assoc(fill, p) for p in (1, 2, 3)}
        first = {f"p{p}": _first_term(fill, p) for p in (1, 2, 3)}
        for mode, triple in modes.items():
            w = torch.tensor(triple, device=DEV, dtype=torch.float32)
            b = torch.zeros((), device=DEV, dtype=torch.float32)
            x = torch.full((T, H), float(fill), device=DEV, dtype=torch.float32)
            dy = torch.ones(T, H, device=DEV, dtype=torch.float32)
            cell = compare_impls(x, w, b, dy)
            ref = run_case(eager_fp64, x, w, b, dy)
            if "error" not in ref:
                cell["stable_dx"] = stats(stable_fp32_dx(x, w, dy), ref["dx"])
            p = {"p1": 1, "p2": 2, "p3": 3}.get(mode)
            dx_max = None
            if p is not None:
                dx_max = finite_of(cell, "liger", "dx", "a_max")
            cell.update({
                "fill": fill, "mode": mode, "assoc": assoc, "first_term": first,
                "liger_dx_over_first": (
                    None if p is None or not first.get(f"p{p}") or not isinstance(dx_max, float)
                    else dx_max / first[f"p{p}"]
                ),
            })
            rows.append(cell)
            print(
                " cancel", fill, mode,
                "liger_dx", rel_of(cell, "liger", "dx"),
                "eager_dx", rel_of(cell, "eager", "dx"),
                "dx_max", finite_of(cell, "liger", "dx", "a_max"),
                "ref_max", finite_of(cell, "liger", "dx", "b_max"),
                "stable", (cell.get("stable_dx") or {}).get("rel"),
                "over_first", cell["liger_dx_over_first"],
                flush=True,
            )
            cleanup()
    return {"rows": rows, "T": T, "H": H, "dy": "ones", "bias": 0}


def _param_default(fn, name):
    target = inspect.unwrap(fn)
    return inspect.signature(target).parameters[name].default


def _signature_defaults():
    mod = _param_default(LigerPolyNorm.__init__, "in_place")
    fn = _param_default(LigerPolyNormFunction.forward, "in_place")
    functional = _param_default(liger_poly_norm, "in_place")
    doc = LigerPolyNorm.__doc__ or ""
    return {
        "module_signature_default": mod,
        "function_signature_default": fn,
        "functional_signature_default": functional,
        "module_doc_says_default_false": "default: False" in doc,
        "module_doc_excerpt": " ".join(doc.split())[:400],
    }


def sec_inplace():
    info = _signature_defaults()
    dtype = torch.bfloat16
    T, H = 32, 256
    x0 = master((T, H), SEED + 11).to(dtype)
    w0, b0 = weights("random", dtype, SEED + 12)

    def fresh():
        return (
            x0.detach().clone().requires_grad_(True),
            w0.detach().clone().requires_grad_(True),
            b0.detach().clone().requires_grad_(True),
        )

    rows = []
    # explicit dy mutation, default in_place (omit the flag) and forced False
    for label, use_default in (("default", True), ("in_place_false", False)):
        x, w, b = fresh()
        if use_default:
            y = LigerPolyNormFunction.apply(x, w, b, EPS)
        else:
            y = LigerPolyNormFunction.apply(x, w, b, EPS, False)
        dy = torch.randn_like(y)
        before = dy.clone()
        ptr = dy.data_ptr()
        y.backward(dy)
        rows.append({
            "case": label,
            "dy_mutated": not torch.equal(dy, before),
            "same_ptr": dy.data_ptr() == ptr,
            "dx_aliases_dy": x.grad is not None and x.grad.data_ptr() == dy.data_ptr(),
            "dx_matches_clone_path": None,
        })

    # reference grads with fresh dy each time
    x, w, b = fresh()
    y = LigerPolyNormFunction.apply(x, w, b, EPS, False)
    dy = torch.randn_like(y)
    dy_orig = dy.clone()
    y.backward(dy_orig.clone())
    ref_dx = x.grad.detach().clone()

    # second backward reuses the mutated dy
    x, w, b = fresh()
    y = LigerPolyNormFunction.apply(x, w, b, EPS, True)
    dy = dy_orig.clone()
    y.backward(dy, retain_graph=True)
    g1 = x.grad.detach().clone()
    x.grad = None
    y.backward(dy)
    g2 = x.grad.detach().clone()

    x, w, b = fresh()
    y = LigerPolyNormFunction.apply(x, w, b, EPS, False)
    y.backward(dy_orig.clone(), retain_graph=True)
    r1 = x.grad.detach().clone()
    x.grad = None
    y.backward(dy_orig.clone())
    r2 = x.grad.detach().clone()

    # two modules, shared upstream grad tensor (sequential)
    def two_step(in_place):
        x1, w1, b1 = fresh()
        x2, w2, b2 = fresh()
        y1 = LigerPolyNormFunction.apply(x1, w1, b1, EPS, in_place)
        y2 = LigerPolyNormFunction.apply(x2, w2, b2, EPS, in_place)
        g = dy_orig.clone()
        y1.backward(g)
        y2.backward(g)
        return x1.grad.detach(), x2.grad.detach()

    s_dx1, s_dx2 = two_step(True)
    c_dx1, c_dx2 = two_step(False)

    # strided grad_output carrying the same values as dy_orig
    x, w, b = fresh()
    y = LigerPolyNormFunction.apply(x, w, b, EPS, True)
    buf = torch.empty(T, H + 4, device=DEV, dtype=dtype)
    sentinel = torch.full((T, 4), 3.25, device=DEV, dtype=dtype)
    buf[:, :H] = dy_orig
    buf[:, H:] = sentinel
    dy_view = buf[:, :H]
    view_before = dy_view.clone()
    y.backward(dy_view)
    strided = {
        "view_mutated": not torch.equal(dy_view, view_before),
        "canary_ok": torch.equal(buf[:, H:], sentinel),
        "dx_rel_vs_oop_ref": stats(x.grad, ref_dx).get("rel") if x.grad is not None else None,
    }

    # module default path mutates a contiguous dy
    m = LigerPolyNorm(eps=EPS).to(device=DEV, dtype=dtype)
    with torch.no_grad():
        m.weight.copy_(w0)
        m.bias.copy_(b0)
    xm = x0.detach().clone().requires_grad_(True)
    ym = m(xm)
    dy_m = dy_orig.clone()
    before_m = dy_m.clone()
    ym.backward(dy_m)

    info["rows"] = rows
    info["module_in_place_attr"] = m.in_place
    info["module_dy_mutated"] = not torch.equal(dy_m, before_m)
    info["second_bwd"] = {
        "in_place_first_vs_oop": stats(g1, r1).get("rel"),
        "in_place_second_vs_oop": stats(g2, r2).get("rel"),
        "oop_second_vs_first": stats(r2, r1).get("rel"),
        "in_place_second_vs_first": stats(g2, g1).get("rel"),
    }
    info["shared_dy"] = {
        "in_place_second_vs_oop": stats(s_dx2, c_dx2).get("rel"),
        "in_place_first_vs_oop": stats(s_dx1, c_dx1).get("rel"),
    }
    info["strided_dy"] = strided
    info["ref_dx_finite"] = float(torch.isfinite(ref_dx).float().mean())
    print(" inplace", info["second_bwd"], "shared", info["shared_dy"], "mod_mut", info["module_dy_mutated"], flush=True)
    cleanup()
    return info


def sec_layouts():
    rows = []
    dtype = torch.bfloat16
    T, H = 16, 128
    x = master((T, H), SEED + 4).to(dtype)
    w, b = weights("random", dtype, SEED + 5)
    dy = master((T, H), SEED + 6).to(dtype)
    ref = run_case(lambda x, w, b, eps: liger_apply(x, w, b, eps, False), x, w, b, dy)

    def check(name, xx, ww, bb, dyy):
        got = run_case(lambda x, w, b, eps: liger_apply(x, w, b, eps, False), xx, ww, bb, dyy)
        cell = {"case": name}
        if "error" in ref:
            cell["error"] = ref["error"]
        elif "error" in got:
            cell["error"] = got["error"]
        else:
            cell["y"] = stats(got["y"], ref["y"])
            cell["dx"] = stats(got["dx"], ref["dx"])
            cell["dw"] = stats(got["dw"], ref["dw"])
        return cell

    buf = torch.empty(T, H + 4, device=DEV, dtype=dtype)
    buf[:, :H] = x
    buf[:, H:] = 3.25
    canary = buf[:, H:].clone()
    rows.append(check("row_strided_x", buf[:, :H], w, b, dy))
    rows[-1]["input_canary_ok"] = bool(torch.equal(buf[:, H:], canary))

    base = torch.empty(H, T, device=DEV, dtype=dtype)
    base.copy_(x.T)
    rows.append(check("transposed_x", base.T, w, b, dy))

    x3 = x.view(2, T // 2, H)
    dy3 = dy.view(2, T // 2, H)
    got3 = run_case(lambda x, w, b, eps: liger_apply(x, w, b, eps, False), x3, w, b, dy3)
    cell3 = {"case": "view_3d"}
    if "error" in got3:
        cell3["error"] = got3["error"]
    else:
        cell3["y"] = stats(got3["y"].reshape_as(ref["y"]), ref["y"])
        cell3["dx"] = stats(got3["dx"].reshape_as(ref["dx"]), ref["dx"])
    rows.append(cell3)

    w_buf = torch.zeros(6, device=DEV, dtype=dtype)
    w_buf[0::2] = w
    w_strided = w_buf[0::2]
    rows.append(check("strided_weight_function", x, w_strided, b, dy))
    rows[-1]["weight_stride"] = tuple(w_strided.stride())
    rows[-1]["weight_contig"] = bool(w_strided.is_contiguous())

    # raw forward: strided W and transposed X
    raw = {}
    try:
        y_raw, _, _, _, _ = poly_norm_forward(x, w_strided, b, EPS)
        y_ok, _, _, _, _ = poly_norm_forward(x, w.contiguous(), b, EPS)
        raw["strided_w_vs_contig"] = stats(y_raw, y_ok)
    except Exception as e:
        raw["strided_w_error"] = f"{type(e).__name__}: {e}"
    try:
        y_t, _, _, _, _ = poly_norm_forward(base.T, w, b, EPS)
        raw["transposed_vs_function"] = stats(y_t, ref["y"])
    except Exception as e:
        raw["transposed_error"] = f"{type(e).__name__}: {e}"

    # direct kernel canary: Y has padding columns, column stride is 1
    pad = 8
    Y = torch.full((T, H + pad), 3.25, device=DEV, dtype=dtype)
    RSTD = torch.empty((T, 3), device=DEV, dtype=torch.float32)
    block, warps = calculate_settings(H)
    try:
        _poly_norm_forward_kernel[(T,)](
            Y, Y.stride(0), x, x.stride(0), w, b, RSTD, RSTD.stride(0),
            H, EPS, BLOCK_SIZE=block, num_warps=warps,
        )
        raw["kernel_canary_ok"] = bool(torch.equal(Y[:, H:], torch.full((T, pad), 3.25, device=DEV, dtype=dtype)))
        y_fn, _, rstd_fn, _, _ = poly_norm_forward(x, w, b, EPS)
        raw["kernel_vs_wrapper_y"] = stats(Y[:, :H], y_fn)
        raw["kernel_vs_wrapper_rstd"] = stats(RSTD, rstd_fn)
    except Exception as e:
        raw["kernel_canary_error"] = f"{type(e).__name__}: {e}"

    # module vs function, same weights, in_place False
    m = LigerPolyNorm(eps=EPS, in_place=False).to(device=DEV, dtype=dtype)
    with torch.no_grad():
        m.weight.copy_(w)
        m.bias.copy_(b)
    xm = x.detach().clone().requires_grad_(True)
    ym = m(xm)
    ym.backward(dy)
    module_vs = {
        "y": stats(ym, ref["y"]),
        "dx": stats(xm.grad, ref["dx"]),
        "dw": stats(m.weight.grad, ref["dw"]),
        "db": stats(m.bias.grad, ref["db"]),
    }

    # create_graph / double backward
    double = {}
    try:
        xd = x.detach().clone().requires_grad_(True)
        yd = liger_apply(xd, w.detach(), b.detach(), EPS, False)
        yd.sum().backward(create_graph=True)
        double["create_graph"] = "ok"
    except Exception as e:
        double["create_graph"] = f"{type(e).__name__}: {e}"

    print(" layouts", [(r["case"], r.get("error") or (r.get("y") or {}).get("rel")) for r in rows], flush=True)
    print(" raw", raw, flush=True)
    cleanup()
    return {"rows": rows, "raw_forward": raw, "module_vs_function": module_vs, "double_backward": double}


def sec_db():
    rows = []
    for dtype_name, T, H in (("fp32", 1024, 1023), ("bf16", 1024, 1023), ("fp16", 1024, 1023), ("bf16", 512, 512)):
        dtype = DTYPES[dtype_name]
        exact = float(T * H)
        x = master((T, H), SEED + 8, 1.0).to(dtype)
        w, b = weights("init", dtype, SEED)
        dy = torch.ones(T, H, device=DEV, dtype=dtype)
        cell = {"dtype": dtype_name, "T": T, "H": H, "exact_sum": exact}
        rounded = torch.tensor(exact, dtype=dtype)
        cell["dtype_round"] = float(rounded.float())
        for name, fn in (
            ("liger", lambda x, w, b, eps: liger_apply(x, w, b, eps, False)),
            ("eager", eager_poly),
            ("upcast", eager_upcast),
        ):
            got = run_case(fn, x, w, b, dy)
            if "error" in got:
                cell[name] = got
            else:
                cell[name] = {
                    "db": float(got["db"].float().reshape(-1)[0]),
                    "db_dtype": str(got["db"].dtype),
                    "abs_err_vs_exact": float((got["db"].float().reshape(-1)[0] - exact).abs()),
                    "abs_err_vs_dtype_round": float((got["db"].float().reshape(-1)[0] - rounded.float()).abs()),
                }
        rows.append(cell)
        print(" db", dtype_name, T, H, "liger", cell.get("liger"), flush=True)
        cleanup()
    return {"rows": rows}


def sec_determinism():
    rows = []
    for dtype_name in ("fp32", "bf16"):
        dtype = DTYPES[dtype_name]
        x = master((128, 1024), SEED + 15).to(dtype)
        w, b = weights("random", dtype, SEED + 16)
        dy = master((128, 1024), SEED + 17).to(dtype)
        packs = []
        for _ in range(6):
            got = run_case(lambda x, w, b, eps: liger_apply(x, w, b, eps, False), x, w, b, dy)
            if "error" in got:
                rows.append({"dtype": dtype_name, "error": got["error"]})
                packs = None
                break
            packs.append(got)
        if packs is None:
            continue
        def all_eq(key):
            return all(torch.equal(packs[0][key], p[key]) for p in packs[1:])
        rows.append({
            "dtype": dtype_name, "repeats": 6,
            "y_equal": all_eq("y"), "dx_equal": all_eq("dx"),
            "dw_equal": all_eq("dw"), "db_equal": all_eq("db"),
        })
        print(" det", rows[-1], flush=True)
        cleanup()
    return {"rows": rows}


def sec_limits():
    rows = []
    dtype = torch.bfloat16
    w = torch.ones(3, device=DEV, dtype=dtype)
    b = torch.ones((), device=DEV, dtype=dtype)
    for H in (1, 2, 3, 768, 2049, 4096, 8192, 16384, 32768, 65536, 65537):
        T = 2 if H >= 8192 else 8
        cell = {"H": H, "T": T}
        try:
            block, warps = calculate_settings(H)
            cell["BLOCK"] = block
            cell["warps"] = warps
        except Exception as e:
            cell["settings_error"] = f"{type(e).__name__}: {e}"
            rows.append(cell)
            print(" limit", cell, flush=True)
            continue
        x = torch.randn(T, H, device=DEV, dtype=dtype)
        dy = torch.randn(T, H, device=DEV, dtype=dtype)
        got = run_case(lambda x, w, b, eps: liger_apply(x, w, b, eps, False), x, w, b, dy)
        if "error" in got:
            cell["error"] = got["error"]
        else:
            ref = run_case(eager_upcast, x, w, b, dy)
            if "error" in ref:
                cell["ref_error"] = ref["error"]
                cell["y_finite"] = float(torch.isfinite(got["y"]).float().mean())
            else:
                cell["y"] = stats(got["y"], ref["y"])
                cell["dx"] = stats(got["dx"], ref["dx"])
        rows.append(cell)
        print(" limit", H, cell.get("error") or cell.get("settings_error") or (cell.get("y") or {}).get("rel"), flush=True)
        cleanup()
    return {"rows": rows}


_COMPILED = {"fn": None, "error": None}


def get_compiled():
    if _COMPILED["fn"] is not None or _COMPILED["error"] is not None:
        return _COMPILED["fn"]
    try:
        fn = torch.compile(eager_poly, dynamic=True)
        x = torch.randn(64, 256, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn(3, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        b = torch.randn((), device=DEV, dtype=torch.bfloat16, requires_grad=True)
        y = fn(x, w, b, EPS)
        y.backward(torch.randn_like(y))
        torch.cuda.synchronize()
        _COMPILED["fn"] = fn
        cleanup()
    except Exception as e:
        _COMPILED["error"] = f"{type(e).__name__}: {e}"
    return _COMPILED["fn"]


def _bench(fn, warmup, rep):
    try:
        return float(do_bench(fn, warmup=warmup, rep=rep))
    except Exception as e:
        return f"{type(e).__name__}: {e}"


def gbs(ms, nbytes):
    if not isinstance(ms, (int, float)) or ms <= 0:
        return None
    return (nbytes / 1e9) / (ms / 1e3)


def sec_memory():
    rows = []
    dtype = torch.bfloat16
    compiled = get_compiled()
    shapes = (("Llama-3.2-1B-ish", 4096, 2048), ("Llama-3-8B-hidden", 8192, 4096))
    for label, T, H in shapes:
        x = master((T, H), SEED + H, 1.0).to(dtype)
        w, b = weights("init", dtype, SEED)
        dy = torch.randn(T, H, device=DEV, dtype=dtype)
        variants = {
            "liger_inplace": lambda x, w, b, eps: liger_apply(x, w, b, eps, True),
            "liger_oop": lambda x, w, b, eps: liger_apply(x, w, b, eps, False),
            "eager": eager_poly,
        }
        if compiled is not None:
            variants["compile"] = compiled
        cell = {"label": label, "T": T, "H": H, "input_mib": T * H * 2 / 2**20}
        if _COMPILED["error"]:
            cell["compile_error"] = _COMPILED["error"]
        for name, fn in variants.items():
            cleanup()
            try:
                xx = x.detach().clone().requires_grad_(True)
                ww = w.detach().clone().requires_grad_(True)
                bb = b.detach().clone().requires_grad_(True)
                torch.cuda.synchronize()
                base = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                y = fn(xx, ww, bb, EPS)
                torch.cuda.synchronize()
                fwd_ms = (time.perf_counter() - t0) * 1e3
                held = (torch.cuda.memory_allocated() - base) / 2**20
                y.backward(dy.clone())
                torch.cuda.synchronize()
                peak = (torch.cuda.max_memory_allocated() - base) / 2**20

                def fwd_only():
                    with torch.no_grad():
                        fn(x, w, b, EPS)

                def fwd_bwd():
                    xx2 = x.detach().clone().requires_grad_(True)
                    ww2 = w.detach().clone().requires_grad_(True)
                    bb2 = b.detach().clone().requires_grad_(True)
                    yy = fn(xx2, ww2, bb2, EPS)
                    yy.backward(dy.clone())

                cell[name] = {
                    "fwd_ms_once": fwd_ms,
                    "extra_held_mib": held,
                    "extra_peak_mib": peak,
                    "bench_fwd_ms": _bench(fwd_only, 5, 20),
                    "bench_fwd_bwd_ms": _bench(fwd_bwd, 3, 10),
                }
            except Exception as e:
                cell[name] = {"error": f"{type(e).__name__}: {e}"}
            print(" mem", label, name, cell[name], flush=True)
            cleanup()
        # one correctness sample of compile vs eager on this shape's first rows would be expensive;
        # check a small slice of weights instead, once.
        rows.append(cell)
    if compiled is not None:
        x = master((128, 1024), SEED).to(dtype)
        w, b = weights("init", dtype, SEED)
        dy = torch.randn_like(x)
        a = run_case(eager_poly, x, w, b, dy)
        c = run_case(compiled, x, w, b, dy)
        rows.append({
            "compile_vs_eager": {
                "y": stats(c["y"], a["y"]) if "error" not in c and "error" not in a else c.get("error") or a.get("error"),
                "dx": stats(c["dx"], a["dx"]) if "error" not in c and "error" not in a else None,
            }
        })
    return {"rows": rows, "compile_error": _COMPILED["error"]}


def sec_bandwidth():
    rows = []
    dtype = torch.bfloat16
    T = 4096
    compiled = get_compiled()
    # copy ceiling
    n = T * 8192
    aa = torch.empty(n, device=DEV, dtype=dtype)
    bb = torch.empty_like(aa)
    copy_ms = _bench(lambda: bb.copy_(aa), 10, 30)
    copy = {"bytes": n * 2 * 2, "ms": copy_ms, "gbs": gbs(copy_ms, n * 2 * 2)}
    for H in (256, 768, 1024, 2048, 2049, 4096, 8192):
        x = torch.randn(T, H, device=DEV, dtype=dtype)
        w, b = weights("init", dtype, SEED)
        dy = torch.randn(T, H, device=DEV, dtype=dtype)
        elem = 2
        # forward: read X, write Y, write RSTD (T, 3) fp32
        fwd_bytes = T * H * elem * 2 + T * 3 * 4
        # backward in_place: read X, read dY, write dX, read RSTD
        bwd_bytes = T * H * elem * 3 + T * 3 * 4
        cell = {"H": H, "T": T, "fwd_bytes": fwd_bytes, "bwd_bytes": bwd_bytes}
        variants = {
            "liger_inplace": lambda x, w, b, eps: liger_apply(x, w, b, eps, True),
            "liger_oop": lambda x, w, b, eps: liger_apply(x, w, b, eps, False),
            "eager": eager_poly,
        }
        if compiled is not None:
            variants["compile"] = compiled

        def time_variant(fn):
            def fwd():
                with torch.no_grad():
                    fn(x, w, b, EPS)

            def fb():
                xx = x.detach().clone().requires_grad_(True)
                ww = w.detach().clone().requires_grad_(True)
                bb = b.detach().clone().requires_grad_(True)
                yy = fn(xx, ww, bb, EPS)
                yy.backward(dy.clone())

            ms_f = _bench(fwd, 5, 30)
            ms_b = _bench(fb, 3, 12)
            return {
                "fwd_ms": ms_f,
                "fwd_gbs": gbs(ms_f, fwd_bytes),
                "fwd_bwd_ms": ms_b,
                "fwd_bwd_gbs": gbs(ms_b, fwd_bytes + bwd_bytes),
            }

        for name, fn in variants.items():
            try:
                cell[name] = time_variant(fn)
            except Exception as e:
                cell[name] = {"error": f"{type(e).__name__}: {e}"}
        rows.append(cell)
        print(
            " bw", H,
            "liger", (cell.get("liger_inplace") or {}).get("fwd_gbs"),
            "eager", (cell.get("eager") or {}).get("fwd_gbs"),
            "compile", (cell.get("compile") or {}).get("fwd_gbs"),
            flush=True,
        )
        cleanup()
    return {"rows": rows, "copy": copy, "compile_error": _COMPILED["error"]}


def write_results(data):
    results_json = HERE / "results.json"
    results_md = HERE / "results.md"
    results_json.write_text(json.dumps(scrub(data), indent=2), encoding="utf-8")
    lines = [
        "# 0034 — Liger PolyNorm results",
        "",
        f"GPU: {data.get('gpu')}",
        f"Peak allocated (tracker): {data.get('peak_mib')} MiB",
        f"Wall time: {data.get('wall_s')}",
        "",
    ]

    def add(title, body):
        lines.append(f"## {title}")
        lines.append("")
        lines.append(body)
        lines.append("")

    comp = data.get("compile_cold") or {}
    if "rows" in comp:
        add("1. Compile cold vs warm", table(
            ["H", "cold_s", "warm_s", "cold/warm", "BLOCK", "warps", "err"],
            [[r.get("H"), r.get("cold_s"), r.get("warm_s"), r.get("cold_over_warm"),
              r.get("BLOCK"), r.get("warps"), r.get("error")] for r in comp["rows"]],
        ))
    else:
        add("1. Compile cold vs warm", fmt(comp.get("error")))

    num = data.get("numerics") or {}
    if "rows" in num:
        add("2. Numerics vs fp64", table(
            ["dtype", "scale", "w", "H", "lig_y", "eag_y", "up_y", "floor_y",
             "lig_dx", "eag_dx", "up_dx", "lig_dw", "lig_db"],
            [[
                r.get("dtype"), r.get("scale"), r.get("weights"), r.get("H"),
                rel_of(r, "liger", "y"), rel_of(r, "eager", "y"), rel_of(r, "upcast", "y"),
                (r.get("floor") or {}).get("y", {}).get("rel") if isinstance(r.get("floor"), dict) else None,
                rel_of(r, "liger", "dx"), rel_of(r, "eager", "dx"), rel_of(r, "upcast", "dx"),
                rel_of(r, "liger", "dw"), rel_of(r, "liger", "db"),
            ] for r in num["rows"]],
        ))

    rstd = data.get("rstd") or {}
    if "rows" in rstd:
        rrows = []
        for r in rstd["rows"]:
            p3 = r.get("p3") or {}
            p2 = r.get("p2") or {}
            p1 = r.get("p1") or {}
            rrows.append([
                r.get("dtype"), r.get("scale"), r.get("error"),
                (p3.get("liger_vs_dtype") or {}).get("rel"),
                (p3.get("liger_vs_fp32") or {}).get("rel"),
                p3.get("dtype_finite"), p3.get("liger_finite"),
                (p2.get("liger_vs_fp32") or {}).get("rel"),
                (p1.get("liger_vs_fp32") or {}).get("rel"),
            ])
        add("3. Cached rstd (p=3 / p=2 / p=1)", table(
            ["dtype", "scale", "err", "p3_vs_dt", "p3_vs_fp32", "p3_dt_fin", "p3_lig_fin", "p2_vs_fp32", "p1_vs_fp32"],
            rrows,
        ))

    sc = data.get("scale") or {}
    if "rows" in sc:
        add("4. Scale sweep", table(
            ["dtype", "scale", "x_max", "xfin", "lig_yfin", "eag_yfin", "up_yfin",
             "lig_y", "up_y", "lig_dx", "up_dx", "terms"],
            [[
                r.get("dtype"), r.get("scale"), r.get("x_max"), r.get("x_finite"),
                finite_of(r, "liger", "y", "a_finite"),
                finite_of(r, "eager", "y", "a_finite"),
                finite_of(r, "upcast", "y", "a_finite"),
                rel_of(r, "liger", "y"), rel_of(r, "upcast", "y"),
                rel_of(r, "liger", "dx"), rel_of(r, "upcast", "dx"),
                r.get("term_rms_fp64") if r.get("scale") != "outlier" else r.get("outlier"),
            ] for r in sc["rows"]],
        ))

    can = data.get("cancel") or {}
    if "rows" in can:
        add("5. Constant-row cancellation (fp32, dy = 1)", table(
            ["fill", "mode", "lig_dx_rel", "eag_dx_rel", "up_dx_rel",
             "lig_dx_max", "eag_dx_max", "ref_dx_max", "stable_rel", "stable_abs", "dx/first", "rstd3"],
            [[
                r.get("fill"), r.get("mode"),
                rel_of(r, "liger", "dx"), rel_of(r, "eager", "dx"), rel_of(r, "upcast", "dx"),
                finite_of(r, "liger", "dx", "a_max"),
                finite_of(r, "eager", "dx", "a_max"),
                finite_of(r, "liger", "dx", "b_max"),
                (r.get("stable_dx") or {}).get("rel") if isinstance(r.get("stable_dx"), dict) else None,
                (r.get("stable_dx") or {}).get("max_abs") if isinstance(r.get("stable_dx"), dict) else None,
                r.get("liger_dx_over_first"),
                ((r.get("assoc") or {}).get({"p1": "p1", "p2": "p2", "p3": "p3"}.get(r.get("mode"), "p3")) or {}).get("rstd3"),
            ] for r in can["rows"]],
        ))

    inp = data.get("inplace") or {}
    if inp and "error" not in inp:
        add("6. in_place / defaults", "\n".join([
            f"- module signature default: `{inp.get('module_signature_default')}`",
            f"- function signature default: `{inp.get('function_signature_default')}`",
            f"- functional signature default: `{inp.get('functional_signature_default')}`",
            f"- module doc says default False: {inp.get('module_doc_says_default_false')}",
            f"- module attribute after default ctor: {inp.get('module_in_place_attr')}",
            f"- module dy mutated: {inp.get('module_dy_mutated')}",
            f"- rows: `{inp.get('rows')}`",
            f"- second backward: `{inp.get('second_bwd')}`",
            f"- shared dy: `{inp.get('shared_dy')}`",
            f"- strided dy: `{inp.get('strided_dy')}`",
        ]))
    elif inp.get("error"):
        add("6. in_place / defaults", fmt(inp.get("error")))

    lay = data.get("layouts") or {}
    if lay and "rows" in lay:
        add("7. Layouts", table(
            ["case", "y_rel", "dx_rel", "err", "canary"],
            [[r.get("case"), (r.get("y") or {}).get("rel") if isinstance(r.get("y"), dict) else None,
              (r.get("dx") or {}).get("rel") if isinstance(r.get("dx"), dict) else None,
              r.get("error"), r.get("input_canary_ok")] for r in lay["rows"]],
        ))
        lines.append("Raw forward / module / double backward:")
        lines.append("")
        lines.append(f"- raw: `{scrub(lay.get('raw_forward'))}`")
        lines.append(f"- module vs function: `{scrub(lay.get('module_vs_function'))}`")
        lines.append(f"- double backward: `{lay.get('double_backward')}`")
        lines.append("")

    db = data.get("db") or {}
    if "rows" in db:
        add("8. dB reduction (dy = 1)", table(
            ["dtype", "T", "H", "exact", "rounded", "liger_db", "liger_err", "eager_db", "eager_err"],
            [[
                r.get("dtype"), r.get("T"), r.get("H"), r.get("exact_sum"), r.get("dtype_round"),
                (r.get("liger") or {}).get("db"), (r.get("liger") or {}).get("abs_err_vs_exact"),
                (r.get("eager") or {}).get("db"), (r.get("eager") or {}).get("abs_err_vs_exact"),
            ] for r in db["rows"]],
        ))

    det = data.get("determinism") or {}
    if "rows" in det:
        add("9. Determinism", table(
            ["dtype", "y", "dx", "dw", "db", "err"],
            [[r.get("dtype"), r.get("y_equal"), r.get("dx_equal"), r.get("dw_equal"),
              r.get("db_equal"), r.get("error")] for r in det["rows"]],
        ))

    lim = data.get("limits") or {}
    if "rows" in lim:
        add("10. Column limit", table(
            ["H", "BLOCK", "warps", "y_rel", "dx_rel", "err"],
            [[
                r.get("H"), r.get("BLOCK"), r.get("warps"),
                (r.get("y") or {}).get("rel") if isinstance(r.get("y"), dict) else None,
                (r.get("dx") or {}).get("rel") if isinstance(r.get("dx"), dict) else None,
                r.get("error") or r.get("settings_error"),
            ] for r in lim["rows"]],
        ))

    mem = data.get("memory") or {}
    if "rows" in mem:
        mrows = []
        for r in mem["rows"]:
            if "label" not in r:
                continue
            lig = r.get("liger_inplace") or {}
            eag = r.get("eager") or {}
            comp = r.get("compile") or {}
            oop = r.get("liger_oop") or {}
            mrows.append([
                r.get("label"), r.get("T"), r.get("H"),
                lig.get("bench_fwd_ms"), eag.get("bench_fwd_ms"), comp.get("bench_fwd_ms"),
                lig.get("bench_fwd_bwd_ms"), eag.get("bench_fwd_bwd_ms"),
                lig.get("extra_held_mib"), oop.get("extra_peak_mib"), lig.get("extra_peak_mib"),
                eag.get("extra_peak_mib"),
            ])
        add("11. Memory / latency", table(
            ["label", "T", "H", "lig_fwd", "eag_fwd", "cmp_fwd", "lig_fb", "eag_fb",
             "held", "oop_peak", "ip_peak", "eag_peak"],
            mrows,
        ))
        extra = [r for r in mem["rows"] if "compile_vs_eager" in r]
        if extra:
            lines.append(f"Compile vs eager: `{scrub(extra[-1])}`")
            lines.append("")

    bw = data.get("bandwidth") or {}
    if "rows" in bw:
        brows = []
        for r in bw["rows"]:
            def pull(name, key):
                block = r.get(name) or {}
                return block.get(key) if isinstance(block, dict) else None
            brows.append([
                r.get("H"),
                pull("liger_inplace", "fwd_gbs"), pull("eager", "fwd_gbs"),
                pull("compile", "fwd_gbs"), pull("liger_oop", "fwd_gbs"),
                pull("liger_inplace", "fwd_ms"), pull("eager", "fwd_ms"),
                pull("liger_inplace", "fwd_bwd_ms"), pull("eager", "fwd_bwd_ms"),
                pull("compile", "fwd_bwd_ms"),
            ])
        add("12. Bandwidth (bf16, T=4096, useful bytes)", table(
            ["H", "lig_GB/s", "eag_GB/s", "cmp_GB/s", "oop_GB/s",
             "lig_ms", "eag_ms", "lig_fb", "eag_fb", "cmp_fb"],
            brows,
        ))
        lines.append(f"Copy ceiling: `{scrub(bw.get('copy'))}`")
        lines.append("")

    results_md.write_text("\n".join(lines), encoding="utf-8")


def main():
    global _PEAK_MIB
    t0 = time.perf_counter()
    print("GPU", GPU, flush=True)
    data = {"gpu": GPU, "seed": SEED, "eps": EPS}
    sections = [
        ("compile_cold", sec_compile_cold),
        ("numerics", sec_numerics),
        ("rstd", sec_rstd),
        ("scale", sec_scale),
        ("cancel", sec_cancel),
        ("inplace", sec_inplace),
        ("layouts", sec_layouts),
        ("db", sec_db),
        ("determinism", sec_determinism),
        ("limits", sec_limits),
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
