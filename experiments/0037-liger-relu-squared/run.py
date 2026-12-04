"""Liger-Kernel ReLU² (`LigerReLUSquaredFunction`).

Elementwise `relu(x)^2` used as Nemotron's `ACT2FN["relu2"]`. One Triton
program per row, `BLOCK_SIZE = next_power_of_2(H)` via `calculate_settings`
(raises above 65536). Forward computes `max(x,0)*max(x,0)` in the input
dtype; backward is `dy * 2 * relu(x)` into a fresh buffer (out-of-place,
unlike SwiGLU/GeGLU). Distinct from 0021 / 0029 (gated mul activations).

1. Numerics vs fp64 / dtype-native eager / fp32-upcast / torch.compile for
   fp32 / fp16 / bf16 across scales.
2. Edges: x = 0 subgradient, all-negative, NaN / ±Inf, fp16 overflow when
   `x^2` exceeds the dtype max, large bf16.
3. Limits: H = 65536 / 65537; non-last-dim application via view.
4. Layouts: `@ensure_contiguous` vs raw `relu_squared_forward` on a strided
   row; Module / functional wrappers.
5. Held / peak memory and elementwise bandwidth vs H at Nemotron-ish MLP
   intermediate widths against eager / torch.compile / a plain copy.

Liger-Kernel is imported unmodified from the submodule.
"""
import gc
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LIGER_SRC = ROOT / "upstream" / "Liger-Kernel" / "src"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIGER_SRC))

from lab import gpu_guard  # noqa: E402

GPU = gpu_guard.acquire()

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from triton.testing import do_bench  # noqa: E402
from liger_kernel.ops.relu_squared import (  # noqa: E402
    LigerReLUSquaredFunction,
    relu_squared_backward,
    relu_squared_forward,
)
from liger_kernel.ops.utils import calculate_settings  # noqa: E402
from liger_kernel.transformers.functional import liger_relu_squared  # noqa: E402
from liger_kernel.transformers.relu_squared import LigerReLUSquared  # noqa: E402

SEED = 0
DEV = "cuda"
DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
NUM_T, NUM_H = 2048, 4096
SCALES = (0.5, 1.0, 4.0, 16.0)
BW_T = 4096
BW_HS = [1024, 2048, 3072, 4096, 4097, 8192, 11008, 16384, 32768, 65536]
MEM_SHAPES = [
    ("Nemotron-ish 4k", 2048, 4096),
    ("Nemotron-ish 11k", 1024, 11008),
    ("Wide 16k", 512, 16384),
]
BW_ROUNDS = 3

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


def make_inputs(T, H, dtype, seed=SEED, scale=1.0, bias=0.0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = scale * torch.randn(T, H, device=DEV, dtype=dtype, generator=g) + bias
    dy = 0.1 * torch.randn(T, H, device=DEV, dtype=dtype, generator=g)
    return x, dy


def eager_relu2(x):
    return F.relu(x).square()


def eager_mul(x):
    r = F.relu(x)
    return r * r


def eager_upcast(x):
    return F.relu(x.float()).square().to(x.dtype)


def fp64_relu2(x):
    return F.relu(x.double()).square()


def liger(x):
    return LigerReLUSquaredFunction.apply(x)


def run_variant(fn, x, dy):
    xx = x.detach().clone().requires_grad_(True)
    y = fn(xx)
    torch.autograd.backward(y, dy)
    return y.detach(), xx.grad.detach()


def pack(y, dx, y_ref, dx_ref, dtype):
    floor_y = y_ref.to(dtype)
    floor_dx = dx_ref.to(dtype)
    return {
        "y_rel": rel(y, y_ref),
        "dx_rel": rel(dx, dx_ref),
        "y_vs_floor": rel(y, floor_y),
        "dx_vs_floor": rel(dx, floor_dx),
        "y_max": max_abs(y, y_ref),
        "dx_max": max_abs(dx, dx_ref),
        "y_finite": finite_frac(y),
        "dx_finite": finite_frac(dx),
    }


# ---------------------------------------------------------------- 1. numerics
def sec_numerics():
    rows = []
    results = {}
    for dname, dt in DTYPES.items():
        for scale in SCALES:
            x, dy = make_inputs(NUM_T, NUM_H, dt, scale=scale)
            y_ref = fp64_relu2(x)
            xd = x.double().requires_grad_(True)
            yd = fp64_relu2(xd)
            torch.autograd.backward(yd, dy.double())
            dx_ref = xd.grad
            floor = {
                "y_floor": rel(y_ref.to(dt), y_ref),
                "dx_floor": rel(dx_ref.to(dt), dx_ref),
            }

            variants = {}
            for name, fn in (
                ("liger", liger),
                ("eager_square", eager_relu2),
                ("eager_mul", eager_mul),
                ("eager_upcast", eager_upcast),
            ):
                y, dx = run_variant(fn, x, dy)
                variants[name] = pack(y, dx, y_ref, dx_ref, dt)
                cleanup()

            try:
                compiled = torch.compile(eager_relu2, fullgraph=True)
                # warm
                run_variant(compiled, x[:8], dy[:8])
                y, dx = run_variant(compiled, x, dy)
                variants["torch_compile"] = pack(y, dx, y_ref, dx_ref, dt)
            except Exception as exc:
                variants["torch_compile"] = {"error": err_text(exc)}
            cleanup()

            key = f"{dname}_scale{scale}"
            results[key] = {"floor": floor, "variants": variants}
            for vname, v in variants.items():
                if "error" in v:
                    rows.append((dname, scale, vname, "ERR", v["error"], "-", "-", "-"))
                else:
                    rows.append(
                        (
                            dname,
                            scale,
                            vname,
                            v["y_rel"],
                            v["dx_rel"],
                            v["y_vs_floor"],
                            v["dx_vs_floor"],
                            floor["y_floor"],
                        )
                    )
    return {
        "table": table(
            ["dtype", "scale", "variant", "y_rel", "dx_rel", "y_vs_floor", "dx_vs_floor", "cast_floor_y"],
            rows,
        ),
        "data": results,
    }


# ---------------------------------------------------------------- 2. edges
def sec_edges():
    rows = []
    data = {}

    # Exact zero: subgradient of relu(x)^2 at 0 is conventionally 0.
    x0 = torch.zeros(64, 128, device=DEV, dtype=torch.float32)
    dy0 = torch.ones_like(x0)
    y, dx = run_variant(liger, x0, dy0)
    ye, dxe = run_variant(eager_relu2, x0, dy0)
    data["zero"] = {
        "liger_y_max": max_abs(y),
        "liger_dx_max": max_abs(dx),
        "eager_dx_max": max_abs(dxe),
        "dx_match": bool(torch.equal(dx, dxe)),
    }
    rows.append(("zero", "dx==eager", data["zero"]["dx_match"], data["zero"]["liger_dx_max"], "-"))
    cleanup()

    # All negative → y = 0, dx = 0.
    x_neg, dy = make_inputs(256, 512, torch.float32, scale=1.0, bias=-5.0)
    x_neg = x_neg.clamp(max=-1e-3)
    y, dx = run_variant(liger, x_neg, dy)
    data["all_neg"] = {
        "y_max": max_abs(y),
        "dx_max": max_abs(dx),
        "y_zero": bool((y == 0).all().item()),
        "dx_zero": bool((dx == 0).all().item()),
    }
    rows.append(("all_neg", "y/dx zero", data["all_neg"]["y_zero"] and data["all_neg"]["dx_zero"],
                 data["all_neg"]["y_max"], data["all_neg"]["dx_max"]))
    cleanup()

    # Mixed signs: negatives must stay zero on the output.
    x, dy = make_inputs(512, 1024, torch.bfloat16, scale=2.0)
    y, dx = run_variant(liger, x, dy)
    neg = x < 0
    data["mixed_sign"] = {
        "neg_y_max": float(y[neg].double().abs().max()) if neg.any() else 0.0,
        "neg_dx_max": float(dx[neg].double().abs().max()) if neg.any() else 0.0,
        "pos_frac": float((x > 0).float().mean()),
    }
    rows.append(("mixed_bf16", "neg y/dx", data["mixed_sign"]["neg_y_max"],
                 data["mixed_sign"]["neg_dx_max"], data["mixed_sign"]["pos_frac"]))
    cleanup()

    # NaN / Inf propagation.
    for label, poison in (("nan", float("nan")), ("+inf", float("inf")), ("-inf", float("-inf"))):
        x, dy = make_inputs(32, 64, torch.float32)
        x = x.clone()
        x[0, 0] = poison
        y, dx = run_variant(liger, x, dy)
        ye, dxe = run_variant(eager_relu2, x, dy)
        entry = {
            "y_finite": finite_frac(y),
            "dx_finite": finite_frac(dx),
            "eager_y_finite": finite_frac(ye),
            "eager_dx_finite": finite_frac(dxe),
            "y_vs_eager": rel(y, ye) if torch.isfinite(ye).all() and torch.isfinite(y).all() else None,
            "poison_y": float(y[0, 0].detach().cpu()),
            "poison_dx": float(dx[0, 0].detach().cpu()),
        }
        data[label] = entry
        rows.append((label, "y_finite", entry["y_finite"], entry["eager_y_finite"], entry["poison_y"]))
        cleanup()

    # fp16 overflow of x^2 once |x| > ~256.
    overflow_rows = []
    for max_x in (100.0, 200.0, 256.0, 300.0, 400.0):
        g = torch.Generator(device=DEV).manual_seed(1)
        x = (torch.rand(128, 256, device=DEV, dtype=torch.float16, generator=g) * max_x)
        dy = torch.ones_like(x) * 0.01
        y_l, dx_l = run_variant(liger, x, dy)
        y_e, dx_e = run_variant(eager_relu2, x, dy)
        y_u, dx_u = run_variant(eager_upcast, x, dy)
        y_ref = fp64_relu2(x)
        xd = x.double().requires_grad_(True)
        yd = fp64_relu2(xd)
        torch.autograd.backward(yd, dy.double())
        overflow_rows.append(
            {
                "max_x": max_x,
                "liger_y_rel": rel(y_l, y_ref),
                "eager_y_rel": rel(y_e, y_ref),
                "upcast_y_rel": rel(y_u, y_ref),
                "liger_inf_frac": float(torch.isinf(y_l).float().mean()),
                "eager_inf_frac": float(torch.isinf(y_e).float().mean()),
                "upcast_inf_frac": float(torch.isinf(y_u).float().mean()),
                "liger_dx_rel": rel(dx_l, xd.grad),
                "eager_dx_rel": rel(dx_e, xd.grad),
                "upcast_dx_rel": rel(dx_u, xd.grad),
            }
        )
        cleanup()
    data["fp16_overflow"] = overflow_rows
    for r in overflow_rows:
        rows.append(
            (
                f"fp16_max{r['max_x']}",
                "y_rel L/E/U",
                r["liger_y_rel"],
                r["eager_y_rel"],
                r["upcast_y_rel"],
            )
        )

    return {
        "table": table(["case", "metric", "a", "b", "c"], rows),
        "data": data,
    }


# ---------------------------------------------------------------- 3. limits / layouts
def sec_limits_layouts():
    rows = []
    data = {}

    # Column limit from calculate_settings.
    for H in (65536, 65537):
        try:
            x, dy = make_inputs(4, H, torch.bfloat16, scale=0.5)
            y, dx = run_variant(liger, x, dy)
            y_ref = fp64_relu2(x)
            data[f"H{H}"] = {
                "ok": True,
                "y_rel": rel(y, y_ref),
                "block": calculate_settings(H)[0] if H <= 65536 else None,
            }
            rows.append((f"H={H}", "ok", data[f"H{H}"]["y_rel"], "-", "-"))
        except Exception as exc:
            data[f"H{H}"] = {"ok": False, "error": err_text(exc)}
            rows.append((f"H={H}", "ERR", data[f"H{H}"]["error"], "-", "-"))
        cleanup()

    # ensure_contiguous: stride-2 last dim through the Function.
    x_base, dy_base = make_inputs(64, 256, torch.bfloat16)
    x_wide = torch.empty(64, 512, device=DEV, dtype=torch.bfloat16)
    x_wide[:, 0::2] = x_base
    x_wide[:, 1::2] = 0.3
    x_strided = x_wide[:, 0::2]
    assert x_strided.shape == x_base.shape and x_strided.stride(-1) == 2
    dy = dy_base.contiguous()
    y_c, dx_c = run_variant(liger, x_base.contiguous(), dy)
    y_s, dx_s = run_variant(liger, x_strided, dy)
    data["strided_function"] = {
        "x_stride": list(x_strided.stride()),
        "y_rel": rel(y_s, y_c),
        "dx_rel": rel(dx_s, dx_c),
        "y_contig": y_s.is_contiguous(),
    }
    rows.append(("strided_fn", "y/dx vs contig", data["strided_function"]["y_rel"],
                 data["strided_function"]["dx_rel"], data["strided_function"]["y_contig"]))
    cleanup()

    # Raw forward ignores column stride → silent wrong answer.
    try:
        y_raw = relu_squared_forward(x_strided)
        y_ok = relu_squared_forward(x_base.contiguous())
        data["raw_strided_fwd"] = {
            "y_rel": rel(y_raw, y_ok),
            "y_max": max_abs(y_raw, y_ok),
            "raised": False,
        }
        rows.append(("raw_strided_fwd", "y_rel", data["raw_strided_fwd"]["y_rel"],
                     data["raw_strided_fwd"]["y_max"], "no raise"))
    except Exception as exc:
        data["raw_strided_fwd"] = {"raised": True, "error": err_text(exc)}
        rows.append(("raw_strided_fwd", "ERR", data["raw_strided_fwd"]["error"], "-", "-"))
    cleanup()

    # Raw backward on matching contiguous tensors.
    x, dy = make_inputs(32, 128, torch.float32)
    d_raw = relu_squared_backward(x, dy)
    _, d_fn = run_variant(liger, x, dy)
    data["raw_bwd"] = {"dx_rel": rel(d_raw, d_fn), "same_storage_as_dy": d_raw.data_ptr() == dy.data_ptr()}
    rows.append(("raw_bwd", "vs Function", data["raw_bwd"]["dx_rel"],
                 data["raw_bwd"]["same_storage_as_dy"], "-"))
    cleanup()

    # Module + functional wrappers.
    mod = LigerReLUSquared().to(DEV)
    x, dy = make_inputs(32, 256, torch.bfloat16)
    y_fn, dx_fn = run_variant(liger, x, dy)
    y_m, dx_m = run_variant(mod, x, dy)
    y_f, dx_f = run_variant(liger_relu_squared, x, dy)
    data["wrappers"] = {
        "module_y_rel": rel(y_m, y_fn),
        "module_dx_rel": rel(dx_m, dx_fn),
        "functional_y_rel": rel(y_f, y_fn),
        "functional_dx_rel": rel(dx_f, dx_fn),
    }
    rows.append(("wrappers", "mod/func y", data["wrappers"]["module_y_rel"],
                 data["wrappers"]["functional_y_rel"], "-"))
    cleanup()

    # 3D / 4D last-dim application.
    g = torch.Generator(device=DEV).manual_seed(2)
    x3 = torch.randn(2, 16, 128, device=DEV, dtype=torch.bfloat16, generator=g)
    dy3 = 0.1 * torch.randn_like(x3)
    y3, dx3 = run_variant(liger, x3, dy3)
    y3e, dx3e = run_variant(eager_relu2, x3, dy3)
    data["shape_3d"] = {"y_rel": rel(y3, y3e), "dx_rel": rel(dx3, dx3e), "shape": list(y3.shape)}
    rows.append(("shape_3d", "vs eager", data["shape_3d"]["y_rel"], data["shape_3d"]["dx_rel"],
                 str(data["shape_3d"]["shape"])))
    cleanup()

    # Non-contiguous after transpose of non-last dim is fine once ensure_contiguous copies.
    x4 = torch.randn(2, 8, 4, 64, device=DEV, dtype=torch.float32)
    x4t = x4.transpose(1, 2)  # (2,4,8,64) still contiguous in last dim after transpose? 
    # transpose(1,2) makes last dim stride still 1 if original was contiguous
    assert x4t.stride(-1) == 1
    y4, dx4 = run_variant(liger, x4t, torch.randn_like(x4t))
    data["transpose_inner"] = {"y_finite": finite_frac(y4), "dx_finite": finite_frac(dx4),
                               "stride": list(x4t.stride())}
    rows.append(("transpose_inner", "finite", data["transpose_inner"]["y_finite"],
                 data["transpose_inner"]["dx_finite"], str(data["transpose_inner"]["stride"])))
    cleanup()

    return {"table": table(["case", "metric", "a", "b", "c"], rows), "data": data}


# ---------------------------------------------------------------- 4. memory
def measure_mem(fn, x, dy):
    cleanup()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    xx = x.detach().clone().requires_grad_(True)
    after_x = torch.cuda.memory_allocated()
    y = fn(xx)
    torch.cuda.synchronize()
    after_fwd = torch.cuda.memory_allocated()
    torch.autograd.backward(y, dy)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    held_fwd = (after_fwd - after_x) / 2**20
    peak_mib = (peak - base) / 2**20
    out = {
        "held_fwd_mib": round(held_fwd, 2),
        "peak_mib": round(peak_mib, 2),
        "y_numel_mib": round(y.numel() * y.element_size() / 2**20, 2),
    }
    del xx, y
    cleanup()
    return out


def sec_memory():
    rows = []
    data = {}
    compiled = torch.compile(eager_relu2, fullgraph=True)
    for name, T, H in MEM_SHAPES:
        x, dy = make_inputs(T, H, torch.bfloat16, scale=1.0)
        # warm compile on tiny
        try:
            run_variant(compiled, x[:2, :16], dy[:2, :16])
        except Exception:
            pass
        cleanup()
        entry = {}
        for vname, fn in (
            ("liger", liger),
            ("eager", eager_relu2),
            ("torch_compile", compiled),
        ):
            try:
                entry[vname] = measure_mem(fn, x, dy)
            except Exception as exc:
                entry[vname] = {"error": err_text(exc)}
            rows.append(
                (
                    name,
                    T,
                    H,
                    vname,
                    entry[vname].get("held_fwd_mib", "-"),
                    entry[vname].get("peak_mib", "-"),
                    entry[vname].get("y_numel_mib", entry[vname].get("error", "-")),
                )
            )
        data[name] = entry
    return {
        "table": table(
            ["shape", "T", "H", "variant", "held_fwd_MiB", "peak_MiB", "y_or_err"],
            rows,
        ),
        "data": data,
    }


# ---------------------------------------------------------------- 5. bandwidth
def sec_bandwidth():
    rows = []
    data = {}
    # copy ceiling
    nbytes = 128 * 1024 * 1024
    n = nbytes // 2
    a = torch.empty(n, device=DEV, dtype=torch.bfloat16)
    b = torch.empty_like(a)
    copy_ms = do_bench(lambda: b.copy_(a), warmup=25, rep=100)
    copy_gbs = (nbytes / 1e9) / (copy_ms / 1e3)
    data["copy"] = {"mib": nbytes / 2**20, "ms": copy_ms, "gbs": copy_gbs}
    rows.append(("copy_128MiB", "-", copy_ms, copy_gbs, "-", "-"))
    cleanup()

    compiled = torch.compile(eager_relu2, fullgraph=True)
    for H in BW_HS:
        T = BW_T if H <= 16384 else max(64, (64 * 1024 * 1024) // (H * 2))
        x, dy = make_inputs(T, H, torch.bfloat16, scale=1.0)
        bytes_rw = x.numel() * x.element_size() * 2  # read x, write y (fwd only)
        entry = {"T": T, "H": H, "bytes_fwd": bytes_rw}
        # warm
        for fn in (liger, eager_relu2):
            try:
                _ = fn(x)
            except Exception as exc:
                entry["error"] = err_text(exc)
                break
        if "error" in entry:
            data[f"H{H}"] = entry
            rows.append((f"H={H}", T, "ERR", entry["error"], "-", "-"))
            cleanup()
            continue
        try:
            _ = compiled(x)
        except Exception:
            pass
        torch.cuda.synchronize()

        def bench_fwd(fn):
            ms = do_bench(lambda: fn(x), warmup=20, rep=80)
            gbs = (bytes_rw / 1e9) / (ms / 1e3)
            return ms, gbs

        def bench_fwd_bwd(fn):
            def run():
                xx = x.detach().requires_grad_(True)
                y = fn(xx)
                torch.autograd.backward(y, dy)

            ms = do_bench(run, warmup=15, rep=50)
            # approx: read x+dy, write y+dx ≈ 4 tensors
            gbs = (x.numel() * x.element_size() * 4 / 1e9) / (ms / 1e3)
            return ms, gbs

        for vname, fn in (("liger", liger), ("eager", eager_relu2), ("compile", compiled)):
            try:
                fms, fg = bench_fwd(fn)
                bms, bg = bench_fwd_bwd(fn)
                entry[vname] = {
                    "fwd_ms": fms,
                    "fwd_gbs": fg,
                    "fb_ms": bms,
                    "fb_gbs": bg,
                }
                rows.append((f"H={H}/{vname}", T, fms, fg, bms, bg))
            except Exception as exc:
                entry[vname] = {"error": err_text(exc)}
                rows.append((f"H={H}/{vname}", T, "ERR", err_text(exc), "-", "-"))
        # correctness spot-check at this H
        try:
            y, dx = run_variant(liger, x, dy)
            entry["y_vs_eager"] = rel(y, eager_relu2(x))
            entry["block_warps"] = list(calculate_settings(H))
        except Exception as exc:
            entry["spot_error"] = err_text(exc)
        data[f"H{H}"] = entry
        cleanup()

    return {
        "table": table(["label", "T", "fwd_ms", "fwd_GB/s", "fb_ms", "fb_GB/s"], rows),
        "data": data,
    }


# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    sections = {}
    md = [
        f"# 0037 Liger ReLU² results",
        "",
        f"- GPU: {GPU.get('name')} (torch {GPU.get('torch')}, cuda {GPU.get('cuda')})",
        f"- Seed: {SEED}",
        "",
    ]

    print("== numerics ==")
    sections["numerics"] = sec_numerics()
    md += ["## Numerics", "", sections["numerics"]["table"], ""]

    print("== edges ==")
    sections["edges"] = sec_edges()
    md += ["## Edges", "", sections["edges"]["table"], ""]

    print("== limits / layouts ==")
    sections["limits_layouts"] = sec_limits_layouts()
    md += ["## Limits / layouts", "", sections["limits_layouts"]["table"], ""]

    print("== memory ==")
    sections["memory"] = sec_memory()
    md += ["## Memory", "", sections["memory"]["table"], ""]

    print("== bandwidth ==")
    sections["bandwidth"] = sec_bandwidth()
    md += ["## Bandwidth", "", sections["bandwidth"]["table"], ""]

    elapsed = time.time() - t0
    cleanup()
    payload = {
        "id": "0037",
        "slug": "liger-relu-squared",
        "gpu": scrub(GPU),
        "seed": SEED,
        "elapsed_s": round(elapsed, 1),
        "peak_mib": _PEAK_MIB,
        "sections": scrub({k: v.get("data", v) for k, v in sections.items()}),
    }
    (HERE / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md += [
        "",
        f"Elapsed: {elapsed:.1f}s. Peak allocated observed: {_PEAK_MIB:.1f} MiB.",
    ]
    (HERE / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"done in {elapsed:.1f}s, peak {_PEAK_MIB:.1f} MiB")


if __name__ == "__main__":
    main()
