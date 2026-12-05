"""Liger-Kernel Attention Residuals (`LigerAttnResFunction`).

Kimi/Moonshot AttnRes replaces PreNorm residuals with softmax attention
over depth: stack N block outputs V, key = RMSNorm(V)*w_norm, scores =
dot(w_query, K), alpha = softmax over N, h = sum(alpha * V). One Triton
program per token fuses RMSNorm + softmax + weighted sum; backward uses
fp32 atomic_add into dW_query / dW_norm. Distinct from 0022/0023
(per-token RMSNorm) and 0032 (vocab Softmax).

1. Numerics vs fp64 / fp32-eager for fp32/fp16/bf16 across N and D.
2. Edges: N=1, uniform blocks, one-hot dominance, NaN / ±Inf in a block,
   atomic_add dW determinism, MAX_BLOCKS power-of-two padding (N=3/5/9/17/33).
3. Limits / layouts: non-power-of-two D, ensure_contiguous vs raw forward
   on strided V, [N,B*T,D] flatten, functional wrapper.
4. Held / peak memory and bandwidth vs eager reference at DiT / LLM-ish
   (N, B, T, D) shapes.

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
from triton.testing import do_bench  # noqa: E402
from liger_kernel.ops.attn_res import (  # noqa: E402
    LigerAttnResFunction,
    _get_max_blocks,
    attn_res_backward,
    attn_res_forward,
)
from liger_kernel.transformers.functional import liger_attn_res  # noqa: E402

SEED = 0
DEV = "cuda"
EPS = 1e-6
DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
# (N, B, T, D) for numerics
NUM_SHAPES = [
    (4, 2, 64, 512),
    (8, 1, 128, 1024),
    (3, 2, 37, 123),
    (16, 1, 32, 2048),
]
BW_SHAPES = [
    ("N4_D512", 4, 2, 256, 512),
    ("N8_D1024", 8, 2, 128, 1024),
    ("N4_D4096", 4, 1, 64, 4096),
    ("N8_D4096", 8, 1, 64, 4096),
    ("N16_D2048", 16, 1, 64, 2048),
    ("N4_D8192", 4, 1, 32, 8192),
]
MEM_SHAPES = [
    ("N4×64×4096", 4, 1, 64, 4096),
    ("N8×64×4096", 8, 1, 64, 4096),
    ("N16×32×2048", 16, 1, 32, 2048),
]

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


def make_inputs(N, B, T, D, dtype, seed=SEED, wq_scale=0.02):
    g = torch.Generator(device=DEV).manual_seed(seed)
    V = torch.randn(N, B, T, D, device=DEV, dtype=dtype, generator=g)
    w_query = wq_scale * torch.randn(D, device=DEV, dtype=dtype, generator=g)
    w_norm = torch.ones(D, device=DEV, dtype=dtype)
    dh = 0.1 * torch.randn(B, T, D, device=DEV, dtype=dtype, generator=g)
    return V, w_query, w_norm, dh


def eager_attn_res(V, w_query, w_norm, eps=EPS):
    """Upstream test reference: fp32 RMSNorm scores, softmax over N, weighted sum."""
    V_f32 = V.float()
    rms = torch.sqrt(V_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    K = (V_f32 / rms).to(V.dtype) * w_norm
    scores = torch.einsum("d, n b t d -> n b t", w_query.float(), K.float())
    alpha = scores.softmax(dim=0)
    h = torch.einsum("n b t, n b t d -> b t d", alpha, V.float()).to(V.dtype)
    return h


def fp64_attn_res(V, w_query, w_norm, eps=EPS):
    V64 = V.double()
    wq = w_query.double()
    wn = w_norm.double()
    rms = torch.sqrt(V64.pow(2).mean(dim=-1, keepdim=True) + eps)
    K = (V64 / rms) * wn
    scores = torch.einsum("d, n b t d -> n b t", wq, K)
    alpha = scores.softmax(dim=0)
    return torch.einsum("n b t, n b t d -> b t d", alpha, V64)


def liger(V, w_query, w_norm, eps=EPS):
    return LigerAttnResFunction.apply(V, w_query, w_norm, eps)


def run_variant(fn, V, w_query, w_norm, dh):
    VV = V.detach().clone().requires_grad_(True)
    wq = w_query.detach().clone().requires_grad_(True)
    wn = w_norm.detach().clone().requires_grad_(True)
    h = fn(VV, wq, wn)
    torch.autograd.backward(h, dh)
    return h.detach(), VV.grad.detach(), wq.grad.detach(), wn.grad.detach()


def pack(h, dV, dWq, dWn, h_ref, dV_ref, dWq_ref, dWn_ref, dtype):
    return {
        "h_rel": rel(h, h_ref),
        "dV_rel": rel(dV, dV_ref),
        "dWq_rel": rel(dWq, dWq_ref),
        "dWn_rel": rel(dWn, dWn_ref),
        "h_vs_floor": rel(h, h_ref.to(dtype)),
        "dV_vs_floor": rel(dV, dV_ref.to(dtype)),
        "h_max": max_abs(h, h_ref),
        "dV_max": max_abs(dV, dV_ref),
        "h_finite": finite_frac(h),
        "dV_finite": finite_frac(dV),
    }


# ---------------------------------------------------------------- 1. numerics
def sec_numerics():
    rows = []
    results = {}
    for dname, dt in DTYPES.items():
        for N, B, T, D in NUM_SHAPES:
            V, wq, wn, dh = make_inputs(N, B, T, D, dt)
            h_ref = fp64_attn_res(V, wq, wn)
            Vd = V.double().requires_grad_(True)
            wqd = wq.double().requires_grad_(True)
            wnd = wn.double().requires_grad_(True)
            hd = fp64_attn_res(Vd, wqd, wnd)
            torch.autograd.backward(hd, dh.double())
            dV_ref, dWq_ref, dWn_ref = Vd.grad, wqd.grad, wnd.grad
            floor = {
                "h_floor": rel(h_ref.to(dt), h_ref),
                "dV_floor": rel(dV_ref.to(dt), dV_ref),
            }

            variants = {}
            for name, fn in (("liger", liger), ("eager", eager_attn_res)):
                h, dV, dWq, dWn = run_variant(fn, V, wq, wn, dh)
                variants[name] = pack(h, dV, dWq, dWn, h_ref, dV_ref, dWq_ref, dWn_ref, dt)
                cleanup()

            try:
                compiled = torch.compile(eager_attn_res, fullgraph=True)
                h, dV, dWq, dWn = run_variant(compiled, V, wq, wn, dh)
                variants["torch_compile"] = pack(h, dV, dWq, dWn, h_ref, dV_ref, dWq_ref, dWn_ref, dt)
            except Exception as exc:
                variants["torch_compile"] = {"error": err_text(exc)}
            cleanup()

            key = f"{dname}_N{N}_B{B}_T{T}_D{D}"
            results[key] = {"floor": floor, "variants": variants, "max_blocks": _get_max_blocks(N)}
            for vname, v in variants.items():
                if "error" in v:
                    rows.append((dname, N, D, vname, "ERR", v["error"], "-", "-"))
                else:
                    rows.append(
                        (
                            dname,
                            N,
                            D,
                            vname,
                            v["h_rel"],
                            v["dV_rel"],
                            v["dWq_rel"],
                            floor["h_floor"],
                        )
                    )
    return {
        "table": table(
            ["dtype", "N", "D", "variant", "h_rel", "dV_rel", "dWq_rel", "cast_floor_h"],
            rows,
        ),
        "data": results,
    }


# ---------------------------------------------------------------- 2. edges
def sec_edges():
    rows = []
    data = {}

    # N = 1 → alpha = 1, h = V[0]
    V, wq, wn, dh = make_inputs(1, 2, 32, 256, torch.float32)
    h, dV, dWq, dWn = run_variant(liger, V, wq, wn, dh)
    he, dVe, _, _ = run_variant(eager_attn_res, V, wq, wn, dh)
    data["N1"] = {
        "h_vs_V0": rel(h, V[0]),
        "h_vs_eager": rel(h, he),
        "dV_vs_eager": rel(dV, dVe),
        "alpha_is_one": True,  # implied by h≈V[0]
    }
    rows.append(("N1", "h vs V0/eager", data["N1"]["h_vs_V0"], data["N1"]["h_vs_eager"], data["N1"]["dV_vs_eager"]))
    cleanup()

    # Identical blocks → uniform alpha = 1/N, h = block
    N, B, T, D = 8, 2, 16, 128
    block = torch.randn(B, T, D, device=DEV, dtype=torch.float32)
    V = block.unsqueeze(0).expand(N, -1, -1, -1).contiguous()
    wq = 0.02 * torch.randn(D, device=DEV, dtype=torch.float32)
    wn = torch.ones(D, device=DEV, dtype=torch.float32)
    dh = 0.1 * torch.randn(B, T, D, device=DEV, dtype=torch.float32)
    h, dV, _, _ = run_variant(liger, V, wq, wn, dh)
    data["uniform_blocks"] = {
        "h_vs_block": rel(h, block),
        "dV_row_std": float(dV.float().std(dim=0).mean()),
        "dV_rows_close": float((dV[0] - dV[1]).float().abs().max()),
    }
    rows.append(
        (
            "uniform",
            "h≈block / dV close",
            data["uniform_blocks"]["h_vs_block"],
            data["uniform_blocks"]["dV_rows_close"],
            "-",
        )
    )
    cleanup()

    # Dominate one block with large scale → near one-hot alpha
    V, wq, wn, dh = make_inputs(6, 1, 16, 256, torch.float32, wq_scale=0.05)
    V = V.clone()
    V[2] = V[2] * 0 + 50.0  # constant large block (still finite RMS)
    # Better: boost score by aligning that block's key with w_query via large magnitude
    V[2] = 20.0 * wq.view(1, 1, -1).expand_as(V[2])
    h, _, _, _ = run_variant(liger, V, wq, wn, dh)
    # Recompute alpha via forward raw
    _, _, Alpha, _ = attn_res_forward(V, wq, wn, EPS)
    alpha_mean = Alpha.mean(dim=0)  # [N]
    data["one_hotish"] = {
        "alpha_mean": [float(x) for x in alpha_mean.cpu()],
        "argmax": int(alpha_mean.argmax()),
        "max_alpha": float(alpha_mean.max()),
        "h_vs_V2": rel(h, V[2]),
    }
    rows.append(
        (
            "one_hotish",
            "argmax/max_a/h_vs_V2",
            data["one_hotish"]["argmax"],
            data["one_hotish"]["max_alpha"],
            data["one_hotish"]["h_vs_V2"],
        )
    )
    cleanup()

    # NaN / Inf in one block
    for label, poison in (("nan", float("nan")), ("+inf", float("inf")), ("-inf", float("-inf"))):
        V, wq, wn, dh = make_inputs(4, 1, 8, 64, torch.float32)
        V = V.clone()
        V[1, 0, 0, 0] = poison
        try:
            h, dV, dWq, dWn = run_variant(liger, V, wq, wn, dh)
            he, dVe, _, _ = run_variant(eager_attn_res, V, wq, wn, dh)
            entry = {
                "h_finite": finite_frac(h),
                "dV_finite": finite_frac(dV),
                "eager_h_finite": finite_frac(he),
                "eager_dV_finite": finite_frac(dVe),
                "raised": False,
            }
        except Exception as exc:
            entry = {"raised": True, "error": err_text(exc)}
        data[label] = entry
        rows.append(
            (
                label,
                "h_finite L/E",
                entry.get("h_finite", entry.get("error")),
                entry.get("eager_h_finite", "-"),
                entry.get("raised"),
            )
        )
        cleanup()

    # atomic_add dW determinism: repeat backward, compare dW_query
    V, wq, wn, dh = make_inputs(8, 2, 64, 1024, torch.bfloat16)
    grads = []
    for _ in range(5):
        _, _, dWq, dWn = run_variant(liger, V, wq, wn, dh)
        grads.append((dWq.detach().clone(), dWn.detach().clone()))
        cleanup()
    bit_same_q = all(torch.equal(grads[0][0], g[0]) for g in grads[1:])
    bit_same_n = all(torch.equal(grads[0][1], g[1]) for g in grads[1:])
    max_spread_q = max(max_abs(g[0], grads[0][0]) for g in grads[1:]) if not bit_same_q else 0.0
    max_spread_n = max(max_abs(g[1], grads[0][1]) for g in grads[1:]) if not bit_same_n else 0.0
    data["atomic_determinism"] = {
        "bit_same_dWq": bit_same_q,
        "bit_same_dWn": bit_same_n,
        "max_spread_dWq": max_spread_q,
        "max_spread_dWn": max_spread_n,
    }
    rows.append(
        (
            "atomic_det",
            "same dWq/dWn",
            bit_same_q,
            bit_same_n,
            max_spread_q,
        )
    )

    # MAX_BLOCKS must cover N (power-of-two padding)
    mb_rows = []
    for N in (1, 3, 5, 9, 17, 33, 40):
        mb = _get_max_blocks(N)
        V, wq, wn, dh = make_inputs(N, 1, 16, 64, torch.float32)
        h, dV, _, _ = run_variant(liger, V, wq, wn, dh)
        he, dVe, _, _ = run_variant(eager_attn_res, V, wq, wn, dh)
        mb_rows.append(
            {
                "N": N,
                "MAX_BLOCKS": mb,
                "h_rel": rel(h, he),
                "dV_rel": rel(dV, dVe),
            }
        )
        rows.append((f"MAX_BLOCKS N={N}", f"mb={mb}", mb_rows[-1]["h_rel"], mb_rows[-1]["dV_rel"], mb >= N))
        cleanup()
    data["max_blocks"] = mb_rows

    return {"table": table(["case", "metric", "a", "b", "c"], rows), "data": data}


# ---------------------------------------------------------------- 3. limits / layouts
def sec_limits_layouts():
    rows = []
    data = {}

    # Non-power-of-two D (BLOCK_D pads)
    for D in (123, 768, 3072, 4097):
        V, wq, wn, dh = make_inputs(4, 1, 32, D, torch.bfloat16)
        try:
            h, dV, dWq, dWn = run_variant(liger, V, wq, wn, dh)
            he, dVe, _, _ = run_variant(eager_attn_res, V, wq, wn, dh)
            data[f"D{D}"] = {"ok": True, "h_rel": rel(h, he), "dV_rel": rel(dV, dVe), "block_d": 1 << (D - 1).bit_length()}
            rows.append((f"D={D}", "h/dV vs eager", data[f"D{D}"]["h_rel"], data[f"D{D}"]["dV_rel"], data[f"D{D}"]["block_d"]))
        except Exception as exc:
            data[f"D{D}"] = {"ok": False, "error": err_text(exc)}
            rows.append((f"D={D}", "ERR", data[f"D{D}"]["error"], "-", "-"))
        cleanup()

    # ensure_contiguous Function on strided last dim of V
    N, B, T, D = 4, 1, 16, 128
    V_base, wq, wn, dh = make_inputs(N, B, T, D, torch.bfloat16)
    V_wide = torch.empty(N, B, T, D * 2, device=DEV, dtype=torch.bfloat16)
    V_wide[..., 0::2] = V_base
    V_wide[..., 1::2] = 0.3
    V_strided = V_wide[..., 0::2]
    assert V_strided.shape == V_base.shape and V_strided.stride(-1) == 2
    h_c, dV_c, _, _ = run_variant(liger, V_base.contiguous(), wq, wn, dh)
    h_s, dV_s, _, _ = run_variant(liger, V_strided, wq, wn, dh)
    data["strided_function"] = {
        "V_stride": list(V_strided.stride()),
        "h_rel": rel(h_s, h_c),
        "dV_rel": rel(dV_s, dV_c),
    }
    rows.append(("strided_fn", "h/dV vs contig", data["strided_function"]["h_rel"],
                 data["strided_function"]["dV_rel"], str(data["strided_function"]["V_stride"])))
    cleanup()

    # Raw forward on strided V (no ensure_contiguous) — may silently misread
    try:
        h_raw, _, _, _ = attn_res_forward(V_strided, wq, wn, EPS)
        h_ok, _, _, _ = attn_res_forward(V_base.contiguous(), wq, wn, EPS)
        data["raw_strided_fwd"] = {
            "h_rel": rel(h_raw, h_ok),
            "h_max": max_abs(h_raw, h_ok),
            "raised": False,
            "V_contig_inside": V_strided.reshape(N, -1, D).contiguous().is_contiguous(),
        }
        # Note: attn_res_forward itself calls .contiguous() after reshape
        rows.append(("raw_strided_fwd", "h_rel", data["raw_strided_fwd"]["h_rel"],
                     data["raw_strided_fwd"]["h_max"], "reshape.contiguous"))
    except Exception as exc:
        data["raw_strided_fwd"] = {"raised": True, "error": err_text(exc)}
        rows.append(("raw_strided_fwd", "ERR", data["raw_strided_fwd"]["error"], "-", "-"))
    cleanup()

    # [N, B*T, D] flattened layout through Function
    V, wq, wn, dh = make_inputs(4, 2, 16, 256, torch.float32)
    V_flat = V.reshape(4, 2 * 16, 256)
    dh_flat = dh.reshape(2 * 16, 256)
    h_flat, dV_flat, _, _ = run_variant(liger, V_flat, wq, wn, dh_flat)
    h_4d, dV_4d, _, _ = run_variant(liger, V, wq, wn, dh)
    data["flat_NBT"] = {
        "h_rel": rel(h_flat, h_4d.reshape(2 * 16, 256)),
        "dV_rel": rel(dV_flat, dV_4d.reshape(4, 2 * 16, 256)),
        "h_shape": list(h_flat.shape),
    }
    rows.append(("flat_NBT", "vs 4D", data["flat_NBT"]["h_rel"], data["flat_NBT"]["dV_rel"],
                 str(data["flat_NBT"]["h_shape"])))
    cleanup()

    # Functional wrapper
    V, wq, wn, dh = make_inputs(4, 1, 32, 512, torch.bfloat16)
    h_fn, dV_fn, dWq_fn, dWn_fn = run_variant(liger, V, wq, wn, dh)
    h_f, dV_f, dWq_f, dWn_f = run_variant(liger_attn_res, V, wq, wn, dh)
    data["functional"] = {
        "h_rel": rel(h_f, h_fn),
        "dV_rel": rel(dV_f, dV_fn),
        "dWq_rel": rel(dWq_f, dWq_fn),
        "dWn_rel": rel(dWn_f, dWn_fn),
    }
    rows.append(("functional", "h/dV/dWq", data["functional"]["h_rel"],
                 data["functional"]["dV_rel"], data["functional"]["dWq_rel"]))
    cleanup()

    # retain_graph second backward
    V, wq, wn, dh = make_inputs(4, 1, 16, 256, torch.float32)
    VV = V.detach().clone().requires_grad_(True)
    wqq = wq.detach().clone().requires_grad_(True)
    wnn = wn.detach().clone().requires_grad_(True)
    h = liger(VV, wqq, wnn)
    torch.autograd.backward(h, dh, retain_graph=True)
    dV1 = VV.grad.detach().clone()
    VV.grad = None
    wqq.grad = None
    wnn.grad = None
    torch.autograd.backward(h, dh)
    data["retain_graph"] = {
        "dV_rel": rel(VV.grad, dV1),
        "bit_equal": bool(torch.equal(VV.grad, dV1)),
    }
    rows.append(("retain_graph", "2nd bwd dV", data["retain_graph"]["dV_rel"],
                 data["retain_graph"]["bit_equal"], "-"))
    cleanup()

    # Large D stress (shared-mem / warps)
    for D in (8192, 16384):
        try:
            V, wq, wn, dh = make_inputs(4, 1, 8, D, torch.bfloat16)
            h, dV, _, _ = run_variant(liger, V, wq, wn, dh)
            he, dVe, _, _ = run_variant(eager_attn_res, V, wq, wn, dh)
            data[f"wide_D{D}"] = {"ok": True, "h_rel": rel(h, he), "dV_rel": rel(dV, dVe)}
            rows.append((f"wide_D={D}", "h/dV", data[f"wide_D{D}"]["h_rel"], data[f"wide_D{D}"]["dV_rel"], "-"))
        except Exception as exc:
            data[f"wide_D{D}"] = {"ok": False, "error": err_text(exc)}
            rows.append((f"wide_D={D}", "ERR", data[f"wide_D{D}"]["error"], "-", "-"))
        cleanup()

    return {"table": table(["case", "metric", "a", "b", "c"], rows), "data": data}


# ---------------------------------------------------------------- 4. memory
def measure_mem(fn, V, wq, wn, dh):
    cleanup()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    VV = V.detach().clone().requires_grad_(True)
    wqq = wq.detach().clone().requires_grad_(True)
    wnn = wn.detach().clone().requires_grad_(True)
    after_in = torch.cuda.memory_allocated()
    h = fn(VV, wqq, wnn)
    torch.cuda.synchronize()
    after_fwd = torch.cuda.memory_allocated()
    torch.autograd.backward(h, dh)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    out = {
        "held_fwd_mib": round((after_fwd - after_in) / 2**20, 2),
        "peak_mib": round((peak - base) / 2**20, 2),
        "h_numel_mib": round(h.numel() * h.element_size() / 2**20, 2),
        "V_mib": round(V.numel() * V.element_size() / 2**20, 2),
    }
    del VV, wqq, wnn, h
    cleanup()
    return out


def sec_memory():
    rows = []
    data = {}
    compiled = None
    try:
        compiled = torch.compile(eager_attn_res, fullgraph=True)
    except Exception:
        pass
    for name, N, B, T, D in MEM_SHAPES:
        V, wq, wn, dh = make_inputs(N, B, T, D, torch.bfloat16)
        if compiled is not None:
            try:
                run_variant(compiled, V[:, :, :2, :16], wq[:16], wn[:16], dh[:, :2, :16])
            except Exception:
                pass
        cleanup()
        entry = {}
        variants = [("liger", liger), ("eager", eager_attn_res)]
        if compiled is not None:
            variants.append(("torch_compile", compiled))
        for vname, fn in variants:
            try:
                entry[vname] = measure_mem(fn, V, wq, wn, dh)
            except Exception as exc:
                entry[vname] = {"error": err_text(exc)}
            rows.append(
                (
                    name,
                    N,
                    D,
                    vname,
                    entry[vname].get("held_fwd_mib", "-"),
                    entry[vname].get("peak_mib", "-"),
                    entry[vname].get("V_mib", entry[vname].get("error", "-")),
                )
            )
        data[name] = entry
    return {
        "table": table(
            ["shape", "N", "D", "variant", "held_fwd_MiB", "peak_MiB", "V_or_err"],
            rows,
        ),
        "data": data,
    }


# ---------------------------------------------------------------- 5. bandwidth
def sec_bandwidth():
    rows = []
    data = {}
    nbytes = 128 * 1024 * 1024
    n = nbytes // 2
    a = torch.empty(n, device=DEV, dtype=torch.bfloat16)
    b = torch.empty_like(a)
    copy_ms = do_bench(lambda: b.copy_(a), warmup=25, rep=100)
    copy_gbs = (nbytes / 1e9) / (copy_ms / 1e3)
    data["copy"] = {"mib": nbytes / 2**20, "ms": copy_ms, "gbs": copy_gbs}
    rows.append(("copy_128MiB", "-", "-", copy_ms, copy_gbs, "-"))
    cleanup()

    compiled = None
    try:
        compiled = torch.compile(eager_attn_res, fullgraph=True)
    except Exception:
        pass

    for label, N, B, T, D in BW_SHAPES:
        V, wq, wn, dh = make_inputs(N, B, T, D, torch.bfloat16)
        bytes_fwd = V.numel() * V.element_size() + wq.numel() * wq.element_size() * 2 + B * T * D * 2
        entry = {"N": N, "B": B, "T": T, "D": D, "bytes_fwd": bytes_fwd}
        for fn in (liger, eager_attn_res):
            try:
                _ = fn(V, wq, wn)
            except Exception as exc:
                entry["error"] = err_text(exc)
                break
        if "error" in entry:
            data[label] = entry
            rows.append((label, N, D, "ERR", entry["error"], "-"))
            cleanup()
            continue
        if compiled is not None:
            try:
                _ = compiled(V, wq, wn)
            except Exception:
                pass
        torch.cuda.synchronize()

        def bench_fwd(fn):
            ms = do_bench(lambda: fn(V, wq, wn), warmup=20, rep=80)
            gbs = (bytes_fwd / 1e9) / (ms / 1e3)
            return ms, gbs

        def bench_fwd_bwd(fn):
            def run():
                VV = V.detach().requires_grad_(True)
                wqq = wq.detach().requires_grad_(True)
                wnn = wn.detach().requires_grad_(True)
                h = fn(VV, wqq, wnn)
                torch.autograd.backward(h, dh)

            ms = do_bench(run, warmup=15, rep=50)
            # rough: V+dV+h+dh
            gbs = ((V.numel() * V.element_size() * 2 + B * T * D * 2 * 2) / 1e9) / (ms / 1e3)
            return ms, gbs

        variants = [("liger", liger), ("eager", eager_attn_res)]
        if compiled is not None:
            variants.append(("compile", compiled))
        for vname, fn in variants:
            try:
                fms, fg = bench_fwd(fn)
                bms, bg = bench_fwd_bwd(fn)
                entry[vname] = {"fwd_ms": fms, "fwd_gbs": fg, "fb_ms": bms, "fb_gbs": bg}
                rows.append((f"{label}/{vname}", N, D, fms, fg, bms))
            except Exception as exc:
                entry[vname] = {"error": err_text(exc)}
                rows.append((f"{label}/{vname}", N, D, "ERR", err_text(exc), "-"))
        try:
            h, dV, _, _ = run_variant(liger, V, wq, wn, dh)
            entry["h_vs_eager"] = rel(h, eager_attn_res(V, wq, wn))
            entry["max_blocks"] = _get_max_blocks(N)
        except Exception as exc:
            entry["spot_error"] = err_text(exc)
        data[label] = entry
        cleanup()

    return {
        "table": table(["label", "N", "D", "fwd_ms", "fwd_GB/s", "fb_ms"], rows),
        "data": data,
    }


# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    sections = {}
    md = [
        "# 0038 Liger AttnRes results",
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
        "id": "0038",
        "slug": "liger-attn-res",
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
