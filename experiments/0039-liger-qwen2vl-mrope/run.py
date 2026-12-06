"""Liger-Kernel Qwen2-VL Multimodal RoPE (`LigerQwen2VLMRopeFunction`).

Qwen2-VL M-RoPE keeps three modality axes (temporal / height / width). The
classic HF helper `apply_multimodal_rotary_pos_emb` took cos/sin of shape
`(3, B, S, D)`, multiplied `mrope_section` by 2, and interleaved the three
modality slices into a single cos/sin before a Llama-style rotate-half. Liger
fuses that interleave + rotate into one in-place Triton kernel that indexes
the three modality planes directly and only uses `mrope_section[0]` /
`mrope_section[1]` (width is the remainder of `D/2`). Distinct from 0024
(plain Llama RoPE with a single cos/sin plane).

Transformers ≥ 5 moved the interleave into `Qwen2VLRotaryEmbedding` itself
(`recomposition_frequencies`) and dropped `apply_multimodal_rotary_pos_emb`,
so the public cos/sin is now already-recomposed `(B, S, D)`.

1. Numerics vs fp64 / half-width eager M-RoPE for fp32/fp16/bf16 across GQA
   shapes; divergence of the removed HF `mrope_section * 2` helper (~0.6).
2. API / layout footguns: unused `unsqueeze_dim`; in-place Q/K mutation under
   BHSD-of-BSHD views; `retain_graph` with reused `dQ`/`dK`; n_q=1 / n_kv=1
   makes transpose+contiguous a no-op so backward mutates caller grads;
   section sum != D/2; only T/H used, W inferred; HF≥5 recomposed `(B,S,D)`.
3. Held / peak memory and bandwidth vs eager M-RoPE and torch.compile at
   Qwen2-VL-ish GQA shapes.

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
from liger_kernel.ops.qwen2vl_mrope import (  # noqa: E402
    LigerQwen2VLMRopeFunction,
    qwen2vl_mrope_backward,
    qwen2vl_mrope_forward,
)
from liger_kernel.transformers.functional import liger_qwen2vl_mrope  # noqa: E402
from liger_kernel.transformers.qwen2vl_mrope import (  # noqa: E402
    liger_multimodal_rotary_pos_emb,
)

SEED = 0
DEV = "cuda"
DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
# (B, S, n_q, n_kv, D, mrope_section)
NUM_SHAPES = [
    (1, 128, 16, 4, 128, [16, 24, 24]),
    (2, 64, 8, 2, 64, [8, 12, 12]),
    (1, 97, 12, 2, 96, [16, 16, 16]),
    (1, 32, 4, 1, 128, [16, 24, 24]),
]
MEM_SHAPES = [
    ("Qwen2VL-2B-ish", 1, 512, 12, 2, 128, [16, 24, 24]),
    ("Qwen2VL-7B-ish", 1, 512, 28, 4, 128, [16, 24, 24]),
    ("long_S_2B", 1, 2048, 12, 2, 128, [16, 24, 24]),
]
BW_SHAPES = [
    ("S256", 1, 256, 16, 4, 128, [16, 24, 24]),
    ("S1024", 1, 1024, 16, 4, 128, [16, 24, 24]),
    ("S4096", 1, 4096, 16, 4, 128, [16, 24, 24]),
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


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def make_cos_sin_3plane(B, S, D, dtype, seed=SEED):
    """Build classic (3, B, S, D) duplicated-freq cos/sin for M-RoPE."""
    g = torch.Generator(device=DEV).manual_seed(seed + 7)
    half = D // 2
    # Deterministic angles per modality, then duplicate like Llama cos.
    pos = torch.arange(S, device=DEV, dtype=torch.float64)
    inv = 1.0 / (10000 ** (torch.arange(0, half, device=DEV, dtype=torch.float64) / half))
    planes = []
    for m in range(3):
        # Distinct position offset per modality so T/H/W are not identical.
        freqs = (pos[:, None] + 17 * m) * inv[None, :]
        emb = torch.cat([freqs, freqs], dim=-1)  # (S, D)
        planes.append(emb)
    # Stack modality first, then expand batch.
    emb3 = torch.stack(planes, dim=0)  # (3, S, D)
    emb3 = emb3.unsqueeze(1).expand(3, B, S, D).contiguous()
    # Tiny noise so planes are not bit-identical across dims that matter.
    noise = 1e-6 * torch.randn(emb3.shape, device=DEV, dtype=torch.float64, generator=g)
    emb3 = emb3 + noise
    cos = emb3.cos().to(dtype)
    sin = emb3.sin().to(dtype)
    return cos, sin


def make_qk(B, S, n_q, n_kv, D, dtype, seed=SEED):
    g = torch.Generator(device=DEV).manual_seed(seed)
    # Contiguous BHSD (common after projection).
    q = torch.randn(B, n_q, S, D, device=DEV, dtype=dtype, generator=g)
    k = torch.randn(B, n_kv, S, D, device=DEV, dtype=dtype, generator=g)
    dq = 0.1 * torch.randn(B, n_q, S, D, device=DEV, dtype=dtype, generator=g)
    dk = 0.1 * torch.randn(B, n_kv, S, D, device=DEV, dtype=dtype, generator=g)
    return q, k, dq, dk


def make_qk_bshd_view(B, S, n_q, n_kv, D, dtype, seed=SEED):
    """BHSD view of contiguous BSHD storage — transpose+contiguous can be a no-op."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    q_bshd = torch.randn(B, S, n_q, D, device=DEV, dtype=dtype, generator=g)
    k_bshd = torch.randn(B, S, n_kv, D, device=DEV, dtype=dtype, generator=g)
    q = q_bshd.transpose(1, 2)  # BHSD view
    k = k_bshd.transpose(1, 2)
    dq = 0.1 * torch.randn_like(q)
    dk = 0.1 * torch.randn_like(k)
    return q, k, dq, dk, q_bshd, k_bshd


def classic_hf_mrope_x2(q, k, cos, sin, mrope_section, unsqueeze_dim=1):
    """Pre-transformers-5 `apply_multimodal_rotary_pos_emb` (removed in 5.x).

    Doubles `mrope_section` and interleaves on the already-duplicated `(3,B,S,D)`
    table. That is NOT the same as half-width interleave + re-duplicate when the
    three modality planes differ (rel L2 ~0.6); kept as a regression probe.
    """
    section = [2 * s for s in mrope_section]
    cos_i = torch.cat(
        [m[i % 3] for i, m in enumerate(cos.split(section, dim=-1))],
        dim=-1,
    ).unsqueeze(unsqueeze_dim)
    sin_i = torch.cat(
        [m[i % 3] for i, m in enumerate(sin.split(section, dim=-1))],
        dim=-1,
    ).unsqueeze(unsqueeze_dim)
    q_out = (q * cos_i) + (rotate_half(q) * sin_i)
    k_out = (k * cos_i) + (rotate_half(k) * sin_i)
    return q_out, k_out


def eager_mrope(q, k, cos, sin, mrope_section, unsqueeze_dim=1):
    """Half-width section interleave then duplicate — matches Liger and HF≥5.

    Liger's Triton kernel indexes `mrope_section` on the left half of each
    modality plane and applies the same cos/sin to both halves via rotate-half.
    Transformers≥5 does the same interleave inside
    `Qwen2VLRotaryEmbedding.recomposition_frequencies` before a plain Llama
    `apply_rotary_pos_emb`.
    """
    half = cos.shape[-1] // 2
    c_half = cos[..., :half]
    s_half = sin[..., :half]
    c = torch.cat(
        [m[i % 3] for i, m in enumerate(c_half.split(mrope_section, dim=-1))],
        dim=-1,
    )
    s = torch.cat(
        [m[i % 3] for i, m in enumerate(s_half.split(mrope_section, dim=-1))],
        dim=-1,
    )
    cos_i = torch.cat((c, c), dim=-1).unsqueeze(unsqueeze_dim)
    sin_i = torch.cat((s, s), dim=-1).unsqueeze(unsqueeze_dim)
    q_out = (q * cos_i) + (rotate_half(q) * sin_i)
    k_out = (k * cos_i) + (rotate_half(k) * sin_i)
    return q_out, k_out


def fp64_mrope(q, k, cos, sin, mrope_section):
    return eager_mrope(
        q.double(),
        k.double(),
        cos.double(),
        sin.double(),
        mrope_section,
    )


def recompose_like_hf5(cos3, sin3, mrope_section):
    """Mimic transformers≥5 `recomposition_frequencies` → `(B, S, D)`."""
    half = cos3.shape[-1] // 2
    c_half = cos3[..., :half]
    s_half = sin3[..., :half]
    c = torch.cat(
        [m[i % 3] for i, m in enumerate(c_half.split(mrope_section, dim=-1))],
        dim=-1,
    )
    s = torch.cat(
        [m[i % 3] for i, m in enumerate(s_half.split(mrope_section, dim=-1))],
        dim=-1,
    )
    return torch.cat((c, c), dim=-1), torch.cat((s, s), dim=-1)


def llama_apply(q, k, cos, sin, unsqueeze_dim=1):
    cos_u = cos.unsqueeze(unsqueeze_dim)
    sin_u = sin.unsqueeze(unsqueeze_dim)
    return (q * cos_u) + (rotate_half(q) * sin_u), (k * cos_u) + (rotate_half(k) * sin_u)


def liger(q, k, cos, sin, mrope_section, unsqueeze_dim=1):
    return LigerQwen2VLMRopeFunction.apply(q, k, cos, sin, mrope_section, unsqueeze_dim)


def run_variant(fn, q, k, cos, sin, mrope_section, dq, dk, unsqueeze_dim=1):
    qq = q.detach().clone().requires_grad_(True)
    kk = k.detach().clone().requires_grad_(True)
    oq, ok = fn(qq, kk, cos, sin, mrope_section, unsqueeze_dim)
    # Clone grad buffers: when n_q==1 or n_kv==1, Liger's transpose+contiguous
    # is a no-op and the in-place backward mutates the caller's dq/dk.
    torch.autograd.backward((oq, ok), (dq.clone(), dk.clone()))
    return oq.detach(), ok.detach(), qq.grad.detach(), kk.grad.detach()


def pack(oq, ok, dq, dk, oq_ref, ok_ref, dq_ref, dk_ref, dtype):
    return {
        "q_rel": rel(oq, oq_ref),
        "k_rel": rel(ok, ok_ref),
        "dq_rel": rel(dq, dq_ref),
        "dk_rel": rel(dk, dk_ref),
        "q_vs_floor": rel(oq, oq_ref.to(dtype)),
        "k_vs_floor": rel(ok, ok_ref.to(dtype)),
        "q_max": max_abs(oq, oq_ref),
        "dq_max": max_abs(dq, dq_ref),
        "q_finite": finite_frac(oq),
        "dq_finite": finite_frac(dq),
    }


# ---------------------------------------------------------------- 1. numerics
def sec_numerics():
    rows = []
    results = {}
    for dname, dt in DTYPES.items():
        for B, S, n_q, n_kv, D, section in NUM_SHAPES:
            q, k, dq, dk = make_qk(B, S, n_q, n_kv, D, dt)
            cos, sin = make_cos_sin_3plane(B, S, D, dt)
            oq_ref, ok_ref = fp64_mrope(q, k, cos, sin, section)
            qq = q.double().requires_grad_(True)
            kk = k.double().requires_grad_(True)
            oq64, ok64 = fp64_mrope(qq, kk, cos, sin, section)
            torch.autograd.backward((oq64, ok64), (dq.double(), dk.double()))
            dq_ref, dk_ref = qq.grad, kk.grad
            floor = {
                "q_floor": rel(oq_ref.to(dt), oq_ref),
                "k_floor": rel(ok_ref.to(dt), ok_ref),
                "dq_floor": rel(dq_ref.to(dt), dq_ref),
            }

            variants = {}
            for name, fn in (
                ("liger", liger),
                ("eager", eager_mrope),
                ("classic_x2", classic_hf_mrope_x2),
            ):
                oq, ok, dqq, dkk = run_variant(fn, q, k, cos, sin, section, dq, dk)
                variants[name] = pack(oq, ok, dqq, dkk, oq_ref, ok_ref, dq_ref, dk_ref, dt)
                cleanup()

            try:
                compiled = torch.compile(eager_mrope, fullgraph=True)
                oq, ok, dqq, dkk = run_variant(compiled, q, k, cos, sin, section, dq, dk)
                variants["torch_compile"] = pack(
                    oq, ok, dqq, dkk, oq_ref, ok_ref, dq_ref, dk_ref, dt
                )
            except Exception as exc:
                variants["torch_compile"] = {"error": err_text(exc)}
            cleanup()

            # Cross-check liger vs eager half-interleave
            oq_l, ok_l, dq_l, dk_l = run_variant(liger, q, k, cos, sin, section, dq, dk)
            oq_e, ok_e, dq_e, dk_e = run_variant(
                eager_mrope, q, k, cos, sin, section, dq, dk
            )
            variants["liger_vs_eager"] = {
                "q_rel": rel(oq_l, oq_e),
                "k_rel": rel(ok_l, ok_e),
                "dq_rel": rel(dq_l, dq_e),
                "dk_rel": rel(dk_l, dk_e),
            }
            cleanup()

            key = f"{dname}_B{B}_S{S}_q{n_q}_kv{n_kv}_D{D}"
            results[key] = {
                "floor": floor,
                "section": section,
                "variants": variants,
            }
            for vname, v in variants.items():
                if "error" in v:
                    rows.append((dname, S, D, vname, "ERR", v["error"], "-", "-"))
                elif vname == "liger_vs_eager":
                    rows.append(
                        (
                            dname,
                            S,
                            D,
                            vname,
                            v["q_rel"],
                            v["k_rel"],
                            v["dq_rel"],
                            v["dk_rel"],
                        )
                    )
                else:
                    rows.append(
                        (
                            dname,
                            S,
                            D,
                            vname,
                            v["q_rel"],
                            v["dq_rel"],
                            v["q_vs_floor"],
                            floor["q_floor"],
                        )
                    )
    return {
        "table": table(
            ["dtype", "S", "D", "variant", "q_rel", "dq_or_k", "q_vs_floor", "cast_floor"],
            rows,
        ),
        "data": results,
    }


# ---------------------------------------------------------------- 2. edges / API
def sec_edges():
    rows = []
    data = {}
    B, S, n_q, n_kv, D = 2, 64, 8, 2, 128
    section = [16, 24, 24]
    q, k, dq, dk = make_qk(B, S, n_q, n_kv, D, torch.bfloat16)
    cos, sin = make_cos_sin_3plane(B, S, D, torch.bfloat16)

    # unsqueeze_dim accepted but unused (kernel always indexes as if BHSD)
    oq1, ok1 = liger(q.clone(), k.clone(), cos, sin, section, unsqueeze_dim=1)
    oq2, ok2 = liger(q.clone(), k.clone(), cos, sin, section, unsqueeze_dim=2)
    data["unsqueeze_dim"] = {
        "q_rel": rel(oq1, oq2),
        "k_rel": rel(ok1, ok2),
        "bit_equal_q": bool(torch.equal(oq1, oq2)),
    }
    rows.append(
        (
            "unsqueeze_dim 1 vs 2",
            "q/k rel",
            data["unsqueeze_dim"]["q_rel"],
            data["unsqueeze_dim"]["k_rel"],
            data["unsqueeze_dim"]["bit_equal_q"],
        )
    )
    cleanup()

    # Functional wrappers match Function.apply
    oq_f, ok_f = liger_qwen2vl_mrope(q.clone(), k.clone(), cos, sin, section)
    oq_c, ok_c = liger_multimodal_rotary_pos_emb(q.clone(), k.clone(), cos, sin, section)
    oq_a, ok_a = LigerQwen2VLMRopeFunction.apply(q.clone(), k.clone(), cos, sin, section)
    data["wrappers"] = {
        "functional_vs_apply_q": rel(oq_f, oq_a),
        "class_vs_apply_q": rel(oq_c, oq_a),
        "functional_vs_apply_k": rel(ok_f, ok_a),
    }
    rows.append(
        (
            "wrappers",
            "fn/class vs apply",
            data["wrappers"]["functional_vs_apply_q"],
            data["wrappers"]["class_vs_apply_q"],
            data["wrappers"]["functional_vs_apply_k"],
        )
    )
    cleanup()

    # Only section[0]/[1] matter; width = D/2 - t - h. Mutating section[2] is a no-op.
    sec_w_wrong = [16, 24, 99]
    oq_a, ok_a, dq_a, dk_a = run_variant(liger, q, k, cos, sin, section, dq, dk)
    oq_b, ok_b, dq_b, dk_b = run_variant(liger, q, k, cos, sin, sec_w_wrong, dq, dk)
    data["section2_ignored"] = {
        "q_rel": rel(oq_a, oq_b),
        "k_rel": rel(ok_a, ok_b),
        "dq_rel": rel(dq_a, dq_b),
        "bit_equal_q": bool(torch.equal(oq_a, oq_b)),
    }
    rows.append(
        (
            "section[2] ignored",
            "q/k/dq",
            data["section2_ignored"]["q_rel"],
            data["section2_ignored"]["k_rel"],
            data["section2_ignored"]["dq_rel"],
        )
    )
    cleanup()

    # Eager / classic_x2 require sum(section) == D/2 (split sizes); Liger fills
    # the remainder as width and still runs when the sum is short.
    sec_short = [8, 8, 8]  # sum 24 < 64
    try:
        oq_e, ok_e = eager_mrope(q, k, cos, sin, sec_short)
        eager_ok = True
        eager_err = None
    except Exception as exc:
        oq_e = ok_e = None
        eager_ok = False
        eager_err = err_text(exc)
    try:
        oq_x, ok_x = classic_hf_mrope_x2(q, k, cos, sin, sec_short)
        x2_ok = True
        x2_err = None
    except Exception as exc:
        x2_ok = False
        x2_err = err_text(exc)
    try:
        oq_l, ok_l = liger(q.clone(), k.clone(), cos, sin, sec_short)
        lig_ok = True
        lig_err = None
        vs = rel(oq_l, oq_e) if eager_ok else None
    except Exception as exc:
        lig_ok = False
        lig_err = err_text(exc)
        vs = None
    data["section_sum_short"] = {
        "eager_ok": eager_ok,
        "eager_err": eager_err,
        "classic_x2_ok": x2_ok,
        "classic_x2_err": x2_err,
        "liger_ok": lig_ok,
        "liger_err": lig_err,
        "q_rel_if_both": vs,
        "liger_implied_W": D // 2 - sec_short[0] - sec_short[1],
    }
    rows.append(
        (
            "section sum < D/2",
            "eager/x2/liger",
            f"eager={eager_ok}",
            f"x2={x2_ok}",
            f"liger={lig_ok} rel={vs}" if vs is not None else (lig_err or eager_err or x2_err or "-"),
        )
    )
    cleanup()

    # All-temporal section: [D/2, 0, 0] — Liger W=0, H=0; matches eager and x2
    sec_t = [D // 2, 0, 0]
    oq_l, ok_l, dq_l, dk_l = run_variant(liger, q, k, cos, sin, sec_t, dq, dk)
    oq_e, ok_e, dq_e, dk_e = run_variant(eager_mrope, q, k, cos, sin, sec_t, dq, dk)
    oq_x, ok_x, dq_x, dk_x = run_variant(classic_hf_mrope_x2, q, k, cos, sin, sec_t, dq, dk)
    data["all_temporal"] = {
        "q_rel_eager": rel(oq_l, oq_e),
        "dq_rel_eager": rel(dq_l, dq_e),
        "q_rel_x2": rel(oq_l, oq_x),
        "dq_rel_x2": rel(dq_l, dq_x),
    }
    rows.append(
        (
            "all-temporal section",
            "vs eager / vs x2",
            data["all_temporal"]["q_rel_eager"],
            data["all_temporal"]["dq_rel_eager"],
            data["all_temporal"]["q_rel_x2"],
        )
    )
    cleanup()

    # HF≥5 recompose to (B,S,D) then Llama apply == eager on (3,B,S,D).
    # Old x2 path diverges (~0.6) when modality planes differ.
    cos_r, sin_r = recompose_like_hf5(cos.float(), sin.float(), section)
    cos_r, sin_r = cos_r.to(q.dtype), sin_r.to(q.dtype)
    oq_new, ok_new = llama_apply(q, k, cos_r, sin_r)
    oq_e, ok_e = eager_mrope(q, k, cos, sin, section)
    oq_x, ok_x = classic_hf_mrope_x2(q, k, cos, sin, section)
    data["hf5_recompose"] = {
        "vs_eager_q": rel(oq_new, oq_e),
        "vs_eager_k": rel(ok_new, ok_e),
        "vs_x2_q": rel(oq_new, oq_x),
        "recomposed_shape": list(cos_r.shape),
        "classic_shape": list(cos.shape),
    }
    rows.append(
        (
            "HF5 recompose",
            "vs eager / vs x2",
            data["hf5_recompose"]["vs_eager_q"],
            data["hf5_recompose"]["vs_x2_q"],
            str(data["hf5_recompose"]["recomposed_shape"]),
        )
    )
    cleanup()

    # Pass recomposed (B,S,D) into Liger — wrong rank; may run with NaNs.
    try:
        oq_bad, ok_bad = liger(q.clone(), k.clone(), cos_r, sin_r, section)
        data["liger_on_recomposed"] = {
            "ok": True,
            "q_rel_vs_eager": rel(oq_bad, oq_e),
            "q_finite": finite_frac(oq_bad),
            "cos_shape": list(cos_r.shape),
        }
        rows.append(
            (
                "liger on HF5 (B,S,D)",
                "rel/finite",
                data["liger_on_recomposed"]["q_rel_vs_eager"],
                data["liger_on_recomposed"]["q_finite"],
                str(list(cos_r.shape)),
            )
        )
    except Exception as exc:
        data["liger_on_recomposed"] = {"ok": False, "error": err_text(exc)}
        rows.append(("liger on HF5 (B,S,D)", "ERR", data["liger_on_recomposed"]["error"], "-", "-"))
    cleanup()

    # In-place mutation on contiguous BHSD (should copy first → caller intact)
    q_c = q.detach().clone().contiguous()
    k_c = k.detach().clone().contiguous()
    q_before = q_c.clone()
    k_before = k_c.clone()
    _ = liger(q_c, k_c, cos, sin, section)
    data["inplace_contiguous_bhsd"] = {
        "q_mutated": not bool(torch.equal(q_c, q_before)),
        "k_mutated": not bool(torch.equal(k_c, k_before)),
        "q_is_contiguous": bool(q_c.is_contiguous()),
    }
    rows.append(
        (
            "inplace contig BHSD",
            "q/k mutated",
            data["inplace_contiguous_bhsd"]["q_mutated"],
            data["inplace_contiguous_bhsd"]["k_mutated"],
            data["inplace_contiguous_bhsd"]["q_is_contiguous"],
        )
    )
    cleanup()

    # BHSD view of BSHD storage — transpose+contiguous may be no-op → mutate
    q_v, k_v, dq_v, dk_v, q_bshd, k_bshd = make_qk_bshd_view(B, S, n_q, n_kv, D, torch.bfloat16)
    cos_v, sin_v = make_cos_sin_3plane(B, S, D, torch.bfloat16)
    q_bshd_before = q_bshd.clone()
    k_bshd_before = k_bshd.clone()
    # Does transpose+contiguous copy?
    q_t = q_v.transpose(1, 2)
    k_t = k_v.transpose(1, 2)
    data["view_layout"] = {
        "q_bhsd_contiguous": bool(q_v.is_contiguous()),
        "q_transpose_contiguous_same_storage": q_t.data_ptr() == q_v.data_ptr()
        and q_t.contiguous().data_ptr() == q_t.data_ptr(),
        "after_transpose_is_contiguous": bool(q_t.is_contiguous()),
    }
    oq_v, ok_v = liger(q_v, k_v, cos_v, sin_v, section)
    data["inplace_bshd_view"] = {
        "q_storage_mutated": not bool(torch.equal(q_bshd, q_bshd_before)),
        "k_storage_mutated": not bool(torch.equal(k_bshd, k_bshd_before)),
        "q_rel_vs_eager": rel(
            oq_v,
            eager_mrope(
                q_bshd_before.transpose(1, 2),
                k_bshd_before.transpose(1, 2),
                cos_v,
                sin_v,
                section,
            )[0],
        ),
    }
    rows.append(
        (
            "inplace BSHD view",
            "storage mutated",
            data["inplace_bshd_view"]["q_storage_mutated"],
            data["inplace_bshd_view"]["k_storage_mutated"],
            data["inplace_bshd_view"]["q_rel_vs_eager"],
        )
    )
    cleanup()

    # retain_graph: clone grads BEFORE first backward (backward is in-place on dq/dk)
    q0, k0, _, _ = make_qk(B, S, n_q, n_kv, D, torch.float32)
    cos0, sin0 = make_cos_sin_3plane(B, S, D, torch.float32)
    qq = q0.detach().clone().requires_grad_(True)
    kk = k0.detach().clone().requires_grad_(True)
    oq, ok = liger(qq, kk, cos0, sin0, section)
    dq_seed = torch.randn_like(oq)
    dk_seed = torch.randn_like(ok)
    dq1 = dq_seed.clone()
    dk1 = dk_seed.clone()
    torch.autograd.backward((oq, ok), (dq1, dk1), retain_graph=True)
    gq1, gk1 = qq.grad.detach().clone(), kk.grad.detach().clone()
    dq1_after = dq1.detach().clone()
    qq.grad = None
    kk.grad = None
    # Fresh grads from the same seed
    dq2 = dq_seed.clone()
    dk2 = dk_seed.clone()
    torch.autograd.backward((oq, ok), (dq2, dk2), retain_graph=True)
    gq2, gk2 = qq.grad.detach().clone(), kk.grad.detach().clone()
    qq.grad = None
    kk.grad = None
    # Reuse post-first-backward grad buffers (already inverse-rotated in place)
    torch.autograd.backward((oq, ok), (dq1, dk1))
    data["retain_graph"] = {
        "fresh_2nd_dq_rel": rel(gq2, gq1),
        "fresh_bit_equal": bool(torch.equal(gq2, gq1)),
        "reused_dq_rel": rel(qq.grad, gq1),
        "dq_buffer_mutated_by_bwd": not bool(torch.equal(dq1_after, dq_seed)),
    }
    rows.append(
        (
            "retain_graph",
            "fresh/reused/mut",
            data["retain_graph"]["fresh_2nd_dq_rel"],
            data["retain_graph"]["reused_dq_rel"],
            data["retain_graph"]["dq_buffer_mutated_by_bwd"],
        )
    )
    cleanup()

    # Odd S + GQA stress
    q, k, dq, dk = make_qk(1, 131, 28, 4, 128, torch.bfloat16)
    cos, sin = make_cos_sin_3plane(1, 131, 128, torch.bfloat16)
    oq_l, ok_l, dq_l, dk_l = run_variant(liger, q, k, cos, sin, section, dq, dk)
    oq_e, ok_e, dq_e, dk_e = run_variant(eager_mrope, q, k, cos, sin, section, dq, dk)
    data["odd_S_gqa"] = {
        "q_rel": rel(oq_l, oq_e),
        "k_rel": rel(ok_l, ok_e),
        "dq_rel": rel(dq_l, dq_e),
        "dk_rel": rel(dk_l, dk_e),
    }
    rows.append(
        (
            "S=131 GQA 28/4",
            "q/k/dq vs eager",
            data["odd_S_gqa"]["q_rel"],
            data["odd_S_gqa"]["k_rel"],
            data["odd_S_gqa"]["dq_rel"],
        )
    )
    cleanup()

    # n_q=1 / n_kv=1: transpose(1,2) of contiguous BHSD is itself contiguous, so
    # Liger's in-place backward mutates the caller's grad buffers (MQA / tiny GQA).
    for label, n_q, n_kv in (("n_kv=1", 8, 1), ("n_q=1", 1, 1)):
        q, k, dq, dk = make_qk(2, 64, n_q, n_kv, 128, torch.float32)
        cos, sin = make_cos_sin_3plane(2, 64, 128, torch.float32)
        dq_before = dq.clone()
        dk_before = dk.clone()
        qq = q.clone().requires_grad_(True)
        kk = k.clone().requires_grad_(True)
        oq, ok = liger(qq, kk, cos, sin, section)
        torch.autograd.backward((oq, ok), (dq, dk))  # intentionally uncloned
        data[f"inplace_grad_{label}"] = {
            "dq_mutated": not bool(torch.equal(dq, dq_before)),
            "dk_mutated": not bool(torch.equal(dk, dk_before)),
            "q_transpose_contig": bool(q.transpose(1, 2).is_contiguous()),
            "k_transpose_contig": bool(k.transpose(1, 2).is_contiguous()),
        }
        rows.append(
            (
                f"inplace grad {label}",
                "dq/dk mutated",
                data[f"inplace_grad_{label}"]["dq_mutated"],
                data[f"inplace_grad_{label}"]["dk_mutated"],
                f"qT={data[f'inplace_grad_{label}']['q_transpose_contig']} kT={data[f'inplace_grad_{label}']['k_transpose_contig']}",
            )
        )
        cleanup()

    return {"table": table(["case", "metric", "a", "b", "c"], rows), "data": data}


# ---------------------------------------------------------------- 3. memory
def measure_mem(fn, q, k, cos, sin, section, dq, dk):
    cleanup()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    qq = q.detach().clone().requires_grad_(True)
    kk = k.detach().clone().requires_grad_(True)
    after_in = torch.cuda.memory_allocated()
    oq, ok = fn(qq, kk, cos, sin, section)
    torch.cuda.synchronize()
    after_fwd = torch.cuda.memory_allocated()
    torch.autograd.backward((oq, ok), (dq, dk))
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    out = {
        "held_fwd_mib": round((after_fwd - after_in) / 2**20, 2),
        "peak_mib": round((peak - base) / 2**20, 2),
        "qk_mib": round((q.numel() + k.numel()) * q.element_size() / 2**20, 2),
        "cos_mib": round(cos.numel() * cos.element_size() / 2**20, 2),
    }
    del qq, kk, oq, ok
    cleanup()
    return out


def sec_memory():
    rows = []
    data = {}
    compiled = None
    try:
        compiled = torch.compile(eager_mrope, fullgraph=True)
    except Exception:
        pass
    for name, B, S, n_q, n_kv, D, section in MEM_SHAPES:
        q, k, dq, dk = make_qk(B, S, n_q, n_kv, D, torch.bfloat16)
        cos, sin = make_cos_sin_3plane(B, S, D, torch.bfloat16)
        if compiled is not None:
            try:
                run_variant(
                    compiled,
                    q[:, :, :4, :],
                    k[:, :, :4, :],
                    cos[:, :, :4, :],
                    sin[:, :, :4, :],
                    section,
                    dq[:, :, :4, :],
                    dk[:, :, :4, :],
                )
            except Exception:
                pass
        cleanup()
        entry = {}
        variants = [("liger", liger), ("eager", eager_mrope)]
        if compiled is not None:
            variants.append(("torch_compile", compiled))
        for vname, fn in variants:
            try:
                entry[vname] = measure_mem(fn, q, k, cos, sin, section, dq, dk)
            except Exception as exc:
                entry[vname] = {"error": err_text(exc)}
            rows.append(
                (
                    name,
                    S,
                    n_q,
                    vname,
                    entry[vname].get("held_fwd_mib", "-"),
                    entry[vname].get("peak_mib", "-"),
                    entry[vname].get("qk_mib", entry[vname].get("error", "-")),
                )
            )
        data[name] = entry
    return {
        "table": table(
            ["shape", "S", "n_q", "variant", "held_fwd_MiB", "peak_MiB", "qk_or_err"],
            rows,
        ),
        "data": data,
    }


# ---------------------------------------------------------------- 4. bandwidth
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
        compiled = torch.compile(eager_mrope, fullgraph=True)
    except Exception:
        pass

    for label, B, S, n_q, n_kv, D, section in BW_SHAPES:
        q, k, dq, dk = make_qk(B, S, n_q, n_kv, D, torch.bfloat16)
        cos, sin = make_cos_sin_3plane(B, S, D, torch.bfloat16)
        # Payload: read Q+K+cos+sin (3 planes), write Q+K
        bytes_fwd = (
            (q.numel() + k.numel()) * q.element_size() * 2
            + cos.numel() * cos.element_size()
            + sin.numel() * sin.element_size()
        )
        entry = {"B": B, "S": S, "n_q": n_q, "n_kv": n_kv, "D": D, "bytes_fwd": bytes_fwd}

        if compiled is not None:
            try:
                _ = compiled(q, k, cos, sin, section)
            except Exception:
                pass
        torch.cuda.synchronize()

        def bench_fwd(fn):
            ms = do_bench(lambda: fn(q, k, cos, sin, section), warmup=20, rep=80)
            gbs = (bytes_fwd / 1e9) / (ms / 1e3)
            return ms, gbs

        def bench_fwd_bwd(fn):
            def run():
                qq = q.detach().requires_grad_(True)
                kk = k.detach().requires_grad_(True)
                oq, ok = fn(qq, kk, cos, sin, section)
                torch.autograd.backward((oq, ok), (dq, dk))

            ms = do_bench(run, warmup=15, rep=50)
            bytes_fb = bytes_fwd + (q.numel() + k.numel()) * q.element_size() * 2
            gbs = (bytes_fb / 1e9) / (ms / 1e3)
            return ms, gbs

        variants = [("liger", liger), ("eager", eager_mrope)]
        if compiled is not None:
            variants.append(("compile", compiled))
        for vname, fn in variants:
            try:
                fms, fg = bench_fwd(fn)
                bms, bg = bench_fwd_bwd(fn)
                entry[vname] = {"fwd_ms": fms, "fwd_gbs": fg, "fb_ms": bms, "fb_gbs": bg}
                rows.append((f"{label}/{vname}", S, n_q, fms, fg, bms))
            except Exception as exc:
                entry[vname] = {"error": err_text(exc)}
                rows.append((f"{label}/{vname}", S, n_q, "ERR", err_text(exc), "-"))

        try:
            oq_l, ok_l, _, _ = run_variant(liger, q, k, cos, sin, section, dq, dk)
            oq_e, ok_e = eager_mrope(q, k, cos, sin, section)
            oq_x, ok_x = classic_hf_mrope_x2(q, k, cos, sin, section)
            entry["q_vs_eager"] = rel(oq_l, oq_e)
            entry["k_vs_eager"] = rel(ok_l, ok_e)
            entry["q_vs_classic_x2"] = rel(oq_l, oq_x)
        except Exception as exc:
            entry["spot_error"] = err_text(exc)
        data[label] = entry
        cleanup()

    return {
        "table": table(["label", "S", "n_q", "fwd_ms", "fwd_GB/s", "fb_ms"], rows),
        "data": data,
    }


# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    sections = {}
    md = [
        "# 0039 Liger Qwen2-VL M-RoPE results",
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
    md += ["## Edges / API", "", sections["edges"]["table"], ""]

    print("== memory ==")
    sections["memory"] = sec_memory()
    md += ["## Memory", "", sections["memory"]["table"], ""]

    print("== bandwidth ==")
    sections["bandwidth"] = sec_bandwidth()
    md += ["## Bandwidth", "", sections["bandwidth"]["table"], ""]

    elapsed = time.time() - t0
    cleanup()
    payload = {
        "id": "0039",
        "slug": "liger-qwen2vl-mrope",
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
