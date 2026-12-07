"""Liger-Kernel Llama4 RoPE (`LigerLlama4RopeFunction`).

Llama4 RoPE is complex multiply on interleaved real/imag pairs with a complex
`freqs_cis` table of shape `(B, S, D/2)` (or `(S, D/2)`), not the Llama-style
rotate-half + duplicated cos/sin used by plain Liger RoPE (0024) or Qwen2-VL
M-RoPE (0039). The Triton kernel is in-place, head-parallel
(`grid = (B*S, max(n_q, n_k))`), and reuses the forward with `imag_sign=-1`
for the conjugate backward.

1. Numerics vs fp64 / HF `apply_rotary_emb` for fp32/fp16/bf16 across GQA
   shapes; complex vs `view_as_real` freqs; imag_sign conjugate vs explicit
   `conj()` table.
2. API / layout footguns: in-place Q/K mutation on contiguous BSHD; B>1 freqs
   reshape+truncate; real (dtype-cast) freqs on the fused path vs vision
   reference fallback; short freqs; retain_graph reused grads; GQA head grid.
3. Held / peak memory and bandwidth vs eager HF and torch.compile at
   Llama-4-ish shapes; contrast the head-parallel grid with 0024's layout.

Liger-Kernel is imported unmodified from the submodule.
"""
import gc
import json
import math
import subprocess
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
from transformers.models.llama4.configuration_llama4 import Llama4TextConfig  # noqa: E402
from transformers.models.llama4.modeling_llama4 import (  # noqa: E402
    Llama4TextRotaryEmbedding,
    apply_rotary_emb,
)
from liger_kernel.ops.llama4_rope import (  # noqa: E402
    LigerLlama4RopeFunction,
    _select_kernel_meta,
    llama4_rope_forward,
)
from liger_kernel.transformers.llama4_rope import (  # noqa: E402
    _llama4_vision_rope_reference,
    liger_llama4_text_rotary_pos_emb,
    liger_llama4_vision_rotary_pos_emb,
)

SEED = 0
DEV = "cuda"
DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
NUM_SHAPES = [
    (1, 128, 16, 4, 128),
    (2, 64, 8, 2, 64),
    (1, 97, 12, 2, 96),
    (1, 32, 4, 1, 128),
]
MEM_SHAPES = [
    ("Llama4-text-ish", 1, 512, 32, 8, 128),
    ("GQA-16/4", 1, 512, 16, 4, 128),
    ("long_S", 1, 2048, 16, 4, 128),
]
BW_SHAPES = [
    ("S256", 1, 256, 16, 4, 128),
    ("S1024", 1, 1024, 16, 4, 128),
    ("S4096", 1, 4096, 16, 4, 128),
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


def upstream_commit():
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT / "upstream" / "Liger-Kernel"), "rev-parse", "HEAD"],
            text=True,
        ).strip()
    except Exception as exc:
        return err_text(exc)


def make_freqs(B, S, D, device=DEV, *, batch_identical=True, seed=SEED):
    """Build Llama4-style complex freqs_cis `(B, S, D/2)` via HF embedding."""
    half = D // 2
    n_q = 8
    cfg = Llama4TextConfig(
        hidden_size=n_q * D,
        num_attention_heads=n_q,
        num_key_value_heads=max(1, n_q // 4),
        head_dim=D,
        max_position_embeddings=max(S + 8, 32),
        rope_theta=10000.0,
        rope_scaling=None,
    )
    emb = Llama4TextRotaryEmbedding(config=cfg).to(device)
    if batch_identical:
        pos = torch.arange(S, device=device).unsqueeze(0).expand(B, -1)
    else:
        # Per-batch reversed / shifted positions so B>1 freqs rows differ.
        rows = []
        for b in range(B):
            rows.append((torch.arange(S, device=device) + 3 * b) % max(S + 3 * B, 1))
        pos = torch.stack(rows, dim=0)
    dummy = torch.zeros(B, S, n_q, D, device=device)
    freqs = emb(dummy, pos)
    assert freqs.is_complex() and freqs.shape[-1] == half
    return freqs


def make_qk(B, S, n_q, n_kv, D, dtype, seed=SEED):
    g = torch.Generator(device=DEV).manual_seed(seed)
    q = torch.randn(B, S, n_q, D, device=DEV, dtype=dtype, generator=g)
    k = torch.randn(B, S, n_kv, D, device=DEV, dtype=dtype, generator=g)
    dq = 0.1 * torch.randn(B, S, n_q, D, device=DEV, dtype=dtype, generator=g)
    dk = 0.1 * torch.randn(B, S, n_kv, D, device=DEV, dtype=dtype, generator=g)
    return q, k, dq, dk


def eager_llama4(q, k, freqs_cis):
    return apply_rotary_emb(q, k, freqs_cis)


def fp64_llama4(q, k, freqs_cis):
    # HF path always upcasts q/k to float then complex-mul; do the same in fp64.
    q64 = q.double() if q.dtype != torch.float64 else q
    k64 = k.double() if k.dtype != torch.float64 else k
    f64 = freqs_cis.to(torch.complex128)
    q_ = torch.view_as_complex(q64.reshape(*q64.shape[:-1], -1, 2))
    k_ = torch.view_as_complex(k64.reshape(*k64.shape[:-1], -1, 2))
    # Broadcast freqs like HF: (B, S, 1, D/2)
    if f64.dim() == 2:
        f = f64[None, :, None, :]
    elif f64.dim() == 3:
        f = f64[:, :, None, :]
    else:
        f = f64
    oq = torch.view_as_real(q_ * f).flatten(3)
    ok = torch.view_as_real(k_ * f).flatten(3)
    return oq, ok


def liger(q, k, freqs_cis):
    return LigerLlama4RopeFunction.apply(q, k, freqs_cis)


def run_variant(fn, q, k, freqs, dq, dk):
    qq = q.detach().clone().requires_grad_(True)
    kk = k.detach().clone().requires_grad_(True)
    oq, ok = fn(qq, kk, freqs)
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
        for B, S, n_q, n_kv, D in NUM_SHAPES:
            q, k, dq, dk = make_qk(B, S, n_q, n_kv, D, dt)
            freqs = make_freqs(B, S, D)
            oq_ref, ok_ref = fp64_llama4(q, k, freqs)
            qq = q.double().requires_grad_(True)
            kk = k.double().requires_grad_(True)
            oq64, ok64 = fp64_llama4(qq, kk, freqs)
            # Manual complex backward for fp64 grads (HF apply has no autograd through view_as_complex path cleanly for our pack).
            torch.autograd.backward((oq64, ok64), (dq.double(), dk.double()))
            dq_ref, dk_ref = qq.grad, kk.grad
            floor = {
                "q_floor": rel(oq_ref.to(dt), oq_ref),
                "k_floor": rel(ok_ref.to(dt), ok_ref),
                "dq_floor": rel(dq_ref.to(dt), dq_ref),
            }

            variants = {}
            for name, fn in (("liger", liger), ("eager_hf", eager_llama4)):
                oq, ok, dqq, dkk = run_variant(fn, q, k, freqs, dq, dk)
                variants[name] = pack(oq, ok, dqq, dkk, oq_ref, ok_ref, dq_ref, dk_ref, dt)
                cleanup()

            try:
                compiled = torch.compile(eager_llama4, fullgraph=False)
                oq, ok, dqq, dkk = run_variant(compiled, q, k, freqs, dq, dk)
                variants["torch_compile"] = pack(
                    oq, ok, dqq, dkk, oq_ref, ok_ref, dq_ref, dk_ref, dt
                )
            except Exception as exc:
                variants["torch_compile"] = {"error": err_text(exc)}
            cleanup()

            oq_l, ok_l, dq_l, dk_l = run_variant(liger, q, k, freqs, dq, dk)
            oq_e, ok_e, dq_e, dk_e = run_variant(eager_llama4, q, k, freqs, dq, dk)
            variants["liger_vs_eager"] = {
                "q_rel": rel(oq_l, oq_e),
                "k_rel": rel(ok_l, ok_e),
                "dq_rel": rel(dq_l, dq_e),
                "dk_rel": rel(dk_l, dk_e),
            }
            cleanup()

            # Complex vs already view_as_real interleaved table.
            freqs_real = torch.view_as_real(freqs.reshape(-1, freqs.shape[-1])[:S].contiguous())
            oq_r, ok_r, _, _ = run_variant(liger, q, k, freqs_real, dq, dk)
            variants["view_as_real_freqs"] = {
                "q_rel_vs_complex": rel(oq_r, oq_l),
                "k_rel_vs_complex": rel(ok_r, ok_l),
                "freqs_shape": list(freqs_real.shape),
                "freqs_dtype": str(freqs_real.dtype),
            }
            cleanup()

            key = f"{dname}_B{B}_S{S}_q{n_q}_k{n_kv}_D{D}"
            results[key] = {"floor": floor, **variants}
            rows.append(
                (
                    dname,
                    f"B{B}/S{S}",
                    f"{n_q}/{n_kv}x{D}",
                    variants["liger"]["q_rel"],
                    floor["q_floor"],
                    variants["liger_vs_eager"]["q_rel"],
                    variants["liger"]["dq_rel"],
                    variants["view_as_real_freqs"]["q_rel_vs_complex"],
                )
            )
    return {
        "table": table(
            ["dtype", "BS", "heads", "liger_q", "floor_q", "vs_eager_q", "liger_dq", "real_freqs_q"],
            rows,
        ),
        "data": results,
    }


# ---------------------------------------------------------------- 2. edges / API
def sec_edges():
    rows = []
    data = {}

    # Contiguous BSHD in-place mutation (kernel writes through contiguous clone-or-not).
    q, k, dq, dk = make_qk(2, 64, 8, 2, 64, torch.bfloat16)
    freqs = make_freqs(2, 64, 64)
    q_before, k_before = q.clone(), k.clone()
    qq, kk = q.clone(), k.clone()
    assert qq.is_contiguous() and kk.is_contiguous()
    oq, ok = llama4_rope_forward(qq, kk, freqs, imag_sign=1.0)
    data["inplace_fwd"] = {
        "q_is_oq": qq.data_ptr() == oq.data_ptr(),
        "k_is_ok": kk.data_ptr() == ok.data_ptr(),
        "q_mutated": not bool(torch.equal(qq, q_before)),
        "k_mutated": not bool(torch.equal(kk, k_before)),
        "caller_clone_untouched": bool(torch.equal(q, q_before) and torch.equal(k, k_before)),
    }
    rows.append(
        (
            "inplace contiguous BSHD",
            "q/k mutated",
            data["inplace_fwd"]["q_mutated"],
            data["inplace_fwd"]["k_mutated"],
            f"same_ptr={data['inplace_fwd']['q_is_oq']}",
        )
    )
    cleanup()

    # imag_sign=-1 == conjugate freqs multiply (backward path).
    q, k, dq, dk = make_qk(1, 48, 8, 2, 64, torch.float32)
    freqs = make_freqs(1, 48, 64)
    oq_f, ok_f = llama4_rope_forward(q.clone(), k.clone(), freqs, imag_sign=1.0)
    oq_b, ok_b = llama4_rope_forward(q.clone(), k.clone(), freqs, imag_sign=-1.0)
    # resolve_conj(): view_as_real rejects unresolved conjugate tensors.
    oq_c, ok_c = llama4_rope_forward(
        q.clone(), k.clone(), torch.conj(freqs).resolve_conj(), imag_sign=1.0
    )
    # Round-trip: forward then imag_sign=-1 on output should recover input (unit-modulus cis).
    mid_q, mid_k = llama4_rope_forward(q.clone(), k.clone(), freqs, imag_sign=1.0)
    back_q, back_k = llama4_rope_forward(mid_q.clone(), mid_k.clone(), freqs, imag_sign=-1.0)
    data["imag_sign"] = {
        "bwd_vs_conj_q": rel(oq_b, oq_c),
        "bwd_vs_conj_k": rel(ok_b, ok_c),
        "roundtrip_q": rel(back_q, q),
        "roundtrip_k": rel(back_k, k),
        "fwd_vs_bwd_not_equal": rel(oq_f, oq_b) > 1e-3,
    }
    rows.append(
        (
            "imag_sign=-1 == conj",
            "bwd_vs_conj / roundtrip",
            data["imag_sign"]["bwd_vs_conj_q"],
            data["imag_sign"]["roundtrip_q"],
            data["imag_sign"]["fwd_vs_bwd_not_equal"],
        )
    )
    cleanup()

    # B>1 with per-batch different position ids: Liger reshapes to (B*S, D/2) then
    # truncates to first S rows and indexes by seq only → ignores later batches' freqs.
    B, S, n_q, n_kv, D = 2, 64, 8, 2, 64
    q, k, dq, dk = make_qk(B, S, n_q, n_kv, D, torch.float32)
    freqs_diff = make_freqs(B, S, D, batch_identical=False)
    freqs_same = make_freqs(B, S, D, batch_identical=True)
    oq_l, ok_l, _, _ = run_variant(liger, q, k, freqs_diff, dq, dk)
    oq_e, ok_e, _, _ = run_variant(eager_llama4, q, k, freqs_diff, dq, dk)
    oq_ls, ok_ls, _, _ = run_variant(liger, q, k, freqs_same, dq, dk)
    oq_es, ok_es, _, _ = run_variant(eager_llama4, q, k, freqs_same, dq, dk)
    data["batch_freqs"] = {
        "diff_pos_q_rel": rel(oq_l, oq_e),
        "diff_pos_k_rel": rel(ok_l, ok_e),
        "same_pos_q_rel": rel(oq_ls, oq_es),
        "same_pos_k_rel": rel(ok_ls, ok_es),
        "freqs_diff_batch0_vs_1": rel(freqs_diff[0], freqs_diff[1]),
    }
    rows.append(
        (
            "B>1 per-batch pos",
            "liger vs HF",
            data["batch_freqs"]["diff_pos_q_rel"],
            data["batch_freqs"]["same_pos_q_rel"],
            data["batch_freqs"]["freqs_diff_batch0_vs_1"],
        )
    )
    cleanup()

    # Real freqs (imag dropped, as after model.to(bf16) on a complex buffer).
    q, k, dq, dk = make_qk(1, 32, 4, 2, 64, torch.bfloat16)
    freqs = make_freqs(1, 32, 64)
    freqs_real_dropped = freqs.real.to(torch.bfloat16)  # (1,S,D/2) real
    try:
        oq_f, ok_f = llama4_rope_forward(q.clone(), k.clone(), freqs_real_dropped, imag_sign=1.0)
        fused_real = {
            "q_finite": finite_frac(oq_f),
            "k_finite": finite_frac(ok_f),
            "q_rel_vs_complex": rel(oq_f, liger(q.clone(), k.clone(), freqs)[0]),
        }
    except Exception as exc:
        fused_real = {"error": err_text(exc)}
    # Vision wrapper falls back to reference for non-complex.
    try:
        oq_v, ok_v = liger_llama4_vision_rotary_pos_emb(q.clone(), k.clone(), freqs_real_dropped)
        oq_ref, ok_ref = _llama4_vision_rope_reference(q.clone(), k.clone(), freqs_real_dropped)
        vision = {
            "used_fallback": True,
            "q_rel_vs_ref": rel(oq_v, oq_ref),
            "k_rel_vs_ref": rel(ok_v, ok_ref),
            "q_finite": finite_frac(oq_v),
        }
    except Exception as exc:
        vision = {"error": err_text(exc)}
    data["real_freqs"] = {"fused_path": fused_real, "vision_wrapper": vision}
    rows.append(
        (
            "real freqs (imag dropped)",
            "fused finite / vision vs ref",
            fused_real.get("q_finite", fused_real.get("error")),
            vision.get("q_rel_vs_ref", vision.get("error")),
            vision.get("q_finite", "-"),
        )
    )
    cleanup()

    # Short freqs (S_freq < S): HF broadcasts/indexes differently; Liger uses given rows.
    q, k, dq, dk = make_qk(1, 64, 8, 2, 64, torch.float32)
    freqs_short = make_freqs(1, 32, 64)  # only 32 positions
    try:
        oq_l, ok_l = liger(q.clone(), k.clone(), freqs_short)
        short = {
            "liger_finite": finite_frac(oq_l),
            "error": None,
        }
        try:
            oq_e, ok_e = eager_llama4(q.clone(), k.clone(), freqs_short)
            short["eager_ok"] = True
            short["q_rel"] = rel(oq_l, oq_e)
        except Exception as exc:
            short["eager_ok"] = False
            short["eager_error"] = err_text(exc)
    except Exception as exc:
        short = {"error": err_text(exc)}
    data["short_freqs"] = short
    rows.append(
        (
            "freqs S=32 for q S=64",
            "liger/eager",
            short.get("liger_finite", short.get("error")),
            short.get("eager_ok", short.get("eager_error")),
            short.get("q_rel", short.get("eager_error", "-")),
        )
    )
    cleanup()

    # retain_graph: fresh vs reused dq/dk (backward is in-place on contiguous tiles).
    q, k, _, _ = make_qk(1, 64, 8, 2, 64, torch.float32)
    freqs = make_freqs(1, 64, 64)
    qq = q.clone().requires_grad_(True)
    kk = k.clone().requires_grad_(True)
    oq, ok = liger(qq, kk, freqs)
    dq_seed = torch.randn_like(oq)
    dk_seed = torch.randn_like(ok)
    dq1, dk1 = dq_seed.clone(), dk_seed.clone()
    torch.autograd.backward((oq, ok), (dq1, dk1), retain_graph=True)
    gq1, gk1 = qq.grad.detach().clone(), kk.grad.detach().clone()
    dq1_after = dq1.detach().clone()
    qq.grad = None
    kk.grad = None
    dq2, dk2 = dq_seed.clone(), dk_seed.clone()
    torch.autograd.backward((oq, ok), (dq2, dk2), retain_graph=True)
    gq2, gk2 = qq.grad.detach().clone(), kk.grad.detach().clone()
    qq.grad = None
    kk.grad = None
    # Reuse post-first-backward grad buffers (already conjugate-rotated in place).
    torch.autograd.backward((oq, ok), (dq1, dk1))
    data["retain_graph"] = {
        "fresh_2nd_dq_rel": rel(gq2, gq1),
        "fresh_2nd_dk_rel": rel(gk2, gk1),
        "fresh_bit_equal": bool(torch.equal(gq2, gq1)),
        "reused_dq_rel": rel(qq.grad, gq1),
        "reused_dk_rel": rel(kk.grad, gk1),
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

    # Head-parallel grid meta: n_heads_max = max(n_q, n_k); BLOCK heuristic.
    meta = {}
    for half in (32, 48, 64, 128):
        block, warps = _select_kernel_meta(half)
        meta[f"half_{half}"] = {"BLOCK": block, "warps": warps}
    # GQA with n_q > n_k: programs with pid_h >= n_k skip K stores.
    q, k, dq, dk = make_qk(1, 128, 16, 4, 128, torch.bfloat16)
    freqs = make_freqs(1, 128, 128)
    oq_l, ok_l, dq_l, dk_l = run_variant(liger, q, k, freqs, dq, dk)
    oq_e, ok_e, dq_e, dk_e = run_variant(eager_llama4, q, k, freqs, dq, dk)
    data["head_grid"] = {
        "meta": meta,
        "gqa_16_4": {
            "q_rel": rel(oq_l, oq_e),
            "k_rel": rel(ok_l, ok_e),
            "dq_rel": rel(dq_l, dq_e),
            "dk_rel": rel(dk_l, dk_e),
            "grid": [1 * 128, 16],
        },
    }
    rows.append(
        (
            "head-parallel GQA 16/4",
            "q/k/dq vs HF",
            data["head_grid"]["gqa_16_4"]["q_rel"],
            data["head_grid"]["gqa_16_4"]["k_rel"],
            data["head_grid"]["gqa_16_4"]["dq_rel"],
        )
    )
    cleanup()

    # Functional wrapper == Function.apply
    q, k, dq, dk = make_qk(1, 32, 4, 2, 64, torch.bfloat16)
    freqs = make_freqs(1, 32, 64)
    oq_a, ok_a = liger_llama4_text_rotary_pos_emb(q.clone(), k.clone(), freqs)
    oq_b, ok_b = LigerLlama4RopeFunction.apply(q.clone(), k.clone(), freqs)
    data["functional"] = {"q_rel": rel(oq_a, oq_b), "k_rel": rel(ok_a, ok_b)}
    rows.append(
        (
            "text wrapper == Function",
            "q/k rel",
            data["functional"]["q_rel"],
            data["functional"]["k_rel"],
            "-",
        )
    )
    cleanup()

    return {"table": table(["case", "metric", "a", "b", "c"], rows), "data": data}


# ---------------------------------------------------------------- 3. memory
def measure_mem(fn, q, k, freqs, dq, dk):
    cleanup()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    qq = q.detach().clone().requires_grad_(True)
    kk = k.detach().clone().requires_grad_(True)
    after_in = torch.cuda.memory_allocated()
    oq, ok = fn(qq, kk, freqs)
    torch.cuda.synchronize()
    after_fwd = torch.cuda.memory_allocated()
    torch.autograd.backward((oq, ok), (dq.clone(), dk.clone()))
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    out = {
        "held_fwd_mib": round((after_fwd - after_in) / 2**20, 2),
        "peak_mib": round((peak - base) / 2**20, 2),
        "qk_mib": round((q.numel() + k.numel()) * q.element_size() / 2**20, 2),
        "freqs_mib": round(freqs.numel() * freqs.element_size() / 2**20, 2),
    }
    del qq, kk, oq, ok
    cleanup()
    return out


def sec_memory():
    rows = []
    data = {}
    compiled = None
    try:
        compiled = torch.compile(eager_llama4, fullgraph=False)
    except Exception:
        pass
    for name, B, S, n_q, n_kv, D in MEM_SHAPES:
        q, k, dq, dk = make_qk(B, S, n_q, n_kv, D, torch.bfloat16)
        freqs = make_freqs(B, S, D)
        if compiled is not None:
            try:
                _ = compiled(q[:, :4], k[:, :4], freqs[:, :4] if freqs.dim() == 3 else freqs[:4])
            except Exception:
                pass
        cleanup()
        entry = {}
        variants = [("liger", liger), ("eager_hf", eager_llama4)]
        if compiled is not None:
            variants.append(("torch_compile", compiled))
        for vname, fn in variants:
            try:
                entry[vname] = measure_mem(fn, q, k, freqs, dq, dk)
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
        compiled = torch.compile(eager_llama4, fullgraph=False)
    except Exception:
        pass

    for label, B, S, n_q, n_kv, D in BW_SHAPES:
        q, k, dq, dk = make_qk(B, S, n_q, n_kv, D, torch.bfloat16)
        freqs = make_freqs(B, S, D)
        # Payload: read Q+K+freqs(real+imag), write Q+K
        bytes_fwd = (q.numel() + k.numel()) * q.element_size() * 2 + freqs.numel() * freqs.element_size()
        entry = {"B": B, "S": S, "n_q": n_q, "n_kv": n_kv, "D": D, "bytes_fwd": bytes_fwd}

        if compiled is not None:
            try:
                _ = compiled(q, k, freqs)
            except Exception:
                pass
        torch.cuda.synchronize()

        def bench_fwd(fn):
            ms = do_bench(lambda: fn(q.clone(), k.clone(), freqs), warmup=20, rep=80)
            gbs = (bytes_fwd / 1e9) / (ms / 1e3)
            return ms, gbs

        def bench_fwd_bwd(fn):
            def run():
                qq = q.detach().clone().requires_grad_(True)
                kk = k.detach().clone().requires_grad_(True)
                oq, ok = fn(qq, kk, freqs)
                torch.autograd.backward((oq, ok), (dq.clone(), dk.clone()))

            ms = do_bench(run, warmup=15, rep=50)
            bytes_fb = bytes_fwd + (q.numel() + k.numel()) * q.element_size() * 2
            gbs = (bytes_fb / 1e9) / (ms / 1e3)
            return ms, gbs

        variants = [("liger", liger), ("eager_hf", eager_llama4)]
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
            oq_l, ok_l, _, _ = run_variant(liger, q, k, freqs, dq, dk)
            oq_e, ok_e = eager_llama4(q, k, freqs)
            entry["q_vs_eager"] = rel(oq_l, oq_e)
            entry["k_vs_eager"] = rel(ok_l, ok_e)
            if "liger" in entry and "eager_hf" in entry and "fwd_ms" in entry["liger"]:
                entry["fwd_speedup_vs_eager"] = entry["eager_hf"]["fwd_ms"] / entry["liger"]["fwd_ms"]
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
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    t0 = time.time()
    sections = {}
    md = [
        "# 0040 Liger Llama4 RoPE results",
        "",
        f"- GPU: {GPU.get('name')} (torch {GPU.get('torch')}, cuda {GPU.get('cuda')})",
        f"- Upstream Liger-Kernel: {upstream_commit()[:12]}",
        f"- Seed: {SEED}",
        "",
    ]

    print("== numerics ==", flush=True)
    sections["numerics"] = sec_numerics()
    md += ["## Numerics", "", sections["numerics"]["table"], ""]

    print("== edges ==", flush=True)
    sections["edges"] = sec_edges()
    md += ["## Edges / API", "", sections["edges"]["table"], ""]

    print("== memory ==", flush=True)
    sections["memory"] = sec_memory()
    md += ["## Memory", "", sections["memory"]["table"], ""]

    print("== bandwidth ==", flush=True)
    sections["bandwidth"] = sec_bandwidth()
    md += ["## Bandwidth", "", sections["bandwidth"]["table"], ""]

    elapsed = time.time() - t0
    cleanup()
    payload = {
        "id": "0040",
        "slug": "liger-llama4-rope",
        "upstream_commit": upstream_commit(),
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
    print(f"done in {elapsed:.1f}s, peak {_PEAK_MIB:.1f} MiB", flush=True)


if __name__ == "__main__":
    main()
