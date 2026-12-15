"""Liger-Kernel fused CE + TVD (`LigerFusedCETVDFunction`).

Distillation that mixes a hard-label CE term with a TVD soft term normally
builds two full `(BT, V)` float32 softmax temporaries plus a saved gradient
tile. This op streams the vocab in tiles of `MAX_FUSED_SIZE = 16384`, returns
both terms *unreduced* as `(BT,)` float32, and keeps only `O(BT)` extras
(student/teacher LSE + `sigma`) for backward — recomputing both distributions
from the logits the caller already holds.

1. Numerics vs fp64 analytic and eager fp32 softmax CE/TVD for fp32 / fp16 /
   bf16; asymmetric upstream grads so the two terms cannot cancel.
2. Streaming past one tile: V = 32k / 128k / 152k and a non-power-of-two V;
   tile plan vs `MAX_FUSED_SIZE`.
3. Held / peak memory and latency vs eager / `torch.compile` / separate Liger
   CE (`reduction=none`) + eager TVD at 32k–152k vocab.
4. API edges: ignore_index (partial / all), self-distillation and constructed
   probability ties, teacher receives no gradient, `-inf` / NaN rows,
   retain_graph + scaled grads, Module wrapper, shape validation.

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
import torch.nn.functional as F  # noqa: E402
import triton  # noqa: E402
from liger_kernel.ops.cross_entropy import LigerCrossEntropyFunction  # noqa: E402
from liger_kernel.ops.fused_ce_tvd import (  # noqa: E402
    MAX_FUSED_SIZE,
    LigerFusedCETVDFunction,
    get_num_warps,
)
from liger_kernel.transformers.fused_ce_tvd import LigerFusedCETVDLoss  # noqa: E402

SEED = 0
DEV = "cuda"
II = -100
DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}

NUM_SHAPES = [
    ("V4k", 64, 4096),
    ("V32k", 32, 32000),
    ("V30k_odd", 32, 30001),
]
STREAM_SHAPES = [
    ("32k", 16, 32000),
    ("Llama-3 128k", 8, 128256),
    ("Qwen3 152k", 8, 151936),
]
PERF_VOCABS = [
    ("32k", 32000),
    ("Llama-3 128k", 128256),
    ("Qwen3 152k", 151936),
]
PERF_BTS = [64, 256, 1024]
COMPILE_CELLS = {(32000, 256), (128256, 64), (151936, 64)}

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
    if a is None or b is None:
        return None
    a = a.detach().double()
    b = b.detach().double()
    den = b.norm()
    return float((a - b).norm() / den.clamp_min(1e-300))


def scalar_rel(a, b):
    if a is None or b is None:
        return None
    if not math.isfinite(a) or not math.isfinite(b):
        return float("nan")
    return abs(a - b) / max(abs(b), 1e-300)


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


def tile_plan(V):
    block = min(MAX_FUSED_SIZE, triton.next_power_of_2(V))
    return {
        "V": V,
        "BLOCK_SIZE": block,
        "num_warps": get_num_warps(block),
        "num_tiles": triton.cdiv(V, block),
        "MAX_FUSED_SIZE": MAX_FUSED_SIZE,
    }


# ---------------------------------------------------------------- references
def eager_ce_tvd(student_logits, teacher_logits, target, ignore_index=II):
    """Eager reference matching upstream unit tests (fp32 softmax math)."""
    student = student_logits.float()
    teacher = teacher_logits.float()
    p = torch.softmax(student, dim=-1)
    q = torch.softmax(teacher, dim=-1)
    ce = F.cross_entropy(student, target, reduction="none", ignore_index=ignore_index)
    tvd = 0.5 * (p - q).abs().sum(dim=-1)
    ignored = target == ignore_index
    ce = torch.where(ignored, torch.zeros_like(ce), ce)
    tvd = torch.where(ignored, torch.zeros_like(tvd), tvd)
    return ce, tvd


def ref_fp64(student_logits, teacher_logits, target, ignore_index=II):
    """Analytic fp64 CE + TVD with zero subgradient on p==q ties."""
    s = student_logits.double()
    t = teacher_logits.double()
    p = torch.softmax(s, dim=-1)
    q = torch.softmax(t, dim=-1)
    log_p = torch.log_softmax(s, dim=-1)
    ce = -log_p.gather(1, target.clamp_min(0).unsqueeze(1)).squeeze(1)
    tvd = 0.5 * (p - q).abs().sum(dim=-1)
    ignored = target == ignore_index
    ce = torch.where(ignored, torch.zeros_like(ce), ce)
    tvd = torch.where(ignored, torch.zeros_like(tvd), tvd)
    return ce, tvd, p, q


def ref_grad_student(student_logits, teacher_logits, target, grad_ce, grad_tvd, ignore_index=II):
    """Analytic d(ce,tvd)/d(student) with three-way sign on ties."""
    s = student_logits.double()
    t = teacher_logits.double()
    p = torch.softmax(s, dim=-1)
    q = torch.softmax(t, dim=-1)
    sign = torch.where(p > q, 1.0, torch.where(p < q, -1.0, 0.0))
    sigma = (p * sign).sum(dim=-1, keepdim=True)
    g = grad_ce.double().unsqueeze(1) * p + grad_tvd.double().unsqueeze(1) * 0.5 * p * (sign - sigma)
    one_hot = torch.zeros_like(p)
    valid = target != ignore_index
    idx = target.clamp_min(0)
    one_hot.scatter_(1, idx.unsqueeze(1), 1.0)
    g = g - grad_ce.double().unsqueeze(1) * one_hot
    g = torch.where(valid.unsqueeze(1), g, torch.zeros_like(g))
    return g


def make_case(BT, V, dtype, *, seed=SEED, ignore_frac=0.0, scale=1.0, peaked=False):
    g = torch.Generator(device=DEV).manual_seed(seed)
    student = torch.randn(BT, V, device=DEV, dtype=torch.float64, generator=g)
    teacher = torch.randn(BT, V, device=DEV, dtype=torch.float64, generator=g)
    if peaked:
        student = student * 4.0
        teacher = teacher * 2.0
    student = (student * scale).to(dtype)
    teacher = (teacher * scale).to(dtype)
    target = torch.randint(0, V, (BT,), device=DEV, generator=g)
    if ignore_frac > 0:
        drop = torch.rand(BT, device=DEV, generator=g) < ignore_frac
        target = target.clone()
        target[drop] = II
    return student, teacher, target


def leaf(t, grad=True):
    return t.detach().clone().requires_grad_(grad)


def run_liger(student, teacher, target, ignore_index=II, grad_ce=None, grad_tvd=None,
              teacher_grad=False, retain_graph=False):
    s = leaf(student)
    t = leaf(teacher, grad=teacher_grad)
    ce, tvd = LigerFusedCETVDFunction.apply(s, t, target, ignore_index)
    if grad_ce is None:
        grad_ce = torch.ones_like(ce)
    if grad_tvd is None:
        grad_tvd = torch.ones_like(tvd)
    (ce * grad_ce + tvd * grad_tvd).sum().backward(retain_graph=retain_graph)
    return ce.detach(), tvd.detach(), s.grad, t.grad


def run_eager(student, teacher, target, ignore_index=II, grad_ce=None, grad_tvd=None):
    s = leaf(student)
    t = leaf(teacher, grad=False)
    ce, tvd = eager_ce_tvd(s, t, target, ignore_index)
    if grad_ce is None:
        grad_ce = torch.ones_like(ce)
    if grad_tvd is None:
        grad_tvd = torch.ones_like(tvd)
    (ce * grad_ce + tvd * grad_tvd).sum().backward()
    return ce.detach(), tvd.detach(), s.grad, None


def run_sep_liger_ce(student, teacher, target, ignore_index=II, grad_ce=None, grad_tvd=None):
    """Separate Liger CE (none) + eager softmax TVD — two ops, two (BT,V) tiles.

    Liger CE overwrites the logits buffer with dlogits during forward, so TVD
    must run on the live student leaf *before* CE, and CE gets a clone.
    """
    s = leaf(student)
    t = teacher.detach()
    p = torch.softmax(s.float(), dim=-1)
    q = torch.softmax(t.float(), dim=-1)
    tvd = 0.5 * (p - q).abs().sum(dim=-1)
    ignored = target == ignore_index
    tvd = torch.where(ignored, torch.zeros_like(tvd), tvd)
    s_ce = s.detach().clone().requires_grad_(True)
    ce, _, _, _ = LigerCrossEntropyFunction.apply(
        s_ce, target, None, ignore_index, 0.0, 0.0, "none"
    )
    if grad_ce is None:
        grad_ce = torch.ones_like(ce)
    if grad_tvd is None:
        grad_tvd = torch.ones_like(tvd)
    (ce.float() * grad_ce + tvd * grad_tvd).sum().backward()
    grad = torch.zeros_like(s)
    if s.grad is not None:
        grad = grad + s.grad
    if s_ce.grad is not None:
        grad = grad + s_ce.grad
    return ce.detach(), tvd.detach(), grad, None


# ---------------------------------------------------------------- 1. numerics
def sec_numerics():
    rows, data = [], {}
    for label, BT, V in NUM_SHAPES:
        for dname, dtype in DTYPES.items():
            student, teacher, target = make_case(BT, V, dtype, ignore_frac=0.25, peaked=True)
            g = torch.Generator(device=DEV).manual_seed(SEED + 7)
            grad_ce = torch.randn(BT, device=DEV, dtype=torch.float32, generator=g)
            grad_tvd = torch.randn(BT, device=DEV, dtype=torch.float32, generator=g)

            ce_ref, tvd_ref, _, _ = ref_fp64(student, teacher, target)
            g_ref = ref_grad_student(student, teacher, target, grad_ce, grad_tvd)
            floor_ce = rel(ce_ref.to(dtype), ce_ref)
            floor_tvd = rel(tvd_ref.to(dtype), tvd_ref)
            floor_g = rel(g_ref.to(dtype), g_ref)

            key = f"{label}/{dname}"
            entry = {
                "BT": BT, "V": V, "dtype": dname,
                "ce_floor": floor_ce, "tvd_floor": floor_tvd, "grad_floor": floor_g,
                "ref_ce_mean": float(ce_ref.mean()), "ref_tvd_mean": float(tvd_ref.mean()),
            }
            for vname, fn in [
                ("liger", run_liger),
                ("eager", run_eager),
                ("sep_liger_ce", run_sep_liger_ce),
            ]:
                try:
                    ce, tvd, gs, _ = fn(student, teacher, target, grad_ce=grad_ce, grad_tvd=grad_tvd)
                    cell = {
                        "ce_rel": rel(ce, ce_ref),
                        "tvd_rel": rel(tvd, tvd_ref),
                        "grad_rel": rel(gs, g_ref),
                        "ce_dtype": str(ce.dtype).replace("torch.", ""),
                        "tvd_dtype": str(tvd.dtype).replace("torch.", ""),
                    }
                except Exception as exc:
                    cell = {"error": err_text(exc)}
                entry[vname] = cell
                rows.append([
                    label, dname, vname,
                    cell.get("ce_rel"), cell.get("tvd_rel"), cell.get("grad_rel"),
                    floor_g, cell.get("ce_dtype"), cell.get("error"),
                ])
            data[key] = entry
            cleanup()
    return {
        "rows": data,
        "md": table(
            ["shape", "dtype", "variant", "ce_rel", "tvd_rel", "grad_rel", "grad_floor", "ce_dtype", "err"],
            rows,
        ),
    }


# ---------------------------------------------------------------- 2. streaming
def sec_streaming():
    plans = {lab: tile_plan(V) for lab, _, V in STREAM_SHAPES}
    rows, data = [], {}
    for label, BT, V in STREAM_SHAPES:
        student, teacher, target = make_case(BT, V, torch.bfloat16, seed=SEED + 3)
        ce_ref, tvd_ref, _, _ = ref_fp64(student, teacher, target)
        g_ref = ref_grad_student(
            student, teacher, target,
            torch.ones(BT, device=DEV), torch.ones(BT, device=DEV),
        )
        try:
            ce, tvd, gs, _ = run_liger(student, teacher, target)
            cell = {
                "ce_rel": rel(ce, ce_ref),
                "tvd_rel": rel(tvd, tvd_ref),
                "grad_rel": rel(gs, g_ref),
                "plan": plans[label],
            }
        except Exception as exc:
            cell = {"error": err_text(exc), "plan": plans[label]}
        data[label] = cell
        rows.append([
            label, V, plans[label]["BLOCK_SIZE"], plans[label]["num_tiles"],
            cell.get("ce_rel"), cell.get("tvd_rel"), cell.get("grad_rel"), cell.get("error"),
        ])
        cleanup()
    return {
        "plans": plans,
        "rows": data,
        "md": table(
            ["shape", "V", "BLOCK", "tiles", "ce_rel", "tvd_rel", "grad_rel", "err"],
            rows,
        ),
    }


# ---------------------------------------------------------------- 3. memory / latency
def measure_variant(fn, student, teacher, target, repeats=3):
    """Return median fwd+bwd ms, held-after-forward MiB, peak extra MiB."""
    # warmup
    try:
        fn(student, teacher, target)
    except torch.cuda.OutOfMemoryError:
        cleanup()
        return {"error": "OOM", "ms": None, "held_mib": None, "peak_mib": None}
    except Exception as exc:
        cleanup()
        return {"error": err_text(exc), "ms": None, "held_mib": None, "peak_mib": None}
    cleanup()

    # held after forward only (same graph the variant uses)
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    s = leaf(student)
    t = leaf(teacher, grad=False)
    held = peak = None
    try:
        if fn is run_liger:
            ce, tvd = LigerFusedCETVDFunction.apply(s, t, target, II)
        elif fn is run_sep_liger_ce:
            # Mirror run_sep_liger_ce: TVD on live logits, CE on a clone (CE mutates).
            p = torch.softmax(s.float(), dim=-1)
            q = torch.softmax(t.float(), dim=-1)
            tvd = 0.5 * (p - q).abs().sum(dim=-1)
            tvd = torch.where(target == II, torch.zeros_like(tvd), tvd)
            s_ce = s.detach().clone().requires_grad_(True)
            ce, _, _, _ = LigerCrossEntropyFunction.apply(s_ce, target, None, II, 0.0, 0.0, "none")
        else:
            # eager and compiled_eager share the same math; compile wraps the call
            if fn is compiled_eager:
                @torch.compile
                def _fwd(ss, tt, yy):
                    return eager_ce_tvd(ss, tt, yy, II)
                ce, tvd = _fwd(s, t, target)
            else:
                ce, tvd = eager_ce_tvd(s, t, target)
        held = (torch.cuda.memory_allocated() - base) / 2**20
        (ce.float().sum() + tvd.float().sum()).backward()
        peak = (torch.cuda.max_memory_allocated() - base) / 2**20
    except torch.cuda.OutOfMemoryError:
        cleanup()
        return {"error": "OOM", "ms": None, "held_mib": None, "peak_mib": None}
    finally:
        del s, t
        cleanup()

    times = []
    for _ in range(repeats):
        cleanup()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            fn(student, teacher, target)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
        except torch.cuda.OutOfMemoryError:
            cleanup()
            return {"error": "OOM", "ms": None, "held_mib": held, "peak_mib": peak}
    times.sort()
    return {
        "ms": times[len(times) // 2],
        "held_mib": round(held, 1),
        "peak_mib": round(peak, 1),
        "times_ms": [round(x, 2) for x in times],
    }


def compiled_eager(student, teacher, target, ignore_index=II, grad_ce=None, grad_tvd=None):
    s = leaf(student)
    t = leaf(teacher, grad=False)

    @torch.compile
    def _fwd(ss, tt, yy):
        return eager_ce_tvd(ss, tt, yy, ignore_index)

    ce, tvd = _fwd(s, t, target)
    if grad_ce is None:
        grad_ce = torch.ones_like(ce)
    if grad_tvd is None:
        grad_tvd = torch.ones_like(tvd)
    (ce * grad_ce + tvd * grad_tvd).sum().backward()
    return ce.detach(), tvd.detach(), s.grad, None


def sec_perf():
    rows, data = [], {}
    variants = [
        ("liger", run_liger),
        ("eager", run_eager),
        ("sep_liger_ce", run_sep_liger_ce),
    ]
    for vlab, V in PERF_VOCABS:
        for BT in PERF_BTS:
            # skip huge cells that are known launch-heavy on 8 GB
            if V >= 128000 and BT > 256:
                continue
            student, teacher, target = make_case(BT, V, torch.bfloat16, seed=SEED + 5)
            input_mib = 2 * BT * V * 2 / 2**20  # student + teacher bf16
            key = f"{vlab}/BT{BT}"
            entry = {"BT": BT, "V": V, "input_mib": round(input_mib, 1), "plan": tile_plan(V)}
            for name, fn in variants:
                cell = measure_variant(fn, student, teacher, target)
                entry[name] = cell
                rows.append([
                    vlab, BT, name,
                    cell.get("ms"), cell.get("held_mib"), cell.get("peak_mib"),
                    input_mib, cell.get("error"),
                ])
                cleanup()
            if (V, BT) in COMPILE_CELLS:
                try:
                    # warmup compile
                    compiled_eager(student, teacher, target)
                    cleanup()
                    cell = measure_variant(compiled_eager, student, teacher, target, repeats=2)
                except Exception as exc:
                    cell = {"error": err_text(exc), "ms": None, "held_mib": None, "peak_mib": None}
                entry["compile"] = cell
                rows.append([
                    vlab, BT, "compile",
                    cell.get("ms"), cell.get("held_mib"), cell.get("peak_mib"),
                    input_mib, cell.get("error"),
                ])
                cleanup()
            data[key] = entry
    return {
        "rows": data,
        "md": table(
            ["vocab", "BT", "variant", "ms", "held_MiB", "peak_MiB", "input_MiB", "err"],
            rows,
        ),
    }


# ---------------------------------------------------------------- 4. edges
def sec_edges():
    out = {}

    # ignore_index partial + all
    student, teacher, target = make_case(32, 4096, torch.bfloat16, ignore_frac=0.5, seed=SEED + 9)
    ce, tvd, gs, _ = run_liger(student, teacher, target)
    ignored = target == II
    out["ignore_partial"] = {
        "n_ignored": int(ignored.sum()),
        "ignored_ce_abs_max": float(ce[ignored].abs().max()),
        "ignored_tvd_abs_max": float(tvd[ignored].abs().max()),
        "ignored_grad_abs_max": float(gs[ignored].abs().max()),
        "kept_grad_abs_max": float(gs[~ignored].abs().max()),
    }
    cleanup()

    all_ign = torch.full((32,), II, device=DEV, dtype=torch.long)
    ce, tvd, gs, _ = run_liger(student, teacher, all_ign)
    out["ignore_all"] = {
        "ce_abs_max": float(ce.abs().max()),
        "tvd_abs_max": float(tvd.abs().max()),
        "grad_abs_max": float(gs.abs().max()),
    }
    cleanup()

    # self-distillation: TVD and its grad vanish
    g = torch.Generator(device=DEV).manual_seed(SEED + 11)
    logits = torch.randn(16, 2048, device=DEV, dtype=torch.float32, generator=g)
    target = torch.randint(0, 2048, (16,), device=DEV, generator=g)
    s = leaf(logits)
    ce, tvd = LigerFusedCETVDFunction.apply(s, logits.detach().clone(), target, II)
    tvd.sum().backward()
    out["self_distill"] = {
        "tvd_abs_max": float(tvd.detach().abs().max()),
        "grad_abs_max": float(s.grad.abs().max()),
        "ce_finite": bool(torch.isfinite(ce).all()),
    }
    cleanup()

    # constructed exact ties (0 / -1e4 logits) like upstream unit test
    BT, V = 4, 256
    student = torch.where(torch.rand(BT, V, device=DEV) < 0.5, 0.0, -1e4)
    student[:, 0], student[:, 1] = 0.0, -1e4
    teacher = student.clone()
    teacher[:, [0, 1]] = teacher[:, [1, 0]]
    target = torch.randint(0, V, (BT,), device=DEV)
    p = torch.softmax(student, -1)
    q = torch.softmax(teacher, -1)
    n_ties = int((p == q).sum())
    ce_e, tvd_e, gs_e, _ = run_eager(student, teacher, target)
    ce_l, tvd_l, gs_l, _ = run_liger(student, teacher, target)
    out["constructed_ties"] = {
        "n_ties": n_ties,
        "tvd_rel": rel(tvd_l, tvd_e),
        "grad_rel": rel(gs_l, gs_e),
    }
    cleanup()

    # teacher receives no gradient even when requires_grad=True
    s = leaf(student)
    t = leaf(teacher, grad=True)
    ce, tvd = LigerFusedCETVDFunction.apply(s, t, target, II)
    (ce.sum() + tvd.sum()).backward()
    out["teacher_no_grad"] = {
        "student_grad_is_none": s.grad is None,
        "teacher_grad_is_none": t.grad is None,
        "student_grad_abs_max": float(s.grad.abs().max()) if s.grad is not None else None,
    }
    cleanup()

    # -inf / NaN rows
    student, teacher, target = make_case(8, 4096, torch.float32, seed=SEED + 13)
    student = student.clone()
    teacher = teacher.clone()
    student[0, :100] = float("-inf")
    teacher[1, :] = float("-inf")
    student[2, 0] = float("nan")
    try:
        ce, tvd, gs, _ = run_liger(student, teacher, target)
        out["nonfinite"] = {
            "ce_nan_rows": int(torch.isnan(ce).sum()),
            "tvd_nan_rows": int(torch.isnan(tvd).sum()),
            "grad_nan_rows": int(torch.isnan(gs).any(dim=-1).sum()),
            "ce_has_inf": bool(torch.isinf(ce).any()),
            "tvd_has_inf": bool(torch.isinf(tvd).any()),
        }
    except Exception as exc:
        out["nonfinite"] = {"error": err_text(exc)}
    cleanup()

    # retain_graph + scaled second backward (saved state is O(BT); grads are recomputed)
    student, teacher, target = make_case(16, 4096, torch.float32, seed=SEED + 15)
    s = leaf(student)
    ce, tvd = LigerFusedCETVDFunction.apply(s, teacher.detach(), target, II)
    (ce.sum() + tvd.sum()).backward(retain_graph=True)
    g1 = s.grad.detach().clone()
    s.grad = None
    (3.0 * (ce.sum() + tvd.sum())).backward()
    g3 = s.grad.detach().clone()
    out["retain_graph_scaled"] = {
        "g3_vs_3g1_rel": rel(g3, 3.0 * g1),
        "g3_vs_g1_rel": rel(g3, g1),
        "note": "recompute path; should be exact 3x unlike in-place fused linear losses",
    }
    cleanup()

    # Module wrapper
    student, teacher, target = make_case(8, 2048, torch.bfloat16, seed=SEED + 17)
    mod = LigerFusedCETVDLoss(ignore_index=II)
    s = leaf(student)
    ce_m, tvd_m = mod(s, teacher.detach(), target)
    ce_f, tvd_f = LigerFusedCETVDFunction.apply(s.detach().requires_grad_(True), teacher.detach(), target, II)
    out["module_wrapper"] = {
        "ce_rel": rel(ce_m, ce_f),
        "tvd_rel": rel(tvd_m, tvd_f),
    }
    cleanup()

    # shape validation
    BT, V = 4, 128
    student = torch.randn(BT, V, device=DEV)
    target = torch.randint(0, V, (BT,), device=DEV)
    shape_errs = {}
    try:
        LigerFusedCETVDFunction.apply(student, torch.randn(BT, V * 2, device=DEV), target)
        shape_errs["mismatch_V"] = "no_raise"
    except Exception as exc:
        shape_errs["mismatch_V"] = err_text(exc)
    try:
        LigerFusedCETVDFunction.apply(student.view(1, BT, V), torch.randn(1, BT, V, device=DEV), target)
        shape_errs["not_2d"] = "no_raise"
    except Exception as exc:
        shape_errs["not_2d"] = err_text(exc)
    try:
        LigerFusedCETVDFunction.apply(student, torch.randn(BT, V, device=DEV), target[:-1])
        shape_errs["bad_target"] = "no_raise"
    except Exception as exc:
        shape_errs["bad_target"] = err_text(exc)
    out["shape_validation"] = shape_errs

    # loss always float32
    student, teacher, target = make_case(8, 2048, torch.bfloat16, seed=SEED + 19)
    ce, tvd, _, _ = run_liger(student, teacher, target)
    out["loss_dtype"] = {
        "ce": str(ce.dtype).replace("torch.", ""),
        "tvd": str(tvd.dtype).replace("torch.", ""),
    }
    cleanup()

    return out


def edges_md(edges):
    lines = []
    ip = edges["ignore_partial"]
    lines.append(
        f"- ignore partial ({ip['n_ignored']} rows): ignored ce/tvd/grad abs max = "
        f"{fmt(ip['ignored_ce_abs_max'])} / {fmt(ip['ignored_tvd_abs_max'])} / "
        f"{fmt(ip['ignored_grad_abs_max'])}; kept grad abs max = {fmt(ip['kept_grad_abs_max'])}"
    )
    ia = edges["ignore_all"]
    lines.append(
        f"- ignore all: ce/tvd/grad abs max = {fmt(ia['ce_abs_max'])} / "
        f"{fmt(ia['tvd_abs_max'])} / {fmt(ia['grad_abs_max'])}"
    )
    sd = edges["self_distill"]
    lines.append(
        f"- self-distill: tvd abs max = {fmt(sd['tvd_abs_max'])}, "
        f"grad abs max = {fmt(sd['grad_abs_max'])}"
    )
    ct = edges["constructed_ties"]
    lines.append(
        f"- constructed ties (n={ct['n_ties']}): tvd_rel={fmt(ct['tvd_rel'])}, "
        f"grad_rel={fmt(ct['grad_rel'])}"
    )
    tg = edges["teacher_no_grad"]
    lines.append(
        f"- teacher requires_grad=True → teacher.grad is None = {tg['teacher_grad_is_none']}"
    )
    nf = edges["nonfinite"]
    if "error" in nf:
        lines.append(f"- nonfinite: {nf['error']}")
    else:
        lines.append(
            f"- nonfinite rows: ce_nan={nf['ce_nan_rows']}, tvd_nan={nf['tvd_nan_rows']}, "
            f"grad_nan_rows={nf['grad_nan_rows']}"
        )
    rg = edges["retain_graph_scaled"]
    lines.append(
        f"- retain_graph + 3x second backward: g3 vs 3·g1 rel = {fmt(rg['g3_vs_3g1_rel'])}"
    )
    mw = edges["module_wrapper"]
    lines.append(
        f"- LigerFusedCETVDLoss module vs Function: ce_rel={fmt(mw['ce_rel'])}, "
        f"tvd_rel={fmt(mw['tvd_rel'])}"
    )
    lines.append(f"- loss dtype: ce={edges['loss_dtype']['ce']}, tvd={edges['loss_dtype']['tvd']}")
    for k, v in edges["shape_validation"].items():
        lines.append(f"- shape {k}: {v}")
    return "\n".join(lines)


# ---------------------------------------------------------------- main
def main():
    cleanup()
    results = {
        "experiment": "0045-liger-fused-ce-tvd",
        "date": time.strftime("%Y-%m-%d"),
        "gpu": GPU,
        "upstream_commit": upstream_commit(),
        "seed": SEED,
        "MAX_FUSED_SIZE": MAX_FUSED_SIZE,
        "torch": torch.__version__,
        "triton": getattr(triton, "__version__", "unknown"),
    }

    print("== numerics ==")
    results["numerics"] = sec_numerics()
    print(results["numerics"]["md"])

    print("\n== streaming ==")
    results["streaming"] = sec_streaming()
    print(results["streaming"]["md"])

    print("\n== perf ==")
    results["perf"] = sec_perf()
    print(results["perf"]["md"])

    print("\n== edges ==")
    results["edges"] = sec_edges()
    print(edges_md(results["edges"]))

    results["peak_memory_mib"] = max(_PEAK_MIB, gpu_guard.peak_memory_mib())

    # summary bullets for results.md
    num = results["numerics"]["rows"]
    bf16_key = "V32k/bf16"
    liger_bf16 = num.get(bf16_key, {}).get("liger", {})
    stream = results["streaming"]["rows"]
    perf = results["perf"]["rows"]
    qwen64 = perf.get("Qwen3 152k/BT64", {})
    llama64 = perf.get("Llama-3 128k/BT64", {})
    v32_256 = perf.get("32k/BT256", {})

    summary = []
    summary.append(
        f"- bf16 @ V32k: liger ce/tvd/grad rel = "
        f"{fmt(liger_bf16.get('ce_rel'))} / {fmt(liger_bf16.get('tvd_rel'))} / "
        f"{fmt(liger_bf16.get('grad_rel'))} (grad floor {fmt(num.get(bf16_key, {}).get('grad_floor'))})"
    )
    for lab in ["Llama-3 128k", "Qwen3 152k"]:
        cell = stream.get(lab, {})
        summary.append(
            f"- stream {lab}: {cell.get('plan', {}).get('num_tiles')} tiles, "
            f"ce/tvd/grad rel = {fmt(cell.get('ce_rel'))} / {fmt(cell.get('tvd_rel'))} / "
            f"{fmt(cell.get('grad_rel'))}"
        )
    for label, cell in [("32k/BT256", v32_256), ("Llama BT64", llama64), ("Qwen BT64", qwen64)]:
        if not cell:
            continue
        lig, eag = cell.get("liger", {}), cell.get("eager", {})
        summary.append(
            f"- perf {label}: liger {fmt(lig.get('ms'))} ms / held {fmt(lig.get('held_mib'))} MiB "
            f"vs eager {fmt(eag.get('ms'))} ms / held {fmt(eag.get('held_mib'))} MiB"
        )
    summary.append(edges_md(results["edges"]))
    results["summary_lines"] = summary

    md = []
    md.append("# 0045 — Liger fused CE + TVD results\n")
    md.append(f"- date: {results['date']}")
    md.append(f"- gpu: {GPU.get('name')} (torch {results['torch']}, triton {results['triton']})")
    md.append(f"- upstream: `{results['upstream_commit'][:12]}`")
    md.append(f"- MAX_FUSED_SIZE = {MAX_FUSED_SIZE} (tile, not row limit)")
    md.append(f"- peak allocated: {results['peak_memory_mib']} MiB\n")
    md.append("## Numerics\n")
    md.append(results["numerics"]["md"])
    md.append("\n## Streaming past one tile\n")
    md.append(results["streaming"]["md"])
    md.append("\n## Perf / memory (bf16)\n")
    md.append(results["perf"]["md"])
    md.append("\n## Edges\n")
    md.append(edges_md(results["edges"]))
    md.append("\n## Summary\n")
    md.append("\n".join(summary))
    md_text = "\n".join(md) + "\n"

    (HERE / "results.md").write_text(md_text, encoding="utf-8")
    (HERE / "results.json").write_text(
        json.dumps(scrub(results), indent=2, allow_nan=True), encoding="utf-8"
    )
    print(f"\nWrote {HERE / 'results.md'} and results.json")
    print(f"Peak memory {results['peak_memory_mib']} MiB")


if __name__ == "__main__":
    main()
