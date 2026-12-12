"""Liger-Kernel fused linear KL (`LigerFusedLinearKLDivFunction`).

Offline-distillation KL fused with the student LM head: the `(BT, V)` student
logits are never materialized for the whole batch. The forward walks BT in
chunks sized by `_CHUNK_MEM_CONST = 16` (independent of sm_89 vs Blackwell —
unlike fused linear JSD's C=1 on Ada), does a native-precision GEMM, then the
Triton `kl_loss_and_grad` primitive upcasts in registers, applies temperature
+ log-softmax, writes KL(target || P) and overwrites the logits buffer with
dL/dlogits. The teacher is given as an explicit probability tensor (no teacher
projection is fused), so the soft-label `(BT, V)` still has to live in HBM.

1. Numerics vs a chunked fp64 reference for fp32 / fp16 / bf16, temperature
   1 / 2, reductions batchmean / mean / sum, against separate fp32 LM head +
   `F.kl_div`, separate LM head + `LigerKLDivLoss` (0028), and a
   cast-after-matmul vs fp32-projection ablation.
2. Default C=16 chunk plan vs C=1 (fused-CE floor) / C=8 at Qwen3 / Llama
   shapes; dW accumulation error vs chunk count with `accum_dtype=None`
   (bf16 `addmm`) vs fp32.
3. Latency / held / peak memory vs chunk_mem_const and vs separate LM head +
   KL / torch.compile at Qwen3-0.6B and Llama-3.2-1B offline-distillation
   shapes — including the soft-label target footprint.
4. API edges: all-ignored labels, grad_output != 1 and retain_graph,
   reduction='none', temperature 0, non-contiguous target, zero-prob rows
   under eps, weight without grad, strided student input.

Liger-Kernel is imported unmodified from the submodule; chunk constants are
switched by patching module globals at runtime.
"""
import contextlib
import gc
import json
import math
import statistics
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
from liger_kernel.ops import fused_linear_kl_div as FLK  # noqa: E402
from liger_kernel.ops.fused_linear_kl_div import LigerFusedLinearKLDivFunction  # noqa: E402
from liger_kernel.ops.kl_div import LigerKLDivLossFunction  # noqa: E402

SEED = 0
DEV = "cuda"
II = -100
EPS = 1e-10
DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}

NUM_SHAPES = [
    # label, BT, H, V, regime, eps_perturb
    ("rand_V8192", 256, 256, 8192, "random", 0.0),
    ("near_V32003_odd", 255, 512, 32003, "near", 0.05),
]
NUM_TEMPS = [1.0, 2.0]
NUM_REDUCTIONS = ["batchmean", "mean", "sum"]

PERF_SHAPES = [
    # label, H, V
    ("Qwen3-0.6B", 1024, 151936),
    ("Llama3.2-1B", 2048, 128256),
]
PERF_BT = [1024, 4096]
PERF_CONSTS = [1, 2, 4, 8, 16]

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
    return float((a - b).norm() / b.norm().clamp_min(1e-300))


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


# ---------------------------------------------------------------- inputs
def make_case(BT, H, V, dtype, *, regime="random", eps=0.0, ignore_frac=0.25,
              logit_scale=3.0, seed=SEED, zero_target_frac=0.0):
    """Student hidden + head, soft-label target probs, optional ignore labels.

    regime="near": teacher soft labels come from the student's logits plus an
    eps-sized head perturbation (late offline distillation).
    """
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn(BT, H, device=DEV, dtype=dtype, generator=g)
    w = torch.randn(V, H, device=DEV, dtype=dtype, generator=g).mul_(logit_scale / H**0.5)
    if regime == "near":
        w_t = (w.float() + eps * torch.randn(V, H, device=DEV, generator=g) * (logit_scale / H**0.5))
        target = torch.softmax((x.float() @ w_t.t()) / 1.0, dim=-1).to(dtype)
    else:
        target = torch.randn(BT, V, device=DEV, dtype=dtype, generator=g).softmax(dim=-1)
    if zero_target_frac > 0:
        mask = torch.rand(BT, V, device=DEV, generator=g) < zero_target_frac
        target = target.masked_fill(mask, 0)
        target = target / target.sum(-1, keepdim=True).clamp_min(1e-12)
        target = target.to(dtype)
    labels = torch.randint(0, V, (BT,), device=DEV, generator=g)
    if ignore_frac > 0:
        drop = torch.rand(BT, device=DEV, generator=g) < ignore_frac
        labels[drop] = II
    return {"x": x, "w": w, "target": target, "labels": labels}


def leaf(t, grad=True):
    return t.detach().clone().requires_grad_(grad)


def n_non_ignore(labels, BT):
    if labels is None:
        return BT
    return int((labels != II).sum().item())


def reduce_scale(reduction, n, V):
    if n == 0:
        return 0.0
    if reduction == "batchmean":
        return 1.0 / n
    if reduction == "mean":
        return 1.0 / (n * V)
    return 1.0  # sum


def ref_fp64(case, T, reduction="batchmean", chunk=256, use_labels=True, eps=EPS):
    """Chunked fp64 reference matching the fused kernel's scale / ignore semantics."""
    x = case["x"].double()
    w = case["w"].double().requires_grad_(True)
    target = case["target"].double()
    labels = case["labels"] if use_labels else None
    BT, V = target.shape
    n = n_non_ignore(labels, BT)
    scale = reduce_scale(reduction, n, V)
    dx = torch.zeros_like(x)
    total = 0.0
    for s in range(0, BT, chunk):
        e = min(s + chunk, BT)
        xi = x[s:e].clone().requires_grad_(True)
        logits = xi @ w.t()
        log_p = torch.log_softmax(logits / T, dim=-1)
        q = target[s:e]
        # KL(q || p) = sum(q * (log(max(q, eps)) - log_p)); 0*log0 -> 0 via clamp
        per = (q * (torch.log(q.clamp_min(eps)) - log_p)).sum(-1)
        if labels is not None:
            per = per * (labels[s:e] != II).double()
        loss = per.sum() * scale
        if scale != 0.0:
            loss.backward()
            dx[s:e] = xi.grad
        total += float(loss.detach())
        del logits, log_p, per, loss, xi
    return total, dx, w.grad.detach() if w.grad is not None else torch.zeros_like(w)


# ---------------------------------------------------------------- variants
def run_liger(case, T, reduction="batchmean", *, accum_dtype=None, use_labels=True,
              grad_scale=None, eps=EPS):
    x, w = leaf(case["x"]), leaf(case["w"])
    labels = case["labels"] if use_labels else None
    loss = LigerFusedLinearKLDivFunction.apply(
        x, w, case["target"], labels, reduction, II, T, eps, accum_dtype)
    (loss * grad_scale if grad_scale is not None else loss).backward()
    return float(loss), x.grad, w.grad


def sep_kl_fp32(x, w, target, labels, T, reduction, n, V, eps=EPS):
    logits = (x @ w.t()).float()
    log_p = torch.log_softmax(logits / T, dim=-1)
    q = target.float()
    per = (q * (torch.log(q.clamp_min(eps)) - log_p)).sum(-1)
    if labels is not None:
        per = per * (labels != II).float()
    return per.sum() * reduce_scale(reduction, n, V)


def run_sep_fp32(case, T, reduction="batchmean", *, use_labels=True, fn=None):
    x, w = leaf(case["x"]), leaf(case["w"])
    labels = case["labels"] if use_labels else None
    BT, V = case["target"].shape
    n = n_non_ignore(labels, BT)
    loss = (fn or sep_kl_fp32)(x, w, case["target"], labels, T, reduction, n, V)
    loss.backward()
    return float(loss), x.grad, w.grad


def run_sep_f_kl_div(case, T, reduction="batchmean", *, use_labels=True):
    """Separate LM head + torch.nn.functional.kl_div on log_softmax / probs."""
    x, w = leaf(case["x"]), leaf(case["w"])
    labels = case["labels"] if use_labels else None
    BT, V = case["target"].shape
    n = n_non_ignore(labels, BT)
    logits = x @ w.t()
    log_p = torch.log_softmax(logits.float() / T, dim=-1)
    q = case["target"].float()
    # F.kl_div expects log-input; reduction=none then scale like the fused kernel
    per = F.kl_div(log_p, q, reduction="none", log_target=False).sum(-1)
    if labels is not None:
        per = per * (labels != II).float()
    loss = per.sum() * reduce_scale(reduction, n, V)
    loss.backward()
    return float(loss), x.grad, w.grad


def run_sep_liger_kl(case, T, reduction="batchmean", *, use_labels=True):
    x, w = leaf(case["x"]), leaf(case["w"])
    labels = case["labels"] if use_labels else None
    BT, V = case["target"].shape
    n = n_non_ignore(labels, BT)
    logits = x @ w.t()
    log_p = torch.log_softmax(logits.float() / T, dim=-1)
    q = case["target"].float()
    # LigerKLDivLoss has no ignore_index; apply mask outside when needed
    if labels is None and reduction in ("batchmean", "sum", "mean") and n == BT:
        loss = LigerKLDivLossFunction.apply(log_p, q, reduction, False, EPS)
    else:
        per = LigerKLDivLossFunction.apply(log_p, q, "none", False, EPS).sum(-1)
        if labels is not None:
            per = per * (labels != II).float()
        loss = per.sum() * reduce_scale(reduction, n, V)
    loss.backward()
    return float(loss), x.grad, w.grad


@contextlib.contextmanager
def chunk_const(c):
    old = FLK._CHUNK_MEM_CONST
    FLK._CHUNK_MEM_CONST = c
    try:
        yield
    finally:
        FLK._CHUNK_MEM_CONST = old


def chunk_plan(BT, H, V, c):
    inc = triton.cdiv(V, c * H)
    size = min(triton.next_power_of_2(triton.cdiv(BT, inc)), BT)
    return {
        "inc_factor": inc,
        "chunk_size": size,
        "num_chunks": triton.cdiv(BT, size),
        "chunk_logits_mib": size * V * 2 / 2**20,  # bf16 logits transient
        "target_mib": BT * V * 2 / 2**20,
    }


def errors(out, ref):
    loss, dx, dw = out
    rloss, rdx, rdw = ref
    return {"loss": loss, "loss_rel": scalar_rel(loss, rloss), "dx_rel": rel(dx, rdx), "dw_rel": rel(dw, rdw)}


def floors(ref, dtype):
    _, rdx, rdw = ref
    return {"dx_floor": rel(rdx.to(dtype), rdx), "dw_floor": rel(rdw.to(dtype), rdw)}


# ---------------------------------------------------------------- 1. numerics
def sec_numerics():
    rows, data = [], {}
    variants = [
        ("liger", lambda c, t, r: run_liger(c, t, r)),
        ("sep_fp32_eager", lambda c, t, r: run_sep_fp32(c, t, r)),
        ("sep_f_kl_div", lambda c, t, r: run_sep_f_kl_div(c, t, r)),
        ("sep_liger_kl", lambda c, t, r: run_sep_liger_kl(c, t, r)),
    ]
    for label, BT, H, V, regime, eps in NUM_SHAPES:
        for dname, dtype in DTYPES.items():
            case = make_case(BT, H, V, dtype, regime=regime, eps=eps)
            for T in NUM_TEMPS:
                for reduction in NUM_REDUCTIONS:
                    # mean is expensive and less common; skip mean on the near shape
                    if reduction == "mean" and regime == "near":
                        continue
                    ref = ref_fp64(case, T, reduction)
                    fl = floors(ref, dtype)
                    key = f"{label}/{dname}/T{T}/{reduction}"
                    entry = {"ref_loss": ref[0], **fl}
                    for vname, fn in variants:
                        try:
                            e = errors(fn(case, T, reduction), ref)
                        except Exception as exc:
                            e = {"error": err_text(exc)}
                        entry[vname] = e
                        rows.append((label, dname, T, reduction, vname,
                                     e.get("loss_rel", e.get("error")),
                                     e.get("dx_rel"), fl["dx_floor"],
                                     e.get("dw_rel"), fl["dw_floor"]))
                    data[key] = entry
                    cleanup()
            del case
            cleanup()
    return {"table": table(["shape", "dtype", "T", "reduction", "variant", "loss_rel",
                            "dX_rel", "dX_floor", "dW_rel", "dW_floor"], rows), "data": data}


# ---------------------------------------------------------------- 2. native GEMM vs fp32 projection (late distillation)
def run_fp32_proj_then_kl(case, T, reduction="batchmean"):
    """Project in fp32 then run the same KL — what fused JSD's out_dtype claims."""
    x, w = leaf(case["x"]), leaf(case["w"])
    labels = case["labels"]
    BT, V = case["target"].shape
    n = n_non_ignore(labels, BT)
    logits = (x.float() @ w.float().t())
    log_p = torch.log_softmax(logits / T, dim=-1)
    q = case["target"].float()
    per = (q * (torch.log(q.clamp_min(EPS)) - log_p)).sum(-1)
    per = per * (labels != II).float()
    loss = per.sum() * reduce_scale(reduction, n, V)
    loss.backward()
    return float(loss), x.grad, w.grad


def sec_projection():
    rows, data = [], {}
    BT, H, V = 512, 1024, 32000
    T, reduction = 1.0, "batchmean"
    regimes = [("random", 0.0), ("near", 0.3), ("near", 0.03), ("near", 0.003)]
    for dname in ("bf16", "fp16"):
        dtype = DTYPES[dname]
        for regime, eps in regimes:
            case = make_case(BT, H, V, dtype, regime=regime, eps=eps)
            ref = ref_fp64(case, T, reduction)
            fl = floors(ref, dtype)
            key = f"{dname}/{regime}/eps{eps}"
            entry = {"ref_loss": ref[0], **fl}
            variants = [
                ("liger_native_gemm", lambda: run_liger(case, T, reduction)),
                ("sep_cast_after_matmul", lambda: run_sep_fp32(case, T, reduction)),
                ("fp32_proj_then_kl", lambda: run_fp32_proj_then_kl(case, T, reduction)),
            ]
            for vname, fn in variants:
                try:
                    e = errors(fn(), ref)
                except Exception as exc:
                    e = {"error": err_text(exc)}
                entry[vname] = e
                rows.append((dname, regime, eps, ref[0], vname,
                             e.get("loss_rel", e.get("error")),
                             e.get("dx_rel"), fl["dx_floor"],
                             e.get("dw_rel"), fl["dw_floor"]))
            data[key] = entry
            del case
            cleanup()
    return {"table": table(["dtype", "regime", "eps", "ref_loss", "variant", "loss_rel",
                            "dX_rel", "dX_floor", "dW_rel", "dW_floor"], rows), "data": data}


# ---------------------------------------------------------------- 3. chunk plan + dW accumulation
def sec_chunks():
    plan_rows, plan = [], {}
    for label, H, V in PERF_SHAPES + [("V32000-H4096", 4096, 32000)]:
        for BT in (1024, 4096, 16384):
            for name, c in (("c=1 (FLCE floor)", 1), ("c=8", 8), ("c=16 (FLKL default)", 16)):
                p = chunk_plan(BT, H, V, c)
                plan[f"{label}/BT{BT}/{name}"] = p
                plan_rows.append((label, BT, name, p["inc_factor"], p["chunk_size"],
                                  p["num_chunks"], p["chunk_logits_mib"], p["target_mib"]))

    acc_rows, acc = [], {}
    BT, H, V = 4096, 1024, 32000
    T, reduction = 1.0, "batchmean"
    case = make_case(BT, H, V, torch.bfloat16, regime="random")
    ref = ref_fp64(case, T, reduction)
    fl = floors(ref, torch.bfloat16)
    for c in (1, 2, 4, 8, 16, 32):
        p = chunk_plan(BT, H, V, c)
        for adt_name, adt in (("None(bf16)", None), ("fp32", torch.float32)):
            try:
                with chunk_const(c):
                    e = errors(run_liger(case, T, reduction, accum_dtype=adt), ref)
            except Exception as exc:
                e = {"error": err_text(exc)}
            acc[f"c{c}/{adt_name}"] = {**p, **e}
            acc_rows.append((c, p["num_chunks"], adt_name,
                             e.get("loss_rel", e.get("error")), e.get("dx_rel"),
                             e.get("dw_rel"), fl["dw_floor"]))
            cleanup()
    del case
    cleanup()
    return {
        "plan_table": table(["shape", "BT", "plane", "inc_factor", "chunk_size", "num_chunks",
                             "chunk_bf16_logits_MiB", "target_bf16_MiB"], plan_rows),
        "acc_table": table(["const", "chunks", "accum_dtype", "loss_rel", "dX_rel", "dW_rel",
                            "dW_floor"], acc_rows),
        "data": {"plan": plan, "accum": acc, "accum_shape": {"BT": BT, "H": H, "V": V, **fl}},
    }


# ---------------------------------------------------------------- 4. perf / memory
def measure(fn_fwd, reps=3):
    torch.cuda.synchronize()
    cleanup()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    loss, leaves = fn_fwd()
    torch.cuda.synchronize()
    held = (torch.cuda.memory_allocated() - base) / 2**20
    loss.backward()
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - base) / 2**20
    value = float(loss)
    del loss, leaves
    times = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        loss, leaves = fn_fwd()
        loss.backward()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
        del loss, leaves
    return {"loss": value, "held_mib": held, "peak_extra_mib": peak, "ms": statistics.median(times)}


def sec_perf():
    rows, data = [], {}
    T, reduction = 1.0, "batchmean"
    sep_compiled = torch.compile(sep_kl_fp32, dynamic=False)
    for label, H, V in PERF_SHAPES:
        for BT in PERF_BT:
            cleanup()
            case = make_case(BT, H, V, torch.bfloat16, regime="random")
            labels = case["labels"]
            n = n_non_ignore(labels, BT)
            target_mib = case["target"].numel() * 2 / 2**20
            weight_mib = case["w"].numel() * 2 / 2**20
            entry = {"BT": BT, "H": H, "V": V, "target_mib": target_mib, "weight_mib": weight_mib}

            def liger_fwd():
                x, w = leaf(case["x"]), leaf(case["w"])
                return LigerFusedLinearKLDivFunction.apply(
                    x, w, case["target"], labels, reduction, II, T, EPS, None), (x, w)

            def sep_fwd(fn):
                def f():
                    x, w = leaf(case["x"]), leaf(case["w"])
                    return fn(x, w, case["target"], labels, T, reduction, n, V), (x, w)
                return f

            def sep_liger_fwd():
                x, w = leaf(case["x"]), leaf(case["w"])
                logits = x @ w.t()
                log_p = torch.log_softmax(logits.float() / T, dim=-1)
                q = case["target"].float()
                per = LigerKLDivLossFunction.apply(log_p, q, "none", False, EPS).sum(-1)
                per = per * (labels != II).float()
                return per.sum() * reduce_scale(reduction, n, V), (x, w)

            variants = []
            for c in PERF_CONSTS:
                name = f"liger_c{c}" + ("(default)" if c == 16 else "")
                variants.append((name, c, liger_fwd))
            variants += [
                ("sep_fp32_eager", None, sep_fwd(sep_kl_fp32)),
                ("sep_liger_kl", None, sep_liger_fwd),
            ]
            if BT == PERF_BT[0]:
                variants.append(("sep_fp32_compile", None, sep_fwd(sep_compiled)))

            ref_loss = None
            for vname, c, fn in variants:
                p = chunk_plan(BT, H, V, c) if c is not None else {}
                try:
                    ctx = chunk_const(c) if c is not None else contextlib.nullcontext()
                    with ctx:
                        if "compile" in vname:
                            loss, _ = fn()
                            loss.backward()
                            del loss
                        m = measure(fn)
                    if ref_loss is None:
                        ref_loss = m["loss"]
                    m["loss_rel_vs_first"] = scalar_rel(m["loss"], ref_loss)
                except torch.cuda.OutOfMemoryError as exc:
                    m = {"error": "OOM", "detail": err_text(exc)}
                except Exception as exc:
                    m = {"error": err_text(exc)}
                m.update({k: p[k] for k in ("num_chunks", "chunk_size")} if p else {})
                entry[vname] = m
                rows.append((label, BT, vname, p.get("num_chunks", "-"),
                             m.get("ms", m.get("error")), m.get("held_mib"),
                             m.get("peak_extra_mib"), m.get("loss_rel_vs_first")))
                cleanup()
            data[f"{label}/BT{BT}"] = entry
            del case
            cleanup()
    return {"table": table(["shape", "BT", "variant", "chunks", "fwd+bwd_ms", "held_MiB",
                            "peak_extra_MiB", "loss_rel"], rows), "data": data}


# ---------------------------------------------------------------- 5. edges
def sec_edges():
    rows, data = [], {}
    T, reduction = 1.0, "batchmean"
    BT, H, V = 128, 256, 4096
    base = make_case(BT, H, V, torch.float32)
    ref = ref_fp64(base, T, reduction)

    def add(name, info):
        data[name] = info
        rows.append((name, "; ".join(f"{k}={fmt(v)}" for k, v in info.items())))

    # all labels ignored
    case = dict(base, labels=torch.full((BT,), II, device=DEV))
    info = {}
    for vname, fn in (("liger", run_liger), ("sep_fp32", run_sep_fp32)):
        try:
            loss, dx, dw = fn(case, T, reduction)
            info[f"{vname}_loss"] = loss
            info[f"{vname}_dx_absmax"] = float(dx.abs().max()) if dx is not None else None
            info[f"{vname}_dw_absmax"] = float(dw.abs().max()) if dw is not None else None
        except Exception as exc:
            info[f"{vname}_error"] = err_text(exc)
    add("all_labels_ignored", info)

    # grad_output != 1 and retain_graph
    loss, dx, dw = run_liger(base, T, reduction, grad_scale=3.0)
    add("grad_output_3", {"dx_rel_vs_3ref": rel(dx, 3 * ref[1]), "dw_rel_vs_3ref": rel(dw, 3 * ref[2])})
    for scale in (1.0, 3.0):
        x, w = leaf(base["x"]), leaf(base["w"])
        out = LigerFusedLinearKLDivFunction.apply(
            x, w, base["target"], base["labels"], reduction, II, T, EPS, None)
        y = out * scale if scale != 1.0 else out
        y.backward(retain_graph=True)
        g1 = x.grad.clone()
        x.grad = None
        w.grad = None
        y.backward()
        g2 = x.grad.clone()
        add(f"retain_graph_twice_scale{scale}", {
            "first_vs_ref": rel(g1, scale * ref[1]),
            "second_vs_ref": rel(g2, scale * ref[1]),
            "second_over_first_norm": float(g2.norm() / g1.norm()),
        })
    x, w = leaf(base["x"]), leaf(base["w"])
    out = LigerFusedLinearKLDivFunction.apply(
        x, w, base["target"], base["labels"], reduction, II, T, EPS, None)
    (out * 2.0).backward(retain_graph=True)
    x.grad = None
    out.backward()
    add("scaled2_then_unit_backward", {
        "unit_grad_over_ref_norm": float(x.grad.norm() / ref[1].norm()),
    })
    x, w = leaf(base["x"]), leaf(base["w"])
    out = LigerFusedLinearKLDivFunction.apply(
        x, w, base["target"], base["labels"], reduction, II, T, EPS, None)
    (out * 1.0).backward(retain_graph=True)
    g_first = x.grad
    snapshot = g_first.clone()
    x.grad = None
    (out * 5.0).backward()
    add("first_grad_mutated_by_later_backward", {
        "first_grad_changed": not torch.equal(g_first, snapshot),
        "first_grad_over_ref_norm_after": float(g_first.norm() / ref[1].norm()),
    })

    # reduction='none' rejected; temperature 0
    try:
        LigerFusedLinearKLDivFunction.apply(
            leaf(base["x"]), leaf(base["w"]), base["target"], base["labels"],
            "none", II, T, EPS, None)
        add("reduction_none", {"result": "ran"})
    except Exception as exc:
        add("reduction_none", {"error": err_text(exc)})
    try:
        loss, dx, _ = run_liger(base, 0.0, reduction)
        add("temperature_0", {"loss": loss, "dx_finite_frac": float(torch.isfinite(dx).float().mean())})
    except Exception as exc:
        add("temperature_0", {"error": err_text(exc)})

    # non-contiguous target (transpose view of (V, BT))
    t_t = base["target"].t().contiguous().t()  # make non-contiguous via transpose dance
    assert not t_t.is_contiguous()
    case_nc = dict(base, target=t_t)
    try:
        e = errors(run_liger(case_nc, T, reduction), ref)
        add("noncontiguous_target", e)
    except Exception as exc:
        add("noncontiguous_target", {"error": err_text(exc)})

    # zero-prob targets under eps
    zcase = make_case(BT, H, V, torch.float32, zero_target_frac=0.3)
    zref = ref_fp64(zcase, T, reduction)
    try:
        add("zero_prob_targets", errors(run_liger(zcase, T, reduction), zref))
    except Exception as exc:
        add("zero_prob_targets", {"error": err_text(exc)})

    # weight without grad
    x = leaf(base["x"])
    w = leaf(base["w"], grad=False)
    out = LigerFusedLinearKLDivFunction.apply(
        x, w, base["target"], base["labels"], reduction, II, T, EPS, None)
    out.backward()
    add("weight_no_grad", {
        "w_grad_is_none": w.grad is None,
        "x_grad_rel": rel(x.grad, ref[1]),
        "loss_rel": scalar_rel(float(out), ref[0]),
    })

    # row-strided student input
    wide = torch.randn(BT, 2 * H, device=DEV)
    wide[:, :H] = base["x"]
    x = wide[:, :H].detach().requires_grad_(True)
    w = leaf(base["w"])
    out = LigerFusedLinearKLDivFunction.apply(
        x, w, base["target"], base["labels"], reduction, II, T, EPS, None)
    out.backward()
    add("row_strided_student_input", {
        "loss_rel": scalar_rel(float(out), ref[0]),
        "dx_rel": rel(x.grad, ref[1]),
        "dw_rel": rel(w.grad, ref[2]),
        "x_stride": str(x.stride()),
    })

    # no labels
    loss_nl, _, _ = run_liger(base, T, reduction, use_labels=False)
    nref = ref_fp64(base, T, reduction, use_labels=False)
    add("no_labels", {"loss_rel": scalar_rel(loss_nl, nref[0])})

    # temperature grad scale
    l1 = ref_fp64(base, 1.0, reduction)
    l2 = ref_fp64(base, 2.0, reduction)
    add("temperature_grad_scale", {
        "dx_norm_T2_over_T1": float(l2[1].norm() / l1[1].norm()),
        "loss_T2_over_T1": l2[0] / l1[0],
    })

    # 2-D labels
    try:
        run_liger(dict(base, labels=base["labels"].view(4, BT // 4)), T, reduction)
        add("labels_2d", {"result": "ran"})
    except Exception as exc:
        add("labels_2d", {"error": err_text(exc)})

    cleanup()
    return {"table": table(["case", "result"], rows), "data": data}


# ---------------------------------------------------------------- main
def main():
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    t0 = time.time()
    sections = {}
    md = [
        "# 0044 Liger fused linear KL results",
        "",
        f"- GPU: {GPU.get('name')} (torch {GPU.get('torch')}, cuda {GPU.get('cuda')}, triton {triton.__version__})",
        f"- Upstream Liger-Kernel: {upstream_commit()[:12]}",
        f"- Device capability: sm_{''.join(map(str, torch.cuda.get_device_capability()))}, "
        f"`_CHUNK_MEM_CONST` default = {FLK._CHUNK_MEM_CONST}, "
        f"`_ADDMM_SUPPORTS_OUT_DTYPE` = {FLK._ADDMM_SUPPORTS_OUT_DTYPE}",
        f"- Seed: {SEED}",
        "",
    ]

    print("== numerics ==", flush=True)
    sections["numerics"] = sec_numerics()
    md += ["## Numerics vs fp64 (rel L2 errors)", "", sections["numerics"]["table"], ""]

    print("== projection ==", flush=True)
    sections["projection"] = sec_projection()
    md += ["## Native-precision GEMM vs fp32 projection (BT 512, H 1024, V 32000)", "",
           sections["projection"]["table"], ""]

    print("== chunks ==", flush=True)
    sections["chunks"] = sec_chunks()
    md += ["## Chunk plan", "", sections["chunks"]["plan_table"], "",
           "## dW accumulation vs chunk count (bf16, BT 4096, H 1024, V 32000)", "",
           sections["chunks"]["acc_table"], ""]

    print("== edges ==", flush=True)
    sections["edges"] = sec_edges()
    md += ["## Edges / API", "", sections["edges"]["table"], ""]

    print("== perf ==", flush=True)
    sections["perf"] = sec_perf()
    md += ["## Latency / memory (bf16, T=1, batchmean, 25% ignored labels)", "",
           sections["perf"]["table"], ""]

    elapsed = time.time() - t0
    cleanup()
    payload = {
        "id": "0044",
        "slug": "liger-fused-linear-kl-div",
        "upstream_commit": upstream_commit(),
        "gpu": scrub(GPU),
        "seed": SEED,
        "elapsed_s": round(elapsed, 1),
        "peak_mib": _PEAK_MIB,
        "sections": scrub({k: v.get("data", v) for k, v in sections.items()}),
    }
    (HERE / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md += ["", f"Elapsed: {elapsed:.1f}s. Peak allocated observed: {_PEAK_MIB:.1f} MiB."]
    (HERE / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"done in {elapsed:.1f}s, peak {_PEAK_MIB:.1f} MiB", flush=True)


if __name__ == "__main__":
    main()
