"""Liger-Kernel fused linear JSD (`LigerFusedLinearJSDFunction`).

Distillation loss fused with the student LM head: the `(BT, V)` logits are
never materialized for the whole batch. The forward walks BT in chunks,
projects both heads into fp32 logits (`torch.mm(..., out_dtype=float32)` on
torch >= 2.8), runs the Triton JSD kernel per chunk and folds dX / dW into
`grad_input` / `grad_weight` right away; backward only rescales them.
The chunk count is `ceil(V / (chunk_mem_const * H))` with
`chunk_mem_const = 1` on everything below Blackwell (8 on sm_100, 16 on sm_103).

1. Numerics vs a chunked fp64 reference for fp32 / fp16 / bf16, beta in
   {0, 0.1, 0.5, 1}, temperature 1 / 2, against the chunked_loss variant
   (`LigerFusedLinearJSDLoss`, input-dtype logits), separate fp32 LM head +
   eager JSD and separate LM head + Liger JSD (0025).
2. `out_dtype=float32` projection vs the old cast-after-matmul path, as the
   teacher approaches the student (late distillation), plus autocast.
3. Chunk plan on sm_89 vs the Blackwell constants; dW accumulation error vs
   chunk count with `accum_dtype=None` (bf16 `addmm_`) vs fp32.
4. Latency / held / peak memory vs chunk_mem_const and vs separate LM head +
   JSD / torch.compile / chunked_loss at Qwen3 and Llama-3.2 distillation shapes.
5. API edges: all-ignored labels, grad_output != 1 and retain_graph, teacher
   grads, beta outside [0, 1], temperature 0, 2-D labels, strided input,
   mixed teacher/student dtypes.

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
from liger_kernel.chunked_loss import LigerFusedLinearJSDLoss  # noqa: E402
from liger_kernel.ops import fused_linear_jsd as FLJ  # noqa: E402
from liger_kernel.ops.fused_linear_jsd import LigerFusedLinearJSDFunction  # noqa: E402
from liger_kernel.ops.jsd import LigerJSDFunction  # noqa: E402

SEED = 0
DEV = "cuda"
II = -100
DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}

NUM_SHAPES = [
    # label, BT, H_s, H_t, V, regime, eps
    ("rand_V8192", 256, 256, 384, 8192, "random", 0.0),
    ("near_V32003_odd", 255, 512, 512, 32003, "near", 0.05),
]
NUM_BT = [(0.5, 1.0), (0.0, 1.0), (1.0, 1.0), (0.1, 2.0)]

PERF_SHAPES = [
    # label, H_s, H_t, V
    ("Qwen3-0.6B<-1.7B", 1024, 2048, 151936),
    ("Llama3.2-1B<-3B", 2048, 3072, 128256),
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
    den = b.norm().clamp_min(1e-300)
    return float((a - b).norm() / den)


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
def make_case(BT, Hs, Ht, V, dtype, *, regime="random", eps=0.0, ignore_frac=0.25,
              logit_scale=3.0, seed=SEED):
    """Student/teacher hidden states and heads with logits of std ~logit_scale.

    regime="near": the teacher shares the student's hidden state and its head is
    the student head plus an eps-sized perturbation (late distillation).
    """
    g = torch.Generator(device=DEV).manual_seed(seed)
    xs = torch.randn(BT, Hs, device=DEV, dtype=dtype, generator=g)
    ws = torch.randn(V, Hs, device=DEV, dtype=dtype, generator=g).mul_(logit_scale / Hs**0.5)
    if regime == "near":
        assert Hs == Ht
        xt = xs.clone()
        wt = (ws.float() + eps * torch.randn(V, Hs, device=DEV, generator=g) * (logit_scale / Hs**0.5)).to(dtype)
    else:
        xt = torch.randn(BT, Ht, device=DEV, dtype=dtype, generator=g)
        wt = torch.randn(V, Ht, device=DEV, dtype=dtype, generator=g).mul_(logit_scale / Ht**0.5)
    labels = torch.randint(0, V, (BT,), device=DEV, generator=g)
    if ignore_frac > 0:
        drop = torch.rand(BT, device=DEV, generator=g) < ignore_frac
        labels[drop] = II
    return {"xs": xs, "ws": ws, "xt": xt, "wt": wt, "labels": labels}


def jsd_terms(ls, lt, beta):
    """Per-element generalized JSD on log-probs (student ls, teacher lt)."""
    if beta == 0.0:
        return lt.exp() * (lt - ls)
    if beta == 1.0:
        return ls.exp() * (ls - lt)
    log_m = torch.logsumexp(torch.stack([ls + math.log(1 - beta), lt + math.log(beta)]), dim=0)
    return beta * lt.exp() * (lt - log_m) + (1 - beta) * ls.exp() * (ls - log_m)


def ref_fp64(case, beta, T, chunk=256, use_labels=True):
    """Chunked fp64 reference: loss, dX, dW (student) with the Liger normalization."""
    xs = case["xs"].double()
    ws = case["ws"].double().requires_grad_(True)
    xt = case["xt"].double()
    wt = case["wt"].double()
    labels = case["labels"] if use_labels else None
    BT = xs.shape[0]
    n = int((labels != II).sum()) if labels is not None else BT
    dx = torch.zeros_like(xs)
    total = 0.0
    for s in range(0, BT, chunk):
        e = min(s + chunk, BT)
        x = xs[s:e].clone().requires_grad_(True)
        ls = torch.log_softmax(x @ ws.t() / T, dim=-1)
        with torch.no_grad():
            lt = torch.log_softmax(xt[s:e] @ wt.t() / T, dim=-1)
        per = jsd_terms(ls, lt, beta).sum(-1)
        if labels is not None:
            per = per * (labels[s:e] != II).double()
        loss = per.sum() / n
        loss.backward()
        dx[s:e] = x.grad
        total += float(loss.detach())
        del ls, lt, per, loss, x
    return total, dx, ws.grad.detach()


# ---------------------------------------------------------------- variants
def leaf(t, grad=True):
    return t.detach().clone().requires_grad_(grad)


def run_liger(case, beta, T, *, accum_dtype=None, use_labels=True, grad_scale=None):
    xs, ws = leaf(case["xs"]), leaf(case["ws"])
    labels = case["labels"] if use_labels else None
    loss = LigerFusedLinearJSDFunction.apply(xs, ws, case["xt"], case["wt"], labels, beta, II, T,
                                             accum_dtype, None, None)
    (loss * grad_scale if grad_scale is not None else loss).backward()
    return float(loss), xs.grad, ws.grad


def run_chunked(case, beta, T, *, compiled=False, chunk_size=1024, use_labels=True):
    xs, ws = leaf(case["xs"]), leaf(case["ws"])
    labels = case["labels"] if use_labels else torch.zeros(xs.shape[0], dtype=torch.long, device=DEV)
    mod = LigerFusedLinearJSDLoss(weight_hard_loss=0.0, weight_soft_loss=1.0, beta=beta,
                                  ignore_index=II, temperature=T, compiled=compiled, chunk_size=chunk_size)
    loss = mod(xs, ws, case["xt"], case["wt"], labels)
    loss.backward()
    return float(loss), xs.grad, ws.grad


def sep_loss_fp32(xs, ws, xt, wt, labels, beta, T, n):
    ls = torch.log_softmax((xs @ ws.t()).float() / T, dim=-1)
    with torch.no_grad():
        lt = torch.log_softmax((xt @ wt.t()).float() / T, dim=-1)
    per = jsd_terms(ls, lt, beta).sum(-1)
    if labels is not None:
        per = per * (labels != II).float()
    return per.sum() / n


def run_sep_fp32(case, beta, T, *, use_labels=True, fn=None):
    xs, ws = leaf(case["xs"]), leaf(case["ws"])
    labels = case["labels"] if use_labels else None
    n = int((labels != II).sum()) if labels is not None else xs.shape[0]
    loss = (fn or sep_loss_fp32)(xs, ws, case["xt"], case["wt"], labels, beta, T, n)
    loss.backward()
    return float(loss), xs.grad, ws.grad


def run_sep_liger_jsd(case, beta, T, *, use_labels=True):
    xs, ws = leaf(case["xs"]), leaf(case["ws"])
    labels = case["labels"] if use_labels else None
    ls = torch.log_softmax((xs @ ws.t()).float() / T, dim=-1)
    with torch.no_grad():
        lt = torch.log_softmax((case["xt"] @ case["wt"].t()).float() / T, dim=-1)
    loss = LigerJSDFunction.apply(ls, lt, labels, beta, II)
    del ls, lt
    loss.backward()
    return float(loss), xs.grad, ws.grad


@contextlib.contextmanager
def chunk_const(c):
    """Force chunk_mem_const = c by impersonating sm_100 and setting its constant."""
    old_cap, old_const = FLJ._max_capability, FLJ._CHUNK_MEM_CONST_B200
    FLJ._max_capability = lambda device=None: 100
    FLJ._CHUNK_MEM_CONST_B200 = c
    try:
        yield
    finally:
        FLJ._max_capability, FLJ._CHUNK_MEM_CONST_B200 = old_cap, old_const


@contextlib.contextmanager
def cast_after_matmul():
    old = FLJ._MM_SUPPORTS_OUT_DTYPE
    FLJ._MM_SUPPORTS_OUT_DTYPE = False
    try:
        yield
    finally:
        FLJ._MM_SUPPORTS_OUT_DTYPE = old


def chunk_plan(BT, H, V, c):
    inc = triton.cdiv(V, c * H)
    size = min(triton.next_power_of_2(triton.cdiv(BT, inc)), BT)
    return {"inc_factor": inc, "chunk_size": size, "num_chunks": triton.cdiv(BT, size),
            "chunk_fp32_logits_mib": size * V * 4 / 2**20}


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
        ("liger", lambda c, b, t: run_liger(c, b, t)),
        ("chunked_loss", lambda c, b, t: run_chunked(c, b, t)),
        ("sep_fp32_eager", lambda c, b, t: run_sep_fp32(c, b, t)),
        ("sep_liger_jsd", lambda c, b, t: run_sep_liger_jsd(c, b, t)),
    ]
    for label, BT, Hs, Ht, V, regime, eps in NUM_SHAPES:
        for dname, dtype in DTYPES.items():
            case = make_case(BT, Hs, Ht, V, dtype, regime=regime, eps=eps)
            for beta, T in NUM_BT:
                ref = ref_fp64(case, beta, T)
                fl = floors(ref, dtype)
                key = f"{label}/{dname}/beta{beta}/T{T}"
                entry = {"ref_loss": ref[0], **fl}
                for vname, fn in variants:
                    try:
                        e = errors(fn(case, beta, T), ref)
                    except Exception as exc:
                        e = {"error": err_text(exc)}
                    entry[vname] = e
                    rows.append((label, dname, beta, T, vname, e.get("loss_rel", e.get("error")),
                                 e.get("dx_rel"), fl["dx_floor"], e.get("dw_rel"), fl["dw_floor"]))
                data[key] = entry
                cleanup()
    return {"table": table(["shape", "dtype", "beta", "T", "variant", "loss_rel", "dX_rel", "dX_floor",
                            "dW_rel", "dW_floor"], rows), "data": data}


# ---------------------------------------------------------------- 2. out_dtype
def run_autocast_liger(case, beta, T):
    xs, ws = leaf(case["xs"].float()), leaf(case["ws"].float())
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = LigerFusedLinearJSDFunction.apply(xs, ws, case["xt"].float(), case["wt"].float(),
                                                 case["labels"], beta, II, T, None, None, None)
    loss.backward()
    return float(loss), xs.grad, ws.grad


def run_upcast_eager(case, beta, T):
    """fp32-input eager: what `out_dtype=float32` claims to be equivalent to."""
    c32 = {k: (v.float() if v.is_floating_point() else v) for k, v in case.items()}
    return run_sep_fp32(c32, beta, T)


def sec_out_dtype():
    rows, data = [], {}
    BT, H, V = 512, 1024, 32000
    beta, T = 0.5, 1.0
    regimes = [("random", 0.0), ("near", 0.3), ("near", 0.03), ("near", 0.003)]
    for dname in ("bf16", "fp16"):
        dtype = DTYPES[dname]
        for regime, eps in regimes:
            case = make_case(BT, H, H, V, dtype, regime=regime, eps=eps)
            ref = ref_fp64(case, beta, T)
            fl = floors(ref, dtype)
            key = f"{dname}/{regime}/eps{eps}"
            entry = {"ref_loss": ref[0], **fl}
            variants = [
                ("liger_out_dtype", lambda: run_liger(case, beta, T)),
                ("liger_cast_after", None),
                ("sep_eager_cast_after", lambda: run_sep_fp32(case, beta, T)),
                ("eager_fp32_inputs", lambda: run_upcast_eager(case, beta, T)),
                ("chunked_loss", lambda: run_chunked(case, beta, T)),
            ]
            if dname == "bf16":
                variants.append(("liger_autocast_fp32_head", lambda: run_autocast_liger(case, beta, T)))
            for vname, fn in variants:
                try:
                    if vname == "liger_cast_after":
                        with cast_after_matmul():
                            out = run_liger(case, beta, T)
                    else:
                        out = fn()
                    e = errors(out, ref)
                except Exception as exc:
                    e = {"error": err_text(exc)}
                entry[vname] = e
                rows.append((dname, regime, eps, ref[0], vname, e.get("loss_rel", e.get("error")),
                             e.get("dx_rel"), fl["dx_floor"], e.get("dw_rel"), fl["dw_floor"]))
            data[key] = entry
            del case
            cleanup()
    return {"table": table(["dtype", "regime", "eps", "ref_loss", "variant", "loss_rel", "dX_rel", "dX_floor",
                            "dW_rel", "dW_floor"], rows), "data": data}


# ---------------------------------------------------------------- 3. chunk plan + dW accumulation
def sec_chunks():
    plan_rows, plan = [], {}
    for label, Hs, Ht, V in PERF_SHAPES + [("V32000-H4096", 4096, 4096, 32000)]:
        for BT in (1024, 4096, 16384):
            for name, c in (("sm89(c=1)", 1), ("sm100(c=8)", 8), ("sm103(c=16)", 16)):
                p = chunk_plan(BT, Hs, V, c)
                plan[f"{label}/BT{BT}/{name}"] = p
                plan_rows.append((label, BT, name, p["inc_factor"], p["chunk_size"], p["num_chunks"],
                                  p["chunk_fp32_logits_mib"]))

    acc_rows, acc = [], {}
    BT, H, V = 4096, 1024, 32000
    beta, T = 0.5, 1.0
    case = make_case(BT, H, H, V, torch.bfloat16, regime="random")
    ref = ref_fp64(case, beta, T)
    fl = floors(ref, torch.bfloat16)
    for c in (1, 2, 4, 8, 16, 32):
        p = chunk_plan(BT, H, V, c)
        for adt_name, adt in (("None(bf16)", None), ("fp32", torch.float32)):
            try:
                with chunk_const(c):
                    e = errors(run_liger(case, beta, T, accum_dtype=adt), ref)
            except Exception as exc:
                e = {"error": err_text(exc)}
            acc[f"c{c}/{adt_name}"] = {**p, **e}
            acc_rows.append((c, p["num_chunks"], adt_name, e.get("loss_rel", e.get("error")), e.get("dx_rel"),
                             e.get("dw_rel"), fl["dw_floor"]))
            cleanup()
    del case
    cleanup()
    return {
        "plan_table": table(["shape", "BT", "plane", "inc_factor", "chunk_size", "num_chunks",
                             "chunk_fp32_logits_MiB"], plan_rows),
        "acc_table": table(["const", "chunks", "accum_dtype", "loss_rel", "dX_rel", "dW_rel", "dW_floor"],
                           acc_rows),
        "data": {"plan": plan, "accum": acc, "accum_shape": {"BT": BT, "H": H, "V": V, **fl}},
    }


# ---------------------------------------------------------------- 4. perf / memory
def measure(fn_fwd, reps=3):
    """fn_fwd() -> (loss, leaves). Returns held-after-forward, peak extra, median fwd+bwd ms."""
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
    beta, T = 0.5, 1.0
    sep_compiled = torch.compile(sep_loss_fp32, dynamic=False)
    for label, Hs, Ht, V in PERF_SHAPES:
        for BT in PERF_BT:
            cleanup()
            case = make_case(BT, Hs, Ht, V, torch.bfloat16, regime="random")
            labels = case["labels"]
            n = int((labels != II).sum())
            weights_mib = (case["ws"].numel() + case["wt"].numel()) * 2 / 2**20
            entry = {"BT": BT, "H_s": Hs, "H_t": Ht, "V": V, "weights_mib": weights_mib}

            def liger_fwd():
                xs, ws = leaf(case["xs"]), leaf(case["ws"])
                return LigerFusedLinearJSDFunction.apply(xs, ws, case["xt"], case["wt"], labels, beta, II, T,
                                                         None, None, None), (xs, ws)

            def chunked_fwd(chunk_size):
                def f():
                    xs, ws = leaf(case["xs"]), leaf(case["ws"])
                    mod = LigerFusedLinearJSDLoss(weight_hard_loss=0.0, weight_soft_loss=1.0, beta=beta,
                                                  ignore_index=II, temperature=T, compiled=True,
                                                  chunk_size=chunk_size)
                    return mod(xs, ws, case["xt"], case["wt"], labels), (xs, ws)
                return f

            def sep_fwd(fn):
                def f():
                    xs, ws = leaf(case["xs"]), leaf(case["ws"])
                    return fn(xs, ws, case["xt"], case["wt"], labels, beta, T, n), (xs, ws)
                return f

            def sep_liger_fwd():
                xs, ws = leaf(case["xs"]), leaf(case["ws"])
                ls = torch.log_softmax((xs @ ws.t()).float() / T, dim=-1)
                with torch.no_grad():
                    lt = torch.log_softmax((case["xt"] @ case["wt"].t()).float() / T, dim=-1)
                return LigerJSDFunction.apply(ls, lt, labels, beta, II), (xs, ws)

            variants = []
            for c in PERF_CONSTS:
                name = f"liger_c{c}" + ("(sm89 default)" if c == 1 else "")
                variants.append((name, c, liger_fwd))
            variants += [
                ("chunked_loss_cs1024(compiled)", None, chunked_fwd(1024)),
                ("chunked_loss_cs128(compiled)", None, chunked_fwd(128)),
                ("sep_fp32_eager", None, sep_fwd(sep_loss_fp32)),
                ("sep_liger_jsd", None, sep_liger_fwd),
            ]
            if BT == PERF_BT[0]:
                variants.append(("sep_fp32_compile", None, sep_fwd(sep_compiled)))
            ref_loss = None
            for vname, c, fn in variants:
                p = chunk_plan(BT, Hs, V, c) if c is not None else {}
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
                    m["loss_rel_vs_liger_c1"] = scalar_rel(m["loss"], ref_loss)
                except torch.cuda.OutOfMemoryError as exc:
                    m = {"error": "OOM", "detail": err_text(exc)}
                except Exception as exc:
                    m = {"error": err_text(exc)}
                m.update({k: p[k] for k in ("num_chunks", "chunk_size")} if p else {})
                entry[vname] = m
                rows.append((label, BT, vname, p.get("num_chunks", "-"), m.get("ms", m.get("error")),
                             m.get("held_mib"), m.get("peak_extra_mib"), m.get("loss_rel_vs_liger_c1")))
                cleanup()
            data[f"{label}/BT{BT}"] = entry
            del case
            cleanup()
    return {"table": table(["shape", "BT", "variant", "chunks", "fwd+bwd_ms", "held_MiB", "peak_extra_MiB",
                            "loss_rel_vs_c1"], rows), "data": data}


# ---------------------------------------------------------------- 5. edges
def sec_edges():
    rows, data = [], {}
    beta, T = 0.5, 1.0
    BT, Hs, Ht, V = 128, 256, 384, 4096
    base = make_case(BT, Hs, Ht, V, torch.float32)
    ref = ref_fp64(base, beta, T)

    def add(name, info):
        data[name] = info
        rows.append((name, "; ".join(f"{k}={fmt(v)}" for k, v in info.items())))

    # all labels ignored
    case = dict(base, labels=torch.full((BT,), II, device=DEV))
    info = {}
    for vname, fn in (("liger", run_liger), ("chunked_loss", run_chunked), ("sep_fp32", run_sep_fp32)):
        try:
            loss, dx, dw = fn(case, beta, T)
            info[f"{vname}_loss"] = loss
            info[f"{vname}_dx_finite"] = bool(torch.isfinite(dx).all()) if dx is not None else None
        except Exception as exc:
            info[f"{vname}_error"] = err_text(exc)
    add("all_labels_ignored", info)

    # grad_output != 1, and retain_graph double backward
    loss, dx, dw = run_liger(base, beta, T, grad_scale=3.0)
    add("grad_output_3", {"dx_rel_vs_3ref": rel(dx, 3 * ref[1]), "dw_rel_vs_3ref": rel(dw, 3 * ref[2])})
    for scale in (1.0, 3.0):
        xs, ws = leaf(base["xs"]), leaf(base["ws"])
        out = LigerFusedLinearJSDFunction.apply(xs, ws, base["xt"], base["wt"], base["labels"], beta, II, T,
                                                None, None, None)
        y = out * scale if scale != 1.0 else out
        y.backward(retain_graph=True)
        g1 = xs.grad.clone()
        xs.grad = None
        ws.grad = None
        y.backward()
        g2 = xs.grad.clone()
        add(f"retain_graph_twice_scale{scale}", {
            "first_vs_ref": rel(g1, scale * ref[1]),
            "second_vs_ref": rel(g2, scale * ref[1]),
            "second_over_first_norm": float(g2.norm() / g1.norm()),
        })
    xs, ws = leaf(base["xs"]), leaf(base["ws"])
    out = LigerFusedLinearJSDFunction.apply(xs, ws, base["xt"], base["wt"], base["labels"], beta, II, T,
                                            None, None, None)
    (out * 2.0).backward(retain_graph=True)
    xs.grad = None
    out.backward()
    add("scaled2_then_unit_backward", {"unit_grad_over_ref_norm": float(xs.grad.norm() / ref[1].norm())})

    xs, ws = leaf(base["xs"]), leaf(base["ws"])
    out = LigerFusedLinearJSDFunction.apply(xs, ws, base["xt"], base["wt"], base["labels"], beta, II, T,
                                            None, None, None)
    (out * 1.0).backward(retain_graph=True)
    g_first = xs.grad
    snapshot = g_first.clone()
    xs.grad = None
    (out * 5.0).backward()
    add("first_grad_mutated_by_later_backward", {
        "first_grad_changed": not torch.equal(g_first, snapshot),
        "first_grad_over_ref_norm_after": float(g_first.norm() / ref[1].norm()),
    })

    # teacher requires grad: silently no gradient
    xt, wt = leaf(base["xt"]), leaf(base["wt"])
    xs, ws = leaf(base["xs"]), leaf(base["ws"])
    out = LigerFusedLinearJSDFunction.apply(xs, ws, xt, wt, base["labels"], beta, II, T, None, None, None)
    out.backward()
    add("teacher_requires_grad", {"xt_grad_is_none": xt.grad is None, "wt_grad_is_none": wt.grad is None})

    # beta outside [0, 1] and temperature 0
    for b in (1.5, -0.5):
        try:
            loss, dx, _ = run_liger(base, b, T)
            add(f"beta_{b}", {"loss": loss, "dx_finite_frac": float(torch.isfinite(dx).float().mean())})
        except Exception as exc:
            add(f"beta_{b}", {"error": err_text(exc)})
    try:
        loss, dx, _ = run_liger(base, beta, 0.0)
        add("temperature_0_function", {"loss": loss, "dx_finite_frac": float(torch.isfinite(dx).float().mean())})
    except Exception as exc:
        add("temperature_0_function", {"error": err_text(exc)})

    # 2-D labels
    try:
        run_liger(dict(base, labels=base["labels"].view(4, BT // 4)), beta, T)
        add("labels_2d", {"result": "ran"})
    except Exception as exc:
        add("labels_2d", {"error": err_text(exc)})

    # row-strided student input (e.g. a slice of a wider buffer)
    wide = torch.randn(BT, 2 * Hs, device=DEV)
    wide[:, :Hs] = base["xs"]
    strided = dict(base, xs=wide[:, :Hs])
    xs = wide[:, :Hs].detach().requires_grad_(True)
    ws = leaf(base["ws"])
    out = LigerFusedLinearJSDFunction.apply(xs, ws, base["xt"], base["wt"], base["labels"], beta, II, T,
                                            None, None, None)
    out.backward()
    add("row_strided_student_input", {"loss_rel": scalar_rel(float(out), ref[0]), "dx_rel": rel(xs.grad, ref[1]),
                                      "dw_rel": rel(ws.grad, ref[2]), "x_stride": str(strided["xs"].stride())})

    # mixed dtype: bf16 student, fp32 teacher
    mixed = make_case(BT, Hs, Ht, V, torch.bfloat16)
    mixed["xt"], mixed["wt"] = base["xt"].clone(), base["wt"].clone()
    mref = ref_fp64(mixed, beta, T)
    try:
        add("bf16_student_fp32_teacher", errors(run_liger(mixed, beta, T), mref))
    except Exception as exc:
        add("bf16_student_fp32_teacher", {"error": err_text(exc)})

    # no labels vs labels-all-valid
    loss_nl, _, _ = run_liger(base, beta, T, use_labels=False)
    nref = ref_fp64(base, beta, T, use_labels=False)
    add("no_labels", {"loss_rel": scalar_rel(loss_nl, nref[0])})

    # temperature scaling convention: no T^2 factor
    l1 = ref_fp64(base, beta, 1.0)
    l2 = ref_fp64(base, beta, 2.0)
    add("temperature_grad_scale", {"dx_norm_T2_over_T1": float(l2[1].norm() / l1[1].norm()),
                                   "loss_T2_over_T1": l2[0] / l1[0]})
    cleanup()
    return {"table": table(["case", "result"], rows), "data": data}


# ---------------------------------------------------------------- main
def main():
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    t0 = time.time()
    sections = {}
    md = [
        "# 0041 Liger fused linear JSD results",
        "",
        f"- GPU: {GPU.get('name')} (torch {GPU.get('torch')}, cuda {GPU.get('cuda')}, triton {triton.__version__})",
        f"- Upstream Liger-Kernel: {upstream_commit()[:12]}",
        f"- Device capability: sm_{''.join(map(str, torch.cuda.get_device_capability()))}, "
        f"`_MM_SUPPORTS_OUT_DTYPE` = {FLJ._MM_SUPPORTS_OUT_DTYPE}",
        f"- Seed: {SEED}",
        "",
    ]

    print("== numerics ==", flush=True)
    sections["numerics"] = sec_numerics()
    md += ["## Numerics vs fp64 (rel L2 errors)", "", sections["numerics"]["table"], ""]

    print("== out_dtype ==", flush=True)
    sections["out_dtype"] = sec_out_dtype()
    md += ["## out_dtype fp32 logits vs cast-after-matmul (BT 512, H 1024, V 32000, beta 0.5)", "",
           sections["out_dtype"]["table"], ""]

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
    md += ["## Latency / memory (bf16, beta 0.5, 25% ignored labels)", "", sections["perf"]["table"], ""]

    elapsed = time.time() - t0
    cleanup()
    payload = {
        "id": "0041",
        "slug": "liger-fused-linear-jsd",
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
