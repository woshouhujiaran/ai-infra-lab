"""Liger-Kernel vocab-parallel CE (`LigerVocabParallelCEFunction`).

Megatron-style vocab-parallel cross-entropy uses a two-kernel design so a
Python AllReduce can sit between the per-rank stats and the loss: kernel 1
writes an fp32 `exp(logits - max)` buffer of shape `(BT, V_local)` plus local
`sum_exp` / predicted logit; Python AllReduce(SUM)×2; loss =
`log(sum_exp) - predicted` (+ optional label smoothing); kernel 2 overwrites
that same buffer in place with dlogits. At TP=1 the AllReduces are skipped, so
the same path is the single-GPU vocab-parallel CE.

1. Numerics at TP=1 vs fp64 / `F.cross_entropy` / `LigerCrossEntropyFunction`
   (reduction=none) for fp32 / fp16 / bf16, with pytorch / megatron label
   smoothing and ignore_index.
2. Held / peak memory and latency vs F.ce / Liger CE / torch.compile — the
   vp-CE path always holds a full `(BT, V)` fp32 exp tile (unlike streaming
   fused CE in 0009 / 0045).
3. API edges: in-place bwd + retain_graph, OOB / off-rank targets, Module
   wrapper, reduction/formula/mode validation, non-3D logits.
4. Single-process TP=2/4 simulation that drives the same Triton kernels as the
   upstream Function and all-reduces stats in Python (multi-process gloo on one
   Windows GPU access-violates): shard parity vs global `F.cross_entropy`.

Liger-Kernel is imported unmodified from the submodule.
"""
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
from liger_kernel.ops.cross_entropy import LigerCrossEntropyFunction  # noqa: E402
from liger_kernel.ops.vocab_parallel_cross_entropy import (  # noqa: E402
    MAX_FUSED_SIZE,
    LigerVocabParallelCEFunction,
    _get_num_warps,
    _select_block_size,
    liger_vocab_parallel_ce_backward_kernel,
    liger_vocab_parallel_ce_forward_kernel,
)
from liger_kernel.transformers.vocab_parallel_cross_entropy import (  # noqa: E402
    LigerVocabParallelCrossEntropy,
)

SEED = 0
DEV = "cuda"
II = -100
DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}

NUM_SHAPES = [
    ("V4k", 16, 2, 4096),
    ("V32k", 8, 4, 32000),
    ("V30k_odd", 8, 4, 30001),
]
SMOOTH = [
    (0.0, "pytorch", "global"),
    (0.1, "pytorch", "global"),
    (0.1, "megatron", "global"),
]

PERF_VOCABS = [
    ("32k", 32000),
    ("Llama-3 128k", 128256),
    ("Qwen3 152k", 151936),
]
PERF_BTS = [64, 256, 1024]
COMPILE_CELLS = {(32000, 256), (128256, 64), (151936, 64)}

TP_SHAPES = [
    ("S8B2V8k", 8, 2, 8192),
    ("S16B1V4k", 16, 1, 4096),
]
TP_SIZES = [2, 4]
TP_CFGS = [
    (0.0, "pytorch", "global"),
    (0.1, "pytorch", "global"),
    (0.1, "megatron", "global"),
    (0.1, "pytorch", "partition"),
    (0.1, "megatron", "partition"),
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


def block_plan(V):
    block = _select_block_size(V)
    return {"V": V, "BLOCK_SIZE": block, "MAX_FUSED_SIZE": MAX_FUSED_SIZE,
            "num_tiles": math.ceil(V / block)}


# ---------------------------------------------------------------- references
def megatron_alpha(alpha, K):
    return alpha * K / (K - 1) if alpha > 0 and K > 1 else alpha


def ref_fp64(logits_sbv, target, ignore_index=II, label_smoothing=0.0, formula="pytorch"):
    """Per-token CE in fp64. Megatron formula uses rescaled alpha at K=V."""
    s, b, v = logits_sbv.shape
    x = logits_sbv.reshape(-1, v).double()
    y = target.reshape(-1)
    alpha = megatron_alpha(label_smoothing, v) if formula == "megatron" else label_smoothing
    loss = F.cross_entropy(x, y, reduction="none", ignore_index=ignore_index, label_smoothing=alpha)
    return loss.reshape(s, b)


def ref_grad_fp64(logits_sbv, target, grad_out, ignore_index=II, label_smoothing=0.0, formula="pytorch"):
    x = logits_sbv.detach().double().clone().requires_grad_(True)
    loss = ref_fp64(x, target, ignore_index, label_smoothing, formula)
    (loss * grad_out.double()).sum().backward()
    return x.grad


def fce_none(logits_sbv, target, ignore_index=II, label_smoothing=0.0, formula="pytorch"):
    s, b, v = logits_sbv.shape
    x = logits_sbv.reshape(-1, v)
    y = target.reshape(-1)
    alpha = megatron_alpha(label_smoothing, v) if formula == "megatron" else label_smoothing
    loss = F.cross_entropy(x, y, reduction="none", ignore_index=ignore_index, label_smoothing=alpha)
    return loss.reshape(s, b)


def liger_ce_none(logits_sbv, target, ignore_index=II, label_smoothing=0.0):
    s, b, v = logits_sbv.shape
    x = logits_sbv.reshape(-1, v)
    y = target.reshape(-1)
    # Liger CE only supports pytorch-style label_smoothing (not megatron rescaling).
    loss, _, _, _ = LigerCrossEntropyFunction.apply(
        x, y, None, ignore_index, 0.0, label_smoothing, "none"
    )
    return loss.reshape(s, b)


def vp_ce(logits_sbv, target, ignore_index=II, label_smoothing=0.0,
          formula="pytorch", mode="global", tp_group=None):
    return LigerVocabParallelCEFunction.apply(
        logits_sbv, target, tp_group, ignore_index, label_smoothing, formula, mode
    )


def make_case(S, B, V, dtype, *, seed=SEED, ignore_frac=0.0, scale=1.0, peaked=False):
    g = torch.Generator(device=DEV).manual_seed(seed)
    logits = torch.randn(S, B, V, device=DEV, dtype=torch.float64, generator=g)
    if peaked:
        logits = logits * 4.0
    logits = (logits * scale).to(dtype)
    target = torch.randint(0, V, (S, B), device=DEV, generator=g)
    if ignore_frac > 0:
        drop = torch.rand(S, B, device=DEV, generator=g) < ignore_frac
        target = target.clone()
        target[drop] = II
    return logits, target


def leaf(t, grad=True):
    return t.detach().clone().requires_grad_(grad)


def run_vp(logits, target, *, ignore_index=II, label_smoothing=0.0, formula="pytorch",
           mode="global", grad_out=None, retain_graph=False, tp_group=None):
    x = leaf(logits)
    loss = vp_ce(x, target, ignore_index, label_smoothing, formula, mode, tp_group)
    if grad_out is None:
        grad_out = torch.ones_like(loss)
    (loss * grad_out).sum().backward(retain_graph=retain_graph)
    return loss.detach(), x.grad


def run_fce(logits, target, *, ignore_index=II, label_smoothing=0.0, formula="pytorch",
            grad_out=None):
    x = leaf(logits)
    loss = fce_none(x, target, ignore_index, label_smoothing, formula)
    if grad_out is None:
        grad_out = torch.ones_like(loss)
    (loss * grad_out).sum().backward()
    return loss.detach(), x.grad


def run_liger_ce(logits, target, *, ignore_index=II, label_smoothing=0.0, grad_out=None):
    x = leaf(logits)
    loss = liger_ce_none(x, target, ignore_index, label_smoothing)
    if grad_out is None:
        grad_out = torch.ones_like(loss)
    (loss.float() * grad_out).sum().backward()
    return loss.detach(), x.grad


# ---------------------------------------------------------------- 1. numerics
def sec_numerics():
    rows, data = [], {}
    for label, S, B, V in NUM_SHAPES:
        for dname, dtype in DTYPES.items():
            for alpha, formula, mode in SMOOTH:
                if formula == "megatron" and alpha == 0.0:
                    continue
                logits, target = make_case(S, B, V, dtype, ignore_frac=0.25, peaked=True,
                                           seed=SEED + V % 97)
                g = torch.Generator(device=DEV).manual_seed(SEED + 11)
                grad_out = torch.randn(S, B, device=DEV, dtype=torch.float32, generator=g)

                loss_ref = ref_fp64(logits, target, II, alpha, formula)
                g_ref = ref_grad_fp64(logits, target, grad_out, II, alpha, formula)
                floor_loss = rel(loss_ref.to(dtype), loss_ref)
                floor_g = rel(g_ref.to(dtype), g_ref)

                key = f"{label}/{dname}/a{alpha}/{formula}/{mode}"
                entry = {
                    "S": S, "B": B, "V": V, "dtype": dname,
                    "alpha": alpha, "formula": formula, "mode": mode,
                    "loss_floor": floor_loss, "grad_floor": floor_g,
                    "ref_loss_mean": float(loss_ref.mean()),
                    "block": block_plan(V),
                }
                try:
                    loss, gx = run_vp(
                        logits, target, label_smoothing=alpha, formula=formula,
                        mode=mode, grad_out=grad_out,
                    )
                    cell = {
                        "loss_rel": rel(loss, loss_ref),
                        "grad_rel": rel(gx, g_ref),
                        "loss_dtype": str(loss.dtype).replace("torch.", ""),
                    }
                except Exception as exc:
                    cell = {"error": err_text(exc)}
                entry["vp"] = cell
                rows.append([
                    label, dname, alpha, formula, "vp",
                    cell.get("loss_rel"), cell.get("grad_rel"), floor_g,
                    cell.get("loss_dtype"), cell.get("error"),
                ])

                try:
                    loss, gx = run_fce(
                        logits, target, label_smoothing=alpha, formula=formula,
                        grad_out=grad_out,
                    )
                    cell = {
                        "loss_rel": rel(loss, loss_ref),
                        "grad_rel": rel(gx, g_ref),
                        "loss_dtype": str(loss.dtype).replace("torch.", ""),
                    }
                except Exception as exc:
                    cell = {"error": err_text(exc)}
                entry["fce"] = cell
                rows.append([
                    label, dname, alpha, formula, "fce",
                    cell.get("loss_rel"), cell.get("grad_rel"), floor_g,
                    cell.get("loss_dtype"), cell.get("error"),
                ])

                if formula == "pytorch":
                    try:
                        loss, gx = run_liger_ce(
                            logits, target, label_smoothing=alpha, grad_out=grad_out,
                        )
                        cell = {
                            "loss_rel": rel(loss, loss_ref),
                            "grad_rel": rel(gx, g_ref),
                            "loss_dtype": str(loss.dtype).replace("torch.", ""),
                        }
                    except Exception as exc:
                        cell = {"error": err_text(exc)}
                    entry["liger_ce"] = cell
                    rows.append([
                        label, dname, alpha, formula, "liger_ce",
                        cell.get("loss_rel"), cell.get("grad_rel"), floor_g,
                        cell.get("loss_dtype"), cell.get("error"),
                    ])
                data[key] = entry
                cleanup()
    return {
        "rows": data,
        "md": table(
            ["shape", "dtype", "alpha", "formula", "variant", "loss_rel", "grad_rel",
             "grad_floor", "loss_dtype", "err"],
            rows,
        ),
    }


# ---------------------------------------------------------------- 2. perf / memory
def measure_variant(fn, logits, target, warmup=2, iters=3):
    """Median fwd+bwd ms, held-after-forward MiB, peak extra MiB."""
    cleanup()
    base = torch.cuda.memory_allocated()

    def one():
        x = leaf(logits)
        torch.cuda.reset_peak_memory_stats()
        loss = fn(x, target)
        held = (torch.cuda.memory_allocated() - base) / 2**20
        loss.sum().backward()
        peak = (torch.cuda.max_memory_allocated() - base) / 2**20
        return held, peak

    for _ in range(warmup):
        one()
        cleanup()
        base = torch.cuda.memory_allocated()

    helds, peaks, times = [], [], []
    for _ in range(iters):
        cleanup()
        base = torch.cuda.memory_allocated()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        held, peak = one()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
        helds.append(held)
        peaks.append(peak)
    return {
        "ms_median": statistics.median(times),
        "held_mib": statistics.median(helds),
        "peak_mib": statistics.median(peaks),
    }


def sec_perf():
    rows, data = [], {}
    compiled = {}

    def make_compiled():
        def _f(x, target):
            return fce_none(x, target)

        return torch.compile(_f, dynamic=False)

    for vlabel, V in PERF_VOCABS:
        for BT in PERF_BTS:
            if V >= 128000 and BT > 256:
                continue
            S, B = BT, 1
            logits, target = make_case(S, B, V, torch.bfloat16, seed=SEED + V + BT)
            # Expected fp32 exp tile: BT * V * 4 bytes
            exp_tile_mib = BT * V * 4 / 2**20
            key = f"{vlabel}/BT{BT}"
            entry = {"V": V, "BT": BT, "exp_tile_mib": exp_tile_mib, "block": block_plan(V)}

            variants = {
                "vp": lambda x, t: vp_ce(x, t),
                "fce": lambda x, t: fce_none(x, t),
                "liger_ce": lambda x, t: liger_ce_none(x, t),
            }
            if (V, BT) in COMPILE_CELLS:
                if "compiled_fce" not in compiled:
                    try:
                        # Warm compile once on a tiny shape then reuse.
                        tiny_x, tiny_y = make_case(4, 1, min(V, 4096), torch.bfloat16)
                        cfn = make_compiled()
                        _ = cfn(leaf(tiny_x), tiny_y)
                        compiled["compiled_fce"] = cfn
                        cleanup()
                    except Exception as exc:
                        compiled["compiled_fce"] = err_text(exc)
                cfn = compiled.get("compiled_fce")
                if callable(cfn) and V <= 32000:
                    variants["compiled_fce"] = cfn
                elif (V, BT) in COMPILE_CELLS and callable(cfn):
                    # compile graph is tied to V; rebuild per vocab
                    try:
                        cfn = make_compiled()
                        _ = cfn(leaf(logits[:1]), target[:1])
                        variants["compiled_fce"] = cfn
                        cleanup()
                    except Exception as exc:
                        entry["compiled_fce_error"] = err_text(exc)

            for vname, fn in variants.items():
                try:
                    cell = measure_variant(fn, logits, target)
                except Exception as exc:
                    cell = {"error": err_text(exc)}
                entry[vname] = cell
                rows.append([
                    vlabel, BT, vname,
                    cell.get("ms_median"), cell.get("held_mib"), cell.get("peak_mib"),
                    exp_tile_mib, cell.get("error"),
                ])
                cleanup()
            data[key] = entry
    return {
        "rows": data,
        "md": table(
            ["vocab", "BT", "variant", "ms", "held_MiB", "peak_MiB", "exp_tile_MiB", "err"],
            rows,
        ),
    }


# ---------------------------------------------------------------- 3. edges
def sec_edges():
    rows, data = [], {}

    # 3a. ignore_index partial / all
    for name, ignore_frac in [("partial_ignore", 0.5), ("all_ignore", 1.0)]:
        logits, target = make_case(8, 2, 4096, torch.bfloat16, ignore_frac=ignore_frac)
        loss_ref = ref_fp64(logits, target)
        g_ref = ref_grad_fp64(logits, target, torch.ones(8, 2, device=DEV))
        loss, gx = run_vp(logits, target)
        cell = {
            "loss_rel": rel(loss, loss_ref),
            "grad_rel": rel(gx, g_ref),
            "loss_all_zero": bool((loss == 0).all().item()) if ignore_frac == 1.0 else None,
            "grad_all_zero": bool((gx == 0).all().item()) if ignore_frac == 1.0 else None,
        }
        data[name] = cell
        rows.append([name, cell["loss_rel"], cell["grad_rel"], cell.get("loss_all_zero"),
                     cell.get("grad_all_zero"), None])
        cleanup()

    # 3b. OOB target treated as off-rank (finite, no crash)
    logits, target = make_case(8, 2, 64, torch.float32)
    target = target.clone()
    target[0, 0] = 64 + 5
    try:
        loss, gx = run_vp(logits, target)
        cell = {
            "finite_loss": bool(torch.isfinite(loss).all().item()),
            "finite_grad": bool(torch.isfinite(gx).all().item()),
            "poison_loss": float(loss[0, 0]),
        }
    except Exception as exc:
        cell = {"error": err_text(exc)}
    data["oob_target"] = cell
    rows.append(["oob_target", cell.get("poison_loss"), cell.get("finite_grad"),
                 cell.get("finite_loss"), None, cell.get("error")])
    cleanup()

    # 3c. retain_graph: bwd writes grads into saved exp_buf in place
    logits, target = make_case(8, 2, 2048, torch.bfloat16)
    x = leaf(logits)
    loss = vp_ce(x, target)
    (loss * 1.0).sum().backward(retain_graph=True)
    g1 = x.grad.detach().clone()
    x.grad = None
    try:
        (loss * 3.0).sum().backward()
        g2 = x.grad
        cell = {
            "second_ok": True,
            "g2_vs_3g1": rel(g2, 3 * g1),
            "g2_vs_g1": rel(g2, g1),
        }
    except Exception as exc:
        cell = {"second_ok": False, "error": err_text(exc)}
    data["retain_graph"] = cell
    rows.append(["retain_graph", cell.get("g2_vs_3g1"), cell.get("g2_vs_g1"),
                 cell.get("second_ok"), None, cell.get("error")])
    cleanup()

    # 3d. Module wrapper bit-match
    logits, target = make_case(8, 2, 2048, torch.float32, seed=SEED + 3)
    mod = LigerVocabParallelCrossEntropy(label_smoothing=0.1)
    x1 = leaf(logits)
    x2 = leaf(logits)
    loss_fn = vp_ce(x1, target, label_smoothing=0.1)
    loss_mod = mod(x2, target)
    loss_fn.sum().backward()
    loss_mod.sum().backward()
    cell = {
        "loss_rel": rel(loss_mod, loss_fn),
        "grad_rel": rel(x2.grad, x1.grad),
        "extra_repr": mod.extra_repr(),
    }
    data["module_wrapper"] = cell
    rows.append(["module_wrapper", cell["loss_rel"], cell["grad_rel"], None, None, None])
    cleanup()

    # 3e. validation errors
    for name, call in [
        ("bad_reduction", lambda: LigerVocabParallelCrossEntropy(reduction="mean")),
        ("bad_formula", lambda: LigerVocabParallelCrossEntropy(label_smoothing_formula="foo")),
        ("bad_mode", lambda: LigerVocabParallelCrossEntropy(label_smoothing_mode="bar")),
        ("bad_alpha", lambda: LigerVocabParallelCrossEntropy(label_smoothing=1.5)),
        ("bad_rank2", lambda: vp_ce(torch.randn(8, 4096, device=DEV),
                                    torch.randint(0, 4096, (8,), device=DEV))),
    ]:
        try:
            call()
            cell = {"raised": False}
        except Exception as exc:
            cell = {"raised": True, "error": err_text(exc)}
        data[name] = cell
        rows.append([name, cell.get("raised"), None, None, None, cell.get("error")])

    # 3f. logits not mutated by forward (unlike Liger CE which overwrites with dlogits)
    logits, target = make_case(4, 2, 1024, torch.bfloat16, seed=SEED + 9)
    x = leaf(logits)
    before = x.detach().clone()
    loss = vp_ce(x, target)
    fwd_unchanged = bool(torch.equal(x.detach(), before))
    loss.sum().backward()
    data["fwd_preserves_logits"] = {
        "fwd_unchanged": fwd_unchanged,
        "note": "vp-CE keeps raw logits; grads land in a separate fp32 exp buffer",
    }
    rows.append(["fwd_preserves_logits", fwd_unchanged, None, None, None, None])
    cleanup()

    # Contrast: Liger CE overwrites logits with dlogits during forward
    x = leaf(logits)
    before = x.detach().clone()
    _ = liger_ce_none(x, target)
    liger_mutated = not bool(torch.equal(x.detach(), before))
    data["liger_ce_fwd_mutates"] = {"fwd_mutates_logits": liger_mutated}
    rows.append(["liger_ce_fwd_mutates", liger_mutated, None, None, None, None])
    cleanup()

    return {
        "rows": data,
        "md": table(
            ["edge", "a", "b", "c", "d", "err"],
            rows,
        ),
    }


# ---------------------------------------------------------------- 4. single-process TP simulation
def tp_ce_kernels(logits_global, target, tp_size, *, ignore_index=II, label_smoothing=0.0,
                  formula="pytorch", mode="global", grad_out=None):
    """Drive the upstream Triton kernels with Python all-reduces across shards.

    Mirrors `LigerVocabParallelCEFunction` for TP>1 on one GPU (no ProcessGroup).
    Returns per-token loss `[S,B]` and a list of per-rank dlogits matching each shard.
    """
    s, b, v_global = logits_global.shape
    assert v_global % tp_size == 0
    v_local = v_global // tp_size
    BT = s * b
    flat_target = target.reshape(-1).contiguous().to(torch.int64)
    shards = [
        logits_global[..., r * v_local:(r + 1) * v_local].contiguous()
        for r in range(tp_size)
    ]

    # Global max = max of per-shard amax (AllReduce MAX).
    logits_max = shards[0].amax(dim=-1).float()
    for sh in shards[1:]:
        logits_max = torch.maximum(logits_max, sh.amax(dim=-1).float())

    block_size = _select_block_size(v_local)
    num_warps = _get_num_warps(block_size)
    exp_bufs, pred_locals, sum_locals = [], [], []
    for r, sh in enumerate(shards):
        exp_buf = torch.empty(BT, v_local, device=sh.device, dtype=torch.float32)
        pred_local = torch.empty(BT, device=sh.device, dtype=torch.float32)
        sum_local = torch.empty(BT, device=sh.device, dtype=torch.float32)
        x_2d = sh.view(BT, v_local)
        liger_vocab_parallel_ce_forward_kernel[(BT,)](
            X_ptr=x_2d, X_stride=x_2d.stride(0),
            EXP_ptr=exp_buf, EXP_stride=exp_buf.stride(0),
            logits_max_ptr=logits_max, Y_ptr=flat_target,
            pred_ptr=pred_local, sum_exp_ptr=sum_local,
            vocab_start=r * v_local, n_cols=v_local, ignore_index=ignore_index,
            BLOCK_SIZE=block_size, num_warps=num_warps,
        )
        exp_bufs.append(exp_buf)
        pred_locals.append(pred_local)
        sum_locals.append(sum_local)

    predicted = pred_locals[0].clone()
    sum_exp = sum_locals[0].clone()
    for r in range(1, tp_size):
        predicted = predicted + pred_locals[r]
        sum_exp = sum_exp + sum_locals[r]

    loss = torch.log(sum_exp) - predicted

    if label_smoothing > 0:
        v_for_K = v_local * tp_size if mode == "global" else v_local
        if formula == "megatron":
            alpha_eff = label_smoothing * v_for_K / (v_for_K - 1)
        else:
            alpha_eff = label_smoothing
        eps_eff = alpha_eff / v_for_K
        if mode == "global":
            sum_log = torch.zeros(BT, device=loss.device, dtype=torch.float32)
            for exp_buf in exp_bufs:
                sum_log = sum_log + (torch.log(exp_buf) - torch.log(sum_exp).unsqueeze(-1)).sum(dim=-1)
            mean_log = sum_log / v_for_K
        else:
            # Partition mode: each rank would keep its own mean; for a single loss
            # tensor we average the per-rank partition means (Megatron leaves them
            # divergent — documented below as skip_fwd).
            means = []
            for exp_buf in exp_bufs:
                means.append((torch.log(exp_buf) - torch.log(sum_exp).unsqueeze(-1)).mean(dim=-1))
            mean_log = torch.stack(means).mean(dim=0)
        loss = (1.0 - alpha_eff) * loss + alpha_eff * (-mean_log)
    else:
        alpha_eff, eps_eff = 0.0, 0.0

    ignore_mask = flat_target == ignore_index
    loss = torch.where(ignore_mask, torch.zeros_like(loss), loss)
    loss = loss.reshape(s, b)

    if grad_out is None:
        grad_out = torch.ones_like(loss)
    grad_flat = grad_out.reshape(-1).to(torch.float32).contiguous()

    grads = []
    for r, exp_buf in enumerate(exp_bufs):
        buf = exp_buf.clone()
        liger_vocab_parallel_ce_backward_kernel[(BT,)](
            EXP_ptr=buf, EXP_stride=buf.stride(0),
            sum_exp_ptr=sum_exp, Y_ptr=flat_target, grad_out_ptr=grad_flat,
            vocab_start=r * v_local, n_cols=v_local, ignore_index=ignore_index,
            alpha_eff=float(alpha_eff), eps_eff=float(eps_eff),
            HAS_LABEL_SMOOTHING=bool(label_smoothing > 0),
            BLOCK_SIZE=block_size, num_warps=num_warps,
        )
        grads.append(buf.to(logits_global.dtype).view(s, b, v_local))
    return loss, grads


def sec_tp():
    rows, data = [], {}
    for label, S, B, V in TP_SHAPES:
        for tp_size in TP_SIZES:
            for alpha, formula, mode in TP_CFGS:
                key = f"{label}/TP{tp_size}/a{alpha}/{formula}/{mode}"
                g = torch.Generator(device=DEV).manual_seed(42 + tp_size)
                logits = (torch.randn(S, B, V, device=DEV, dtype=torch.float32, generator=g) * 0.5)
                target = torch.randint(0, V, (S, B), device=DEV, generator=g)
                grad_out = torch.randn(S, B, device=DEV, dtype=torch.float32, generator=g)

                if formula == "megatron" and alpha > 0:
                    K_ref = V if mode == "global" else (V // tp_size)
                    alpha_ref = alpha * K_ref / (K_ref - 1)
                else:
                    alpha_ref = alpha
                # Global reference uses pytorch CE with rescaled alpha for megatron/global.
                # Partition+smoothing diverges by design — check grads only when global.
                skip_fwd = mode == "partition" and alpha > 0
                ref = logits.detach().clone().requires_grad_(True)
                loss_ref = F.cross_entropy(
                    ref.reshape(-1, V), target.reshape(-1),
                    reduction="none", label_smoothing=alpha_ref,
                ).reshape(S, B)
                (loss_ref * grad_out).sum().backward()

                try:
                    loss, grads = tp_ce_kernels(
                        logits, target, tp_size, label_smoothing=alpha,
                        formula=formula, mode=mode, grad_out=grad_out,
                    )
                    cell = {"tp_size": tp_size, "skip_fwd": skip_fwd}
                    if not skip_fwd:
                        cell["fwd_rel"] = rel(loss, loss_ref)
                        cell["fwd_ok"] = cell["fwd_rel"] < 1e-3
                    bwd_rels = []
                    v_local = V // tp_size
                    for r, g_r in enumerate(grads):
                        g_ref = ref.grad[..., r * v_local:(r + 1) * v_local]
                        bwd_rels.append(rel(g_r, g_ref))
                    cell["bwd_rels"] = bwd_rels
                    cell["bwd_rel_max"] = max(bwd_rels)
                    # Partition smoothing changes the H(u,p) term per rank — grads differ.
                    cell["bwd_ok"] = (cell["bwd_rel_max"] < 1e-3) if not skip_fwd else None
                    cell["ok"] = (
                        (cell.get("fwd_ok", True))
                        and (cell["bwd_ok"] if cell["bwd_ok"] is not None else True)
                    )
                except Exception as exc:
                    cell = {"error": err_text(exc), "ok": False, "tp_size": tp_size}
                data[key] = cell
                rows.append([
                    label, tp_size, alpha, formula, mode,
                    cell.get("fwd_rel"), cell.get("bwd_rel_max"),
                    cell.get("ok"), cell.get("skip_fwd"), cell.get("error"),
                ])
                cleanup()
    return {
        "rows": data,
        "md": table(
            ["shape", "TP", "alpha", "formula", "mode", "fwd_rel", "bwd_rel_max", "ok", "skip_fwd", "err"],
            rows,
        ),
    }


# ---------------------------------------------------------------- main
def main():
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    print("=== 1/4 numerics (TP=1) ===", flush=True)
    numerics = sec_numerics()
    print(numerics["md"], flush=True)

    print("=== 2/4 perf / memory ===", flush=True)
    perf = sec_perf()
    print(perf["md"], flush=True)

    print("=== 3/4 edges ===", flush=True)
    edges = sec_edges()
    print(edges["md"], flush=True)

    print("=== 4/4 TP=2/4 single-process kernel sim ===", flush=True)
    tp = sec_tp()
    print(tp["md"], flush=True)

    results = {
        "experiment": "0046-liger-vocab-parallel-ce",
        "date": "2026-12-16",
        "upstream": "linkedin/Liger-Kernel",
        "upstream_commit": upstream_commit(),
        "component": "ops/vocab_parallel_cross_entropy.py (LigerVocabParallelCEFunction)",
        "device": GPU,
        "seed": SEED,
        "torch": torch.__version__,
        "peak_memory_mib": max(_PEAK_MIB, gpu_guard.peak_memory_mib()),
        "numerics": scrub(numerics["rows"]),
        "perf": scrub(perf["rows"]),
        "edges": scrub(edges["rows"]),
        "tp": scrub(tp["rows"]),
    }

    md = "\n\n".join([
        "# 0046 — Liger vocab-parallel CE results",
        "## Numerics (TP=1)",
        numerics["md"],
        "## Perf / memory",
        perf["md"],
        "## Edges",
        edges["md"],
        "## TP=2/4 single-process kernel simulation",
        tp["md"],
    ])
    (HERE / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (HERE / "results.md").write_text(md + "\n", encoding="utf-8")
    print(f"Wrote results.json / results.md; peak={results['peak_memory_mib']} MiB", flush=True)


if __name__ == "__main__":
    main()
