"""Liger-Kernel tiled MLP (`LigerTiledMLPFunction` / `apply_tiled_mlp` / `LigerTiledSwiGLUMLP`).

DeepSpeed-style TiledMLP: the forward runs the MLP shard-by-shard along the
sequence dim under `no_grad` and saves only `x`; the backward re-runs each
shard with grad enabled and backpropagates it immediately, so the `[tokens, I]`
intermediates only ever exist for one shard. The cost is a second forward.

1. Numerics vs an fp64 reference at Llama-3.2-1B MLP shape for fp32 / bf16:
   untiled LigerSwiGLUMLP, eager HF-style MLP, tiled with 1..64 shards. Weight
   gradients are accumulated shard-by-shard in the parameter dtype.
2. Peak / held memory and fwd / fwd+bwd latency vs sequence length (4k-64k)
   for eager, LigerSwiGLUMLP, non-reentrant checkpoint, tiled (auto shards),
   and a shard-count sweep at 16k.
3. Auto shard count `ceil(seqlen / hidden)` uses dim -2 only, while the
   backward shards the flattened B*S tokens: same token count, different B.
4. API edges: input without grad + trainable weights, dropout RNG in the
   recompute vs checkpoint, fn whose output width != hidden, shards > tokens,
   non-divisible lengths, gradient accumulation over micro-batches.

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
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "upstream" / "Liger-Kernel" / "src"))

from lab import gpu_guard  # noqa: E402

GPU = gpu_guard.acquire()

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import triton  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402
from liger_kernel.ops.tiled_mlp import apply_tiled_mlp  # noqa: E402
from liger_kernel.transformers.swiglu import LigerSwiGLUMLP  # noqa: E402
from liger_kernel.transformers.tiled_mlp import LigerTiledSwiGLUMLP  # noqa: E402

SEED = 0
DEV = "cuda"
BF16 = torch.bfloat16
LLAMA_1B = (2048, 8192)
MIB = 2**20
_PEAK_MIB = 0.0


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


def table(headers, rows):
    cells = [[fmt(c) for c in row] for row in rows]
    widths = [len(h) for h in headers]
    for row in cells:
        for i, c in enumerate(row):
            widths[i] = max(widths[i], len(c))
    out = ["| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |",
           "| " + " | ".join("-" * w for w in widths) + " |"]
    for row in cells:
        out.append("| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(row)) + " |")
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


def cleanup():
    global _PEAK_MIB
    _PEAK_MIB = max(_PEAK_MIB, gpu_guard.peak_memory_mib())
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def upstream_commit():
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT / "upstream" / "Liger-Kernel"), "rev-parse", "HEAD"], text=True).strip()
    except Exception as exc:
        return err_text(exc)


def cfg(h, i):
    return SimpleNamespace(hidden_size=h, intermediate_size=i, hidden_act="silu")


def make_pair(h, i, dtype, shards=None):
    base = LigerSwiGLUMLP(cfg(h, i)).to(DEV, dtype)
    tiled = LigerTiledSwiGLUMLP(cfg(h, i), num_shards=shards).to(DEV, dtype)
    tiled.load_state_dict(base.state_dict())
    return base, tiled


def eager_mlp(m, x):
    return m.down_proj(F.silu(m.gate_proj(x)) * m.up_proj(x))


def grads_of(mod, x):
    return [x.grad] + [p.grad for p in (mod.gate_proj.weight, mod.up_proj.weight, mod.down_proj.weight)]


def run_fb(fwd, mod, x0, dy):
    mod.zero_grad(set_to_none=True)
    x = x0.detach().clone().requires_grad_(True)
    y = fwd(x)
    y.backward(dy)
    return y.detach(), grads_of(mod, x)


# ---------------------------------------------------------------- 1. numerics
def sec_numerics():
    h, i = LLAMA_1B
    B, S = 1, 4096
    torch.manual_seed(SEED)
    ref_mod = LigerSwiGLUMLP(cfg(h, i)).to(DEV, torch.float64)
    x64 = torch.randn(B, S, h, device=DEV, dtype=torch.float64)
    dy64 = torch.randn(B, S, h, device=DEV, dtype=torch.float64)
    y_ref, g_ref = run_fb(lambda t: eager_mlp(ref_mod, t), ref_mod, x64, dy64)
    names = ["dX", "dW_gate", "dW_up", "dW_down"]
    rows, data = [], []
    for dtype in (torch.float32, BF16):
        base, tiled = make_pair(h, i, dtype)
        base.load_state_dict(ref_mod.state_dict())
        tiled.load_state_dict(ref_mod.state_dict())
        x, dy = x64.to(dtype), dy64.to(dtype)
        variants = [("eager", lambda t: eager_mlp(base, t), base, None),
                    ("liger untiled", base, base, None)]
        variants += [(f"tiled shards={n}", tiled, tiled, n) for n in (1, 2, 4, 8, 16, 32, 64)]
        y_u, g_u = run_fb(base, base, x, dy)
        g_u = [t.clone() for t in g_u]
        for name, fwd, mod, n in variants:
            tiled.num_shards = n
            y, g = run_fb(fwd, mod, x, dy)
            rec = {"dtype": str(dtype).replace("torch.", ""), "variant": name, "Y": rel(y, y_ref)}
            for k, a, b in zip(names, g, g_ref):
                rec[k] = rel(a, b)
            rec["Y_eq_untiled"] = bool(torch.equal(y, y_u))
            rec["dX_eq_untiled"] = bool(torch.equal(g[0], g_u[0]))
            rec["dWdown_vs_untiled"] = rel(g[3], g_u[3])
            data.append(rec)
            rows.append([rec["dtype"], name, rec["Y"], rec["dX"], rec["dW_gate"], rec["dW_up"], rec["dW_down"],
                         rec["Y_eq_untiled"], rec["dX_eq_untiled"], rec["dWdown_vs_untiled"]])
            del y, g
            mod.zero_grad(set_to_none=True)
        del base, tiled, variants, x, dy, y_u, g_u
        cleanup()
    del ref_mod, x64, dy64, y_ref, g_ref
    cleanup()
    return {"table": table(["dtype", "variant", "Y", "dX", "dW_gate", "dW_up", "dW_down", "Y==untiled",
                            "dX==untiled", "dW_down vs untiled"], rows), "data": data}


# ---------------------------------------------------------------- 2. memory / latency
def measure(fwd, mod, x0, dy, reps=3):
    """Extra memory over (weights + grads + x + dy) and median latencies; None on OOM."""
    try:
        x = x0.detach().clone().requires_grad_(True)
        fwd(x).backward(dy)
        x.grad = None
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        base_alloc = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        y = fwd(x)
        torch.cuda.synchronize()
        held = (torch.cuda.memory_allocated() - base_alloc) / MIB
        y.backward(dy)
        torch.cuda.synchronize()
        peak = (torch.cuda.max_memory_allocated() - base_alloc) / MIB
        del y
        x.grad = None
        fw, fb = [], []
        for _ in range(reps):
            torch.cuda.synchronize()
            t = time.perf_counter()
            with torch.no_grad():
                fwd(x)
            torch.cuda.synchronize()
            fw.append((time.perf_counter() - t) * 1e3)
            t = time.perf_counter()
            fwd(x).backward(dy)
            torch.cuda.synchronize()
            fb.append((time.perf_counter() - t) * 1e3)
            x.grad = None
        return {"held_mib": held, "peak_mib": peak, "fwd_nograd_ms": statistics.median(fw),
                "fwd_bwd_ms": statistics.median(fb)}
    except torch.OutOfMemoryError as exc:
        return {"error": "OOM", "detail": err_text(exc)}
    finally:
        mod.zero_grad(set_to_none=True)
        cleanup()


def sec_memory():
    h, i = LLAMA_1B
    torch.manual_seed(SEED)
    base, _ = make_pair(h, i, BF16)
    rows, data = [], []
    for S in (4096, 8192, 16384, 32768, 65536):
        x = torch.randn(1, S, h, device=DEV, dtype=BF16)
        dy = torch.randn_like(x)
        tiled = LigerTiledSwiGLUMLP(cfg(h, i)).to(DEV, BF16)
        tiled.load_state_dict(base.state_dict())
        methods = [("eager", lambda t: eager_mlp(base, t), base),
                   ("liger untiled", base, base),
                   ("checkpoint(liger)", lambda t: checkpoint(base, t, use_reentrant=False), base),
                   (f"tiled auto ({math.ceil(S / h)})", tiled, tiled)]
        for name, fwd, mod in methods:
            r = measure(fwd, mod, x, dy)
            data.append({"S": S, "method": name, **r})
            rows.append([S, name, r.get("held_mib"), r.get("peak_mib"), r.get("fwd_nograd_ms"),
                         r.get("fwd_bwd_ms"), r.get("error")])
            print(f"  S={S} {name}: {r}", flush=True)
        del x, dy, tiled, methods
        cleanup()

    S = 16384
    x = torch.randn(1, S, h, device=DEV, dtype=BF16)
    dy = torch.randn_like(x)
    srows, sdata = [], []
    ref = measure(base, base, x, dy)
    for n in (1, 2, 4, 8, 16, 32, 64, 256):
        tiled = LigerTiledSwiGLUMLP(cfg(h, i), num_shards=n).to(DEV, BF16)
        tiled.load_state_dict(base.state_dict())
        r = measure(tiled, tiled, x, dy)
        slow = r["fwd_bwd_ms"] / ref["fwd_bwd_ms"] if "fwd_bwd_ms" in r and "fwd_bwd_ms" in ref else None
        sdata.append({"shards": n, **r, "fwd_bwd_vs_untiled": slow})
        srows.append([n, S // n, r.get("held_mib"), r.get("peak_mib"), r.get("fwd_nograd_ms"),
                      r.get("fwd_bwd_ms"), slow])
        del tiled
    del x, dy, base
    cleanup()
    return {"table": table(["S", "method", "held MiB", "extra peak MiB", "fwd no_grad ms", "fwd+bwd ms", "error"],
                           rows),
            "shard_table": table(["shards", "tokens/shard", "held MiB", "extra peak MiB", "fwd no_grad ms",
                                  "fwd+bwd ms", "fwd+bwd / untiled"], srows),
            "untiled_16k": ref, "data": data, "shard_data": sdata}


# ---------------------------------------------------------------- 3. batch vs auto shards
def sec_batch():
    h, i = LLAMA_1B
    torch.manual_seed(SEED)
    base, _ = make_pair(h, i, BF16)
    rows, data = [], []
    for B, S in ((1, 16384), (4, 4096), (16, 1024)):
        x = torch.randn(B, S, h, device=DEV, dtype=BF16)
        dy = torch.randn_like(x)
        for label, shards in (("auto", None), ("fixed 8", 8)):
            tiled = LigerTiledSwiGLUMLP(cfg(h, i), num_shards=shards).to(DEV, BF16)
            tiled.load_state_dict(base.state_dict())
            n = shards if shards is not None else max(1, math.ceil(S / h))
            fwd_tok = B * math.ceil(S / n)
            bwd_tok = math.ceil(B * S / n)
            r = measure(tiled, tiled, x, dy)
            data.append({"B": B, "S": S, "mode": label, "shards": n, "fwd_tokens_per_shard": fwd_tok,
                         "bwd_tokens_per_shard": bwd_tok, **r})
            rows.append([B, S, label, n, fwd_tok, bwd_tok, r.get("held_mib"), r.get("peak_mib"),
                         r.get("fwd_bwd_ms"), r.get("error")])
            del tiled
        del x, dy
        cleanup()
    flat = torch.randn(16384, h, device=DEV, dtype=BF16)
    tiled = LigerTiledSwiGLUMLP(cfg(h, i)).to(DEV, BF16)
    tiled.load_state_dict(base.state_dict())
    r = measure(tiled, tiled, flat, torch.randn_like(flat))
    data.append({"B": "-", "S": 16384, "mode": "auto, 2D [tokens, H]", "shards": 8, **r})
    rows.append(["2D", 16384, "auto", 8, 2048, 2048, r.get("held_mib"), r.get("peak_mib"), r.get("fwd_bwd_ms"),
                 r.get("error")])
    del flat, tiled, base
    cleanup()
    return {"table": table(["B", "S", "shards", "n", "fwd tok/shard", "bwd tok/shard", "held MiB",
                            "extra peak MiB", "fwd+bwd ms", "error"], rows), "data": data}


# ---------------------------------------------------------------- 4. edges
def sec_edges():
    h, i = 512, 1536
    rows, data = [], []

    def add(case, result):
        data.append({"case": case, **result})
        rows.append([case, "; ".join(f"{k}={fmt(v)}" for k, v in result.items())])

    torch.manual_seed(SEED)
    base, tiled = make_pair(h, i, torch.float32, shards=4)
    x0 = torch.randn(2, 1000, h, device=DEV)
    dy = torch.randn_like(x0)

    # input that does not require grad, trainable weights (frozen embeddings / first layer of a LoRA stack)
    base.zero_grad(set_to_none=True)
    tiled.zero_grad(set_to_none=True)
    yb = base(x0)
    yb.backward(dy)
    yt = tiled(x0)
    res = {"untiled_out_requires_grad": yb.requires_grad,
           "untiled_dW_down_is_none": base.down_proj.weight.grad is None,
           "tiled_out_requires_grad": yt.requires_grad}
    try:
        yt.backward(dy)
        res["tiled_backward"] = "ok"
    except Exception as exc:
        res["tiled_backward"] = err_text(exc)
    res["tiled_dW_down_is_none"] = tiled.down_proj.weight.grad is None
    add("x.requires_grad=False, weights trainable", res)

    # the output is still produced under no_grad, so a downstream loss gives no weight grads silently
    tiled.zero_grad(set_to_none=True)
    w = torch.nn.Parameter(torch.ones(h, device=DEV))
    loss = (tiled(x0) * w).square().mean()
    loss.backward()
    add("x no grad, downstream param trainable", {
        "loss_backward": "ok", "downstream_w_grad_set": w.grad is not None,
        "mlp_dW_down_is_none": tiled.down_proj.weight.grad is None})

    # dropout in fn: recompute draws a new mask
    drop_mod = LigerSwiGLUMLP(cfg(h, i)).to(DEV)
    drop_mod.load_state_dict(base.state_dict())
    drop_mod.train()

    def drop_fn(m, t):
        return m.down_proj(F.dropout(F.silu(m.gate_proj(t)) * m.up_proj(t), p=0.1, training=True))

    out = {}
    for name, fwd in (("plain", lambda t: drop_fn(drop_mod, t)),
                      ("tiled 1 shard", lambda t: apply_tiled_mlp(drop_fn, drop_mod, t, num_shards=1)),
                      ("checkpoint", lambda t: checkpoint(lambda u: drop_fn(drop_mod, u), t, use_reentrant=False))):
        torch.manual_seed(123)
        out[name] = run_fb(fwd, drop_mod, x0, dy)
    add("dropout p=0.1 inside fn (same seed)", {
        "tiled_Y_eq_plain": bool(torch.equal(out["tiled 1 shard"][0], out["plain"][0])),
        "tiled_dX_rel_vs_plain": rel(out["tiled 1 shard"][1][0], out["plain"][1][0]),
        "tiled_dW_down_rel_vs_plain": rel(out["tiled 1 shard"][1][3], out["plain"][1][3]),
        "checkpoint_Y_eq_plain": bool(torch.equal(out["checkpoint"][0], out["plain"][0])),
        "checkpoint_dX_rel_vs_plain": rel(out["checkpoint"][1][0], out["plain"][1][0])})
    del out, drop_mod

    # fn whose output width differs from the input hidden size
    try:
        x = x0.detach().clone().requires_grad_(True)
        y = apply_tiled_mlp(lambda m, t: m.gate_proj(t), base, x, num_shards=4)
        res = {"forward_shape": str(tuple(y.shape))}
        y.backward(torch.randn_like(y))
        res["backward"] = "ok"
    except Exception as exc:
        res["backward"] = err_text(exc)
    add("fn output width I != hidden H", res)

    # shards > tokens, non-divisible lengths, 2D input
    y_u, g_u = run_fb(base, base, x0, dy)
    for label, n, shape in (("shards=3 on S=1000", 3, None), ("shards=7 on S=1000", 7, None),
                            ("shards=1500 > S=1000", 1500, None), ("shards=5000 > B*S=2000", 5000, None),
                            ("2D [2000, H], shards=6", 6, (2000, h))):
        t = LigerTiledSwiGLUMLP(cfg(h, i), num_shards=n).to(DEV)
        t.load_state_dict(base.state_dict())
        xx = x0.reshape(shape) if shape else x0
        dd = dy.reshape(shape) if shape else dy
        try:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            y, g = run_fb(t, t, xx, dd)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1e3
            add(label, {"Y_rel": rel(y.reshape(y_u.shape), y_u), "dX_rel": rel(g[0].reshape(g_u[0].shape), g_u[0]),
                        "dW_down_rel": rel(g[3], g_u[3]), "fwd_bwd_ms_cold": ms})
        except Exception as exc:
            add(label, {"error": err_text(exc)})
        del t

    # gradient accumulation over two micro-batches
    x1 = torch.randn_like(x0)
    base.zero_grad(set_to_none=True)
    tiled.zero_grad(set_to_none=True)
    for t in (x0, x1):
        base(t).backward(dy)
        tiled(t.detach().clone().requires_grad_(True)).backward(dy)
    add("grad accumulation, 2 micro-batches", {
        "dW_gate_rel": rel(tiled.gate_proj.weight.grad, base.gate_proj.weight.grad),
        "dW_down_rel": rel(tiled.down_proj.weight.grad, base.down_proj.weight.grad)})

    # non-contiguous upstream grad (expand from a sum)
    x = x0.detach().clone().requires_grad_(True)
    tiled.zero_grad(set_to_none=True)
    tiled(x).sum().backward()
    gx_t = x.grad.clone()
    x.grad = None
    base(x).sum().backward()
    add("stride-0 dY from y.sum()", {"dX_rel": rel(gx_t, x.grad)})

    del base, tiled, x0, x1, dy, y_u, g_u
    cleanup()
    return {"table": table(["case", "result"], rows), "data": data}


# ---------------------------------------------------------------- main
def main():
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    t0 = time.time()
    sections = {}
    md = [
        "# 0043 Liger tiled MLP results",
        "",
        f"- GPU: {GPU.get('name')} (torch {GPU.get('torch')}, cuda {GPU.get('cuda')}, triton {triton.__version__})",
        f"- Upstream Liger-Kernel: {upstream_commit()[:12]}",
        f"- Seed: {SEED}",
        "",
    ]
    print("== numerics ==", flush=True)
    sections["numerics"] = sec_numerics()
    md += ["## Numerics vs fp64 (B 1, S 4096, H 2048, I 8192; rel L2)", "", sections["numerics"]["table"], ""]

    print("== memory ==", flush=True)
    sections["memory"] = sec_memory()
    md += ["## Memory / latency vs sequence length (B 1, H 2048, I 8192, bf16)", "",
           "Extra memory is over weights + weight grads + x + dY (allocated after a warm-up step).", "",
           sections["memory"]["table"], "", "### Shard count at S 16384", "",
           sections["memory"]["shard_table"], ""]

    print("== batch ==", flush=True)
    sections["batch"] = sec_batch()
    md += ["## Auto shards `ceil(S / H)` vs batch at 16384 tokens (H 2048, I 8192, bf16)", "",
           sections["batch"]["table"], ""]

    print("== edges ==", flush=True)
    sections["edges"] = sec_edges()
    md += ["## Edges / API (H 512, I 1536, fp32, B 2, S 1000, 4 shards unless noted)", "",
           sections["edges"]["table"], ""]

    elapsed = time.time() - t0
    cleanup()
    payload = {
        "id": "0043",
        "slug": "liger-tiled-mlp",
        "upstream_commit": upstream_commit(),
        "gpu": scrub(GPU),
        "seed": SEED,
        "elapsed_s": round(elapsed, 1),
        "peak_mib": _PEAK_MIB,
        "sections": scrub({k: {kk: vv for kk, vv in v.items() if "table" not in kk} for k, v in sections.items()}),
    }
    (HERE / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md += ["", f"Elapsed: {elapsed:.1f}s. Peak allocated observed: {_PEAK_MIB:.1f} MiB."]
    (HERE / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"done in {elapsed:.1f}s, peak {_PEAK_MIB:.1f} MiB", flush=True)


if __name__ == "__main__":
    main()
