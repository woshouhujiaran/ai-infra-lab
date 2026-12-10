"""Liger-Kernel GRPO loss (`GrpoLossFunction` / `triton_grpo_loss` / `fused_selective_log_softmax`).

The op takes the policy logits `(B, L+1, V)` (one extra position, as TRL's
`logits_to_keep + 1`), streams each row once in the forward to get the
temperature-scaled log-softmax of the sampled token, applies the PPO-style
per-token loss of the selected variant (GRPO / BNPO / DR-GRPO / DAPO / LUSPO
share the clipped surrogate; CISPO, SAPO, VESPO have their own) plus the k3 KL,
and writes `dlogits` in the backward — by default (`inplace=True`) into the
logits storage itself.

1. Numerics vs an fp64 TRL-style reference for every loss type, token- and
   sequence-level (GSPO), delta clipping, bias-corrected KL, vLLM IS ratio,
   on-policy (old_logp=None), against TRL-style eager bf16 (`logits / T` in
   bf16, per-row bf16 log_softmax) and eager fp32 upcast.
2. In-place dlogits: logits clobbered after backward, aliasing with `.grad`,
   an aux loss on the same logits built before / after the GRPO loss,
   retain_graph.
3. `L` (completion length), temperature, beta, eps are `tl.constexpr`: compile
   cost per new value and over a simulated run with varying completion
   lengths, vs a runtime-`L` copy of the same kernels.
4. Latency / peak memory vs TRL-style eager / fp32 eager / torch.compile at
   Qwen3 and Llama-3 vocabularies, plus the no-grad old/ref logp path.
5. API edges: default temperature 0.9, CISPO with the default eps_high,
   logits without the +1 position, strided ids/mask, bool mask, all-masked
   row, vllm ratio shapes, reduce=False.

Liger-Kernel is imported unmodified from the submodule; the runtime-`L`
variant is generated at run time from the upstream source into a temp dir.
"""
import contextlib
import gc
import importlib.util
import json
import math
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LIGER_SRC = ROOT / "upstream" / "Liger-Kernel" / "src"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIGER_SRC))

TMP = Path(tempfile.mkdtemp(prefix="grpo0042_"))
os.environ["TRITON_CACHE_DIR"] = str(TMP / "triton_cache")

from lab import gpu_guard  # noqa: E402

GPU = gpu_guard.acquire()

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import triton  # noqa: E402
from liger_kernel.ops import grpo_loss as G  # noqa: E402
from liger_kernel.ops.grpo_loss import fused_selective_log_softmax  # noqa: E402
from liger_kernel.transformers.grpo_loss import triton_grpo_loss  # noqa: E402

SEED = 0
DEV = "cuda"
BF16 = torch.bfloat16
KERNEL_NAMES = ["_selective_log_softmax_kernel", "_grpo_loss_fwd_kernel", "_grpo_loss_bwd_kernel",
                "_grpo_loss_fwd_kernel_seq", "_grpo_loss_bwd_kernel_seq"]

torch._dynamo.config.recompile_limit = 64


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


def sync_ms(fn):
    torch.cuda.synchronize()
    t = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) * 1e3, out


def n_variants(kernel):
    try:
        return sum(len(v[0]) for v in kernel.device_caches.values())
    except Exception:
        return None


# ---------------------------------------------------------------- runtime-L kernels
def load_runtime_L_module():
    """Upstream grpo_loss.py with every `L: tl.constexpr` turned into a runtime int."""
    src = (LIGER_SRC / "liger_kernel" / "ops" / "grpo_loss.py").read_text(encoding="utf-8")
    n = src.count("    L: tl.constexpr,\n")
    patched = src.replace("    L: tl.constexpr,\n", "    L,\n")
    path = TMP / "grpo_loss_runtime_L.py"
    path.write_text(patched, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("grpo_loss_runtime_L", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, n


RT, RT_N_REPLACED = load_runtime_L_module()


@contextlib.contextmanager
def runtime_L_kernels():
    saved = {k: getattr(G, k) for k in KERNEL_NAMES}
    try:
        for k in KERNEL_NAMES:
            setattr(G, k, getattr(RT, k))
        yield
    finally:
        for k, v in saved.items():
            setattr(G, k, v)


# ---------------------------------------------------------------- references
def logp_ref(logits, ids, T, mode):
    """Per-token log-probs of the sampled ids; logits (B, L+1, V), last position dropped."""
    x = logits[:, :-1, :]
    if mode == "fp64":
        return torch.log_softmax(x.double() / T, -1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    if mode == "fp32":
        return torch.log_softmax(x.float() / T, -1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    if mode == "trl_bf16":
        x = x / T
        rows = [F.log_softmax(r, -1).gather(-1, lab.unsqueeze(-1)).squeeze(-1) for r, lab in zip(x, ids)]
        return torch.stack(rows)
    raise ValueError(mode)


def reduce_loss(ptl, mask, lt, B, L):
    if lt in ("grpo", "sapo"):
        return ((ptl * mask).sum(-1) / mask.sum(-1).clamp(min=1.0)).mean()
    if lt == "bnpo":
        return (ptl * mask).sum() / mask.sum().clamp(min=1.0)
    if lt == "dr_grpo":
        return (ptl * mask).sum() / (B * L)
    if lt in ("dapo", "cispo"):
        return (ptl * mask).sum() / mask.sum().clamp(min=1.0)
    if lt == "luspo":
        return (ptl * mask * mask.sum(-1, keepdim=True)).mean()
    raise ValueError(lt)


def grpo_terms(lp, case, cfg):
    """TRL-style per-token loss, KL, clipped flag from per-token log-probs lp (B, L)."""
    dt = torch.float64 if lp.dtype == torch.float64 else torch.float32
    mask = case["mask"].to(dt)
    adv = case["adv"].to(dt)[:, None]
    old = cfg.get("old", "given")
    old_lp = lp.detach() if old is None else case["old"].to(dt)
    el, eh = cfg.get("eps_low", 0.2), cfg.get("eps_high", 0.28)
    lt = cfg["loss_type"]
    beta = cfg.get("beta", 0.04)
    delta = cfg.get("delta")
    log_ratio = lp - old_lp
    if cfg.get("level", "token") == "sequence":
        log_w = ((log_ratio * mask).sum(-1) / mask.sum(-1).clamp(min=1.0)).unsqueeze(-1)
    else:
        log_w = log_ratio
    coef_1 = torch.exp(log_w)
    if lt == "cispo":
        coef_2 = torch.clamp(coef_1, max=eh).detach()
        ptl = -coef_2 * adv * lp
        clipped = (coef_1 > eh) & (adv > 0)
    elif lt == "sapo":
        tau = torch.where(adv > 0, torch.full_like(adv, 1.0), torch.full_like(adv, 1.05))
        ptl = -(torch.sigmoid(tau * (coef_1 - 1.0)) * 4.0 / tau) * adv
        clipped = torch.zeros_like(coef_1, dtype=torch.bool)
    else:
        coef_2 = torch.clamp(coef_1, 1 - el, 1 + eh)
        c1 = torch.clamp(coef_1, max=delta) if delta is not None else coef_1
        ptl = -torch.minimum(c1 * adv, coef_2 * adv)
        clipped = ((coef_1 < 1 - el) & (adv < 0)) | ((coef_1 > 1 + eh) & (adv > 0))
    ptl = ptl.expand_as(lp)
    clipped = clipped.expand_as(lp)
    if cfg.get("vllm") is not None:
        ptl = ptl * cfg["vllm"].to(dt)
    kl = None
    if beta != 0.0:
        r = case["ref"].to(dt)
        kl = torch.exp(r - lp) - (r - lp) - 1
        if cfg.get("bias_kl"):
            kl = kl * coef_1
        ptl = ptl + beta * kl
    return ptl, kl, clipped.to(dt), mask


def ref_run(case, cfg, mode):
    logits = case["logits"]
    leaf = (logits.double() if mode == "fp64" else logits.detach().clone()).requires_grad_(True)
    lp = logp_ref(leaf, case["ids"], case["T"], mode)
    ptl, kl, clipped, mask = grpo_terms(lp, case, cfg)
    B, L = lp.shape
    loss = reduce_loss(ptl, mask, cfg["loss_type"], B, L)
    (g,) = torch.autograd.grad(loss, leaf)
    msum = mask.sum().clamp(min=1.0)
    kl_mean = float((kl.detach() * mask).sum() / msum) if kl is not None else None
    clip = float((clipped * mask).sum() / msum)
    return float(loss), g, kl_mean, clip


def liger_run(case, cfg, inplace=False, logits=None):
    logits = (case["logits"] if logits is None else logits).detach().clone().requires_grad_(True)
    old = case["old"] if cfg.get("old", "given") is not None else None
    beta = cfg.get("beta", 0.04)
    loss, metrics = triton_grpo_loss(
        logits, old, case["ref"] if beta != 0.0 else None, case["ids"], case["adv"], case["mask"],
        temperature=case["T"], beta=beta, eps_low=cfg.get("eps_low", 0.2), eps_high=cfg.get("eps_high", 0.28),
        inplace=inplace, loss_type=cfg["loss_type"], importance_sampling_level=cfg.get("level", "token"),
        reduce=True, vllm_is_ratio=cfg.get("vllm"), delta=cfg.get("delta"),
        use_bias_correction_kl=cfg.get("bias_kl", False),
    )
    (g,) = torch.autograd.grad(loss, logits)
    kl_mean = float(metrics[0]) if beta != 0.0 else None
    return float(loss), g, kl_mean, float(metrics[-1])


# ---------------------------------------------------------------- inputs
def make_case(B, L, V, T=0.9, logit_scale=2.5, old_noise=0.15, ref_noise=0.3, min_len=40, seed=SEED):
    g = torch.Generator(device=DEV).manual_seed(seed)
    logits = (torch.randn(B, L + 1, V, device=DEV, generator=g) * logit_scale).to(BF16)
    with torch.no_grad():
        probs = torch.softmax(logits[:, :-1].float().reshape(B * L, V) / T, -1)
        ids = torch.multinomial(probs, 1, generator=g).view(B, L)
        del probs
        lp = logp_ref(logits, ids, T, "fp64")
    old = (lp + old_noise * torch.randn(B, L, device=DEV, generator=g, dtype=torch.float64)).float()
    ref = (lp + ref_noise * torch.randn(B, L, device=DEV, generator=g, dtype=torch.float64)).float()
    lengths = torch.randint(min_len, L + 1, (B,), device=DEV, generator=g)
    lengths[0] = L
    mask = (torch.arange(L, device=DEV)[None, :] < lengths[:, None]).long()
    adv = torch.randn(B, device=DEV, generator=g)
    adv = (adv - adv.mean()) / adv.std()
    vllm = torch.rand(B, L, device=DEV, generator=g) + 0.5
    return {"logits": logits, "ids": ids.contiguous(), "old": old, "ref": ref, "mask": mask, "adv": adv,
            "vllm": vllm, "T": T}


# ---------------------------------------------------------------- 1. numerics
def num_configs(case):
    return [
        ("grpo", {"loss_type": "grpo"}),
        ("bnpo", {"loss_type": "bnpo"}),
        ("dr_grpo", {"loss_type": "dr_grpo"}),
        ("dapo", {"loss_type": "dapo"}),
        ("luspo", {"loss_type": "luspo"}),
        ("cispo (eps_high 1.1)", {"loss_type": "cispo", "eps_high": 1.1}),
        ("sapo", {"loss_type": "sapo"}),
        ("dapo beta 0", {"loss_type": "dapo", "beta": 0.0}),
        ("grpo on-policy (old None)", {"loss_type": "grpo", "old": None}),
        ("grpo delta 1.5 (> 1+eps_high)", {"loss_type": "grpo", "delta": 1.5}),
        ("grpo delta 1.1 (< 1+eps_high)", {"loss_type": "grpo", "delta": 1.1}),
        ("grpo bias-corrected KL", {"loss_type": "grpo", "bias_kl": True}),
        ("dapo vllm ratio (B,L)", {"loss_type": "dapo", "vllm": case["vllm"]}),
        ("grpo sequence (GSPO)", {"loss_type": "grpo", "level": "sequence"}),
        ("grpo sequence + delta + bias KL", {"loss_type": "grpo", "level": "sequence", "delta": 1.05,
                                            "bias_kl": True}),
    ]


def sec_numerics():
    B, L, V = 8, 200, 32003
    case = make_case(B, L, V)
    rows, data = [], {}
    for name, cfg in num_configs(case):
        r_loss, r_g, r_kl, r_clip = ref_run(case, cfg, "fp64")
        floor = rel(r_g.to(BF16), r_g)
        entry = {"ref_loss": r_loss, "ref_clip": r_clip, "ref_kl": r_kl, "grad_floor_bf16": floor}
        for mode in ("liger", "trl_bf16", "fp32"):
            try:
                if mode == "liger":
                    loss, g, kl, clip = liger_run(case, cfg)
                else:
                    loss, g, kl, clip = ref_run(case, cfg, mode)
                entry[mode] = {"loss_rel": scalar_rel(loss, r_loss), "grad_rel": rel(g, r_g),
                               "grad_x_floor": rel(g, r_g) / floor if floor else None,
                               "clip_abs": abs(clip - r_clip),
                               "kl_rel": scalar_rel(kl, r_kl) if r_kl is not None else None}
                del g
            except Exception as exc:
                entry[mode] = {"error": err_text(exc)}
        _, g_in, _, _ = liger_run(case, cfg, inplace=True)
        _, g_out, _, _ = liger_run(case, cfg, inplace=False)
        entry["inplace_bit_equal"] = bool(torch.equal(g_in, g_out))
        del g_in, g_out, r_g
        data[name] = entry
        rows.append([name, r_clip, floor,
                     entry["liger"].get("loss_rel"), entry["liger"].get("grad_rel"),
                     entry["trl_bf16"].get("loss_rel"), entry["trl_bf16"].get("grad_rel"),
                     entry["fp32"].get("loss_rel"), entry["fp32"].get("grad_rel"),
                     entry["liger"].get("clip_abs"), entry["liger"].get("kl_rel"), entry["inplace_bit_equal"]])
        cleanup()
    # temperature sweep on GRPO
    t_rows, t_data = [], {}
    for T in (0.6, 1.0, 1.3):
        c = make_case(B, L, V, T=T, seed=SEED + 1)
        cfg = {"loss_type": "grpo"}
        r_loss, r_g, _, _ = ref_run(c, cfg, "fp64")
        floor = rel(r_g.to(BF16), r_g)
        l_loss, l_g, _, _ = liger_run(c, cfg)
        t_loss, t_g, _, _ = ref_run(c, cfg, "trl_bf16")
        t_data[str(T)] = {"floor": floor, "liger_grad": rel(l_g, r_g), "trl_bf16_grad": rel(t_g, r_g),
                          "liger_loss": scalar_rel(l_loss, r_loss), "trl_bf16_loss": scalar_rel(t_loss, r_loss)}
        t_rows.append([T, floor, t_data[str(T)]["liger_loss"], t_data[str(T)]["liger_grad"],
                       t_data[str(T)]["trl_bf16_loss"], t_data[str(T)]["trl_bf16_grad"]])
        del r_g, l_g, t_g, c
        cleanup()
    del case
    cleanup()
    return {
        "table": table(["config", "clip frac", "bf16 grad floor", "Liger loss", "Liger grad", "TRL-bf16 loss",
                        "TRL-bf16 grad", "fp32 loss", "fp32 grad", "Liger clip |d|", "Liger KL rel",
                        "inplace bit-eq"], rows),
        "t_table": table(["T", "bf16 grad floor", "Liger loss", "Liger grad", "TRL-bf16 loss", "TRL-bf16 grad"],
                         t_rows),
        "data": {"configs": data, "temperature": t_data, "shape": [B, L, V]},
    }


# ---------------------------------------------------------------- 2. in-place
def sec_inplace():
    B, L, V, H = 8, 200, 32003, 256
    case = make_case(B, L, V)
    cfg = {"loss_type": "grpo"}
    rows, data = [], {}

    def add(name, d):
        data[name] = d
        rows.append([name, json.dumps(scrub(d))])

    # leaf logits: clobbered + aliasing
    logits = case["logits"].detach().clone().requires_grad_(True)
    before = logits.detach().clone()
    loss, _ = triton_grpo_loss(logits, case["old"], case["ref"], case["ids"], case["adv"], case["mask"],
                               temperature=case["T"], beta=0.04, eps_low=0.2, eps_high=0.28, loss_type="grpo",
                               reduce=True)
    loss.backward()
    add("leaf logits after backward (default inplace=True)", {
        "frac_changed": float((logits.detach() != before).float().mean()),
        "max_abs_logits_after": float(logits.detach().abs().max()),
        "grad_shares_storage_with_logits": logits.grad.data_ptr() == logits.data_ptr(),
    })
    del logits, before, loss

    # non-leaf logits from an LM head; aux z-loss on the same logits before / after the GRPO loss
    g = torch.Generator(device=DEV).manual_seed(SEED + 2)
    hidden0 = torch.randn(B, L + 1, H, device=DEV, generator=g).to(BF16)
    w0 = (torch.randn(V, H, device=DEV, generator=g) * (2.5 / H**0.5)).to(BF16)

    def head_run(inplace, aux="none", retain_twice=False, entropy_after=False):
        h = hidden0.clone().requires_grad_(True)
        w = w0.clone().requires_grad_(True)
        logits = h @ w.t()
        terms = []
        if aux == "before":
            terms.append(1e-3 * torch.logsumexp(logits, -1).float().pow(2).mean())
        loss, _ = triton_grpo_loss(logits, case["old"], case["ref"], case["ids"], case["adv"], case["mask"],
                                   temperature=case["T"], beta=0.04, eps_low=0.2, eps_high=0.28,
                                   loss_type="grpo", reduce=True, inplace=inplace)
        terms.append(loss)
        if aux == "after":
            terms.append(1e-3 * torch.logsumexp(logits, -1).float().pow(2).mean())
        total = sum(terms)
        ent_before = None
        if entropy_after:
            with torch.no_grad():
                p = torch.softmax(logits.float(), -1)
                ent_before = float(-(p * torch.log(p.clamp_min(1e-30))).sum(-1).mean())
                del p
        if retain_twice:
            g1 = torch.autograd.grad(total, [h, w], retain_graph=True)
            g2 = torch.autograd.grad(total, [h, w])
            return g1, g2
        gh, gw = torch.autograd.grad(total, [h, w])
        if entropy_after:
            with torch.no_grad():
                p = torch.softmax(logits.float(), -1)
                ent_after = float(-(p * torch.log(p.clamp_min(1e-30))).sum(-1).mean())
            return gh, gw, ent_before, ent_after
        return gh, gw

    for aux in ("none", "before", "after"):
        ref_h, ref_w = head_run(False, aux)
        in_h, in_w = head_run(True, aux)
        add(f"LM head + GRPO, aux z-loss {aux}: inplace=True vs False", {
            "dhidden_rel": rel(in_h, ref_h), "dW_rel": rel(in_w, ref_w)})
        del ref_h, ref_w, in_h, in_w
    gh, gw, e0, e1 = head_run(True, "none", entropy_after=True)
    add("entropy of logits read after backward (inplace=True)", {"before": e0, "after": e1})
    del gh, gw
    for inplace in (False, True):
        g1, g2 = head_run(inplace, "none", retain_twice=True)
        add(f"retain_graph second backward, inplace={inplace}", {
            "dhidden_rel_2nd_vs_1st": rel(g2[0], g1[0]), "dW_rel_2nd_vs_1st": rel(g2[1], g1[1])})
        del g1, g2
    del case, hidden0, w0
    cleanup()
    return {"table": table(["case", "result"], rows), "data": data}


# ---------------------------------------------------------------- 3. constexpr recompiles
def grpo_step(B, L, V, T=0.9, beta=0.04, eps_high=0.28, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    logits = torch.randn(B, L + 1, V, device=DEV, generator=g, dtype=BF16).mul_(2).requires_grad_(True)
    ids = torch.randint(0, V, (B, L), device=DEV, generator=g)
    old = torch.randn(B, L, device=DEV, generator=g) * 0.1 - 10
    ref = torch.randn(B, L, device=DEV, generator=g) * 0.1 - 10
    mask = torch.ones(B, L, device=DEV, dtype=torch.long)
    adv = torch.randn(B, device=DEV, generator=g)

    def run():
        loss, _ = triton_grpo_loss(logits, old, ref if beta != 0.0 else None, ids, adv, mask, temperature=T,
                                   beta=beta, eps_low=0.2, eps_high=eps_high, loss_type="grpo", reduce=True)
        (gr,) = torch.autograd.grad(loss, logits)
        return gr

    return run


def kernel_counts(mod):
    return {k: n_variants(getattr(mod, k)) for k in ("_grpo_loss_fwd_kernel", "_grpo_loss_bwd_kernel")}


def sec_recompile():
    B, V = 4, 32000
    lengths = [128, 129, 200, 256, 333, 512, 777]
    sweep_rows, sweep = [], {}
    for label, ctx in (("upstream (L constexpr)", contextlib.nullcontext), ("runtime L", runtime_L_kernels)):
        with ctx():
            for L in lengths:
                run = grpo_step(B, L, V)
                before = kernel_counts(G)
                cold, _ = sync_ms(run)
                new = {k: v - before[k] for k, v in kernel_counts(G).items()}
                sweep[f"{label}|{L}"] = {"cold_ms": cold, "new_variants": new}
                sweep_rows.append([label, L, cold, new["_grpo_loss_fwd_kernel"], new["_grpo_loss_bwd_kernel"]])
                del run
        cleanup()

    warm_rows, warm = [], {}
    for Vw in (32000, 151936):
        for L in (256, 333, 777):
            for label, ctx in (("upstream", contextlib.nullcontext), ("runtime L", runtime_L_kernels)):
                with ctx():
                    run = grpo_step(B, L, Vw)
                    for _ in range(3):
                        sync_ms(run)
                    ms = statistics.median([sync_ms(run)[0] for _ in range(10)])
                    warm[f"{Vw}|{L}|{label}"] = ms
                    del run
            warm_rows.append([Vw, L, warm[f"{Vw}|{L}|upstream"], warm[f"{Vw}|{L}|runtime L"]])
            cleanup()

    # other constexpr scalars on the upstream kernels
    sc_rows, sc = [], {}
    for name, kw in (("baseline T 0.9 beta 0.04", {}), ("temperature 1.0", {"T": 1.0}),
                     ("temperature 0.9000001", {"T": 0.9000001}), ("beta 0.05", {"beta": 0.05}),
                     ("beta 0.0", {"beta": 0.0}), ("eps_high 0.3", {"eps_high": 0.3})):
        run = grpo_step(B, 256, V, **kw)
        before = kernel_counts(G)
        cold, _ = sync_ms(run)
        new = {k: v - before[k] for k, v in kernel_counts(G).items()}
        sc[name] = {"cold_ms": cold, "new_variants": new}
        sc_rows.append([name, cold, new["_grpo_loss_fwd_kernel"], new["_grpo_loss_bwd_kernel"]])
        del run
    cleanup()

    # simulated training: varying max completion length per step, Qwen3 vocab, temperature 1.0 so both
    # variants start without cached binaries
    rng = random.Random(SEED)
    Vq, Bq, steps = 151936, 4, 24
    seq = [rng.randint(64, 512) for _ in range(steps)]
    sim = {"lengths": seq, "B": Bq, "V": Vq}
    sim_rows = []
    for label, ctx in (("upstream (L constexpr)", contextlib.nullcontext), ("runtime L", runtime_L_kernels)):
        with ctx():
            passes = []
            for p in range(2):
                total = 0.0
                for i, L in enumerate(seq):
                    run = grpo_step(Bq, L, Vq, T=1.0, seed=i)
                    t, gr = sync_ms(run)
                    total += t
                    del run, gr
                passes.append(total)
            counts = kernel_counts(G)
        sim[label] = {"first_pass_ms": passes[0], "cached_pass_ms": passes[1],
                      "compile_overhead_ms": passes[0] - passes[1], **counts}
        sim_rows.append([label, passes[0] / 1e3, passes[1] / 1e3, (passes[0] - passes[1]) / 1e3,
                         counts["_grpo_loss_fwd_kernel"], counts["_grpo_loss_bwd_kernel"]])
        cleanup()

    # runtime-L kernels give identical results
    case = make_case(8, 200, 32003)
    _, g_up, _, _ = liger_run(case, {"loss_type": "grpo"})
    with runtime_L_kernels():
        _, g_rt, _, _ = liger_run(case, {"loss_type": "grpo"})
        _, g_rt_seq, _, _ = liger_run(case, {"loss_type": "grpo", "level": "sequence"})
    _, g_up_seq, _, _ = liger_run(case, {"loss_type": "grpo", "level": "sequence"})
    identical = {"token": bool(torch.equal(g_up, g_rt)), "sequence": bool(torch.equal(g_up_seq, g_rt_seq))}
    del case, g_up, g_rt, g_rt_seq, g_up_seq
    cleanup()
    return {
        "sweep_table": table(["kernels", "L", "first call ms", "new fwd variants", "new bwd variants"],
                             sweep_rows),
        "warm_table": table(["V", "L", "upstream warm ms", "runtime L warm ms"], warm_rows),
        "scalar_table": table(["upstream, L 256", "first call ms", "new fwd variants", "new bwd variants"],
                              sc_rows),
        "sim_table": table(["kernels", "first pass s", "cached pass s", "compile overhead s", "fwd variants",
                            "bwd variants"], sim_rows),
        "data": {"sweep": sweep, "warm": warm, "scalars": sc, "sim": sim, "runtime_L_identical": identical,
                 "constexpr_L_replaced": RT_N_REPLACED},
    }


# ---------------------------------------------------------------- 4. perf / memory
def perf_inputs(B, L, V, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    logits = torch.randn(B, L + 1, V, device=DEV, generator=g, dtype=BF16).mul_(2)
    ids = torch.randint(0, V, (B, L), device=DEV, generator=g)
    old = torch.randn(B, L, device=DEV, generator=g) * 0.1 - 10
    ref = torch.randn(B, L, device=DEV, generator=g) * 0.1 - 10
    lengths = torch.randint(L // 2, L + 1, (B,), device=DEV, generator=g)
    mask = (torch.arange(L, device=DEV)[None, :] < lengths[:, None]).long()
    adv = torch.randn(B, device=DEV, generator=g)
    return {"logits": logits, "ids": ids, "old": old, "ref": ref, "mask": mask, "adv": adv, "T": 1.0}


def eager_loss(logits, ids, old, ref, adv, mask, mode):
    lp = logp_ref(logits, ids, 1.0, mode)
    case = {"old": old, "ref": ref, "adv": adv, "mask": mask}
    ptl, _, _, m = grpo_terms(lp, case, {"loss_type": "dapo"})
    return reduce_loss(ptl, m, "dapo", *lp.shape)


_COMPILED = torch.compile(lambda *a: eager_loss(*a, "fp32"), dynamic=False)


def perf_variant(inp, variant):
    logits = inp["logits"].requires_grad_(True)
    args = (inp["ids"], inp["old"], inp["ref"], inp["adv"], inp["mask"])

    def run():
        if variant.startswith("liger"):
            loss, _ = triton_grpo_loss(logits, inp["old"], inp["ref"], inp["ids"], inp["adv"], inp["mask"],
                                       temperature=1.0, beta=0.04, eps_low=0.2, eps_high=0.28,
                                       loss_type="dapo", reduce=True, inplace=(variant == "liger inplace"))
        elif variant == "TRL-style bf16 eager":
            loss = eager_loss(logits, *args, "trl_bf16")
        elif variant == "fp32 eager":
            loss = eager_loss(logits, *args, "fp32")
        else:
            loss = _COMPILED(logits, *args)
        (gr,) = torch.autograd.grad(loss, logits)
        return gr

    return logits, run


def logp_variant(inp, variant):
    logits = inp["logits"]

    def run():
        with torch.no_grad():
            if variant == "fused_selective_log_softmax":
                return fused_selective_log_softmax(logits, inp["ids"], 1.0, inp["mask"])
            if variant == "TRL-style bf16 rows":
                return logp_ref(logits, inp["ids"], 1.0, "trl_bf16")
            return logp_ref(logits, inp["ids"], 1.0, "fp32")

    return run


def measure(run, iters=7):
    torch.cuda.synchronize()
    out = run()
    del out
    torch.cuda.synchronize()
    cleanup()
    base = torch.cuda.memory_allocated()
    times = []
    for _ in range(iters):
        t, out = sync_ms(run)
        times.append(t)
        del out
    peak = (torch.cuda.max_memory_allocated() - base) / 2**20
    return statistics.median(times), peak


def sec_perf():
    shapes = [("Qwen3 V151936", 8, 256, 151936), ("Qwen3 V151936", 8, 512, 151936),
              ("Qwen3 V151936", 16, 512, 151936), ("Llama3 V128256", 8, 512, 128256)]
    variants = ["liger inplace", "liger inplace=False", "TRL-style bf16 eager", "fp32 eager",
                "fp32 torch.compile"]
    rows, data = [], {}
    for label, B, L, V in shapes:
        logits_mib = B * (L + 1) * V * 2 / 2**20
        for v in variants:
            key = f"{label} B{B} L{L}|{v}"
            inp = logits = run = None
            try:
                inp = perf_inputs(B, L, V)
                logits, run = perf_variant(inp, v)
                ms, peak = measure(run)
                data[key] = {"ms": ms, "extra_peak_mib": peak, "logits_mib": logits_mib}
            except torch.OutOfMemoryError:
                data[key] = {"ms": None, "extra_peak_mib": None, "oom": True, "logits_mib": logits_mib}
            except Exception as exc:
                data[key] = {"error": err_text(exc)}
            inp = logits = run = None
            cleanup()
            d = data[key]
            rows.append([f"{label} B{B} L{L}", logits_mib, "fwd+bwd", v,
                         "OOM" if d.get("oom") else d.get("ms", d.get("error")), d.get("extra_peak_mib")])
        for v in ("fused_selective_log_softmax", "TRL-style bf16 rows", "fp32 upcast"):
            key = f"{label} B{B} L{L}|logp {v}"
            inp = None
            try:
                inp = perf_inputs(B, L, V)
                ms, peak = measure(logp_variant(inp, v))
                data[key] = {"ms": ms, "extra_peak_mib": peak}
            except torch.OutOfMemoryError:
                data[key] = {"ms": None, "oom": True}
            inp = None
            cleanup()
            d = data[key]
            rows.append([f"{label} B{B} L{L}", logits_mib, "no-grad logp", v,
                         "OOM" if d.get("oom") else d.get("ms"), d.get("extra_peak_mib")])
    return {"table": table(["shape", "logits MiB", "path", "variant", "median ms", "extra peak MiB"], rows),
            "data": data}


# ---------------------------------------------------------------- 5. edges
def sec_edges():
    B, L, V = 8, 200, 32003
    case = make_case(B, L, V, T=1.0)
    rows, data = [], {}

    def add(name, d):
        data[name] = d
        rows.append([name, json.dumps(scrub(d))])

    lp1 = logp_ref(case["logits"], case["ids"], 1.0, "fp64")
    m = case["mask"].bool()
    default_lp = fused_selective_log_softmax(case["logits"].contiguous(), case["ids"], mask=case["mask"])
    add("fused_selective_log_softmax default temperature (0.9) vs T=1", {
        "rel_err_masked": rel(default_lp[m], lp1[m]),
        "mean_logp_T1": float(lp1[m].mean()), "mean_logp_default": float(default_lp[m].mean())})
    lp_t1 = fused_selective_log_softmax(case["logits"], case["ids"], 1.0, case["mask"])
    add("fused_selective_log_softmax T=1 vs fp64", {
        "rel_err_masked": rel(lp_t1[m], lp1[m]), "masked_positions_value": float(lp_t1[~m].abs().max())})
    # full prompt+completion ids are sliced to the last L inside fused_selective_log_softmax
    prompt = torch.randint(0, V, (B, 37), device=DEV)
    full_ids = torch.cat([prompt, case["ids"]], 1)
    full_mask = torch.cat([torch.ones_like(prompt), case["mask"]], 1)
    lp_full = fused_selective_log_softmax(case["logits"], full_ids, 1.0, full_mask)
    add("fused_selective_log_softmax with prompt+completion ids/mask", {"bit_equal": bool(torch.equal(lp_full, lp_t1))})

    # CISPO with the wrapper's default eps_high=0.4 (CISPO treats eps_high as the raw ratio cap)
    base_cfg = dict(temperature=1.0, beta=0.0, eps_low=0.2, reduce=False)
    out = triton_grpo_loss(case["logits"].clone(), case["old"], None, case["ids"], case["adv"], case["mask"],
                           loss_type="cispo", **base_cfg)
    add("cispo with default eps_high 0.4: clipped-token fraction", {
        "is_clipped_frac": float((out[2] * case["mask"]).sum() / case["mask"].sum())})
    out = triton_grpo_loss(case["logits"].clone(), case["old"], None, case["ids"], case["adv"], case["mask"],
                           loss_type="cispo", eps_high=5.0, **base_cfg)
    add("cispo eps_high 5.0: clipped-token fraction", {
        "is_clipped_frac": float((out[2] * case["mask"]).sum() / case["mask"].sum())})

    cfg = {"loss_type": "grpo", "beta": 0.0}
    r_loss, r_g, _, _ = ref_run(case, cfg, "fp64")

    # logits passed without the extra position: (B, L, V) instead of (B, L+1, V)
    short = case["logits"][:, :L].contiguous()
    try:
        loss, metrics = triton_grpo_loss(short.clone().requires_grad_(True), case["old"][:, :L - 1].contiguous(),
                                         None, case["ids"], case["adv"], case["mask"], temperature=1.0, beta=0.0,
                                         loss_type="grpo", reduce=True)
        add("logits (B, L, V) with ids/mask (B, L): no +1 position", {"ran": True, "loss": float(loss),
                                                                     "ref_loss_intended": r_loss})
    except Exception as exc:
        add("logits (B, L, V) with ids/mask (B, L): no +1 position", {"error": err_text(exc)})
    # per-row alignment check: drop the last completion token so (B, L, V) is the "right" logits
    sub = {**case, "logits": short, "ids": case["ids"][:, :L - 1].contiguous(),
           "old": case["old"][:, :L - 1].contiguous(), "mask": case["mask"][:, :L - 1].contiguous()}
    sr_loss, _, _, _ = ref_run(sub, cfg, "fp64")
    try:
        # on-policy CISPO with a huge cap: per-token loss = -A * logp, so logp can be read back per row
        out = triton_grpo_loss(short.clone(), None, None, case["ids"], case["adv"], None, temperature=1.0,
                               beta=0.0, eps_high=1e9, loss_type="cispo", reduce=False)
        lp_wrong = -out[0] / case["adv"][:, None]
        lp_right = logp_ref(short, sub["ids"], 1.0, "fp64")
        per_row = [rel(lp_wrong[b], lp_right[b]) for b in range(B)]
        add("  ... per-row logp error when ids keep L columns (rows 0..7)", {"rel": per_row,
                                                                           "ref_loss_L-1": sr_loss})
        del out
    except Exception as exc:
        add("  ... per-row logp error when ids keep L columns (rows 0..7)", {"error": err_text(exc)})

    # strided completion ids / mask (slices of prompt+completion tensors)
    try:
        triton_grpo_loss(case["logits"].clone().requires_grad_(True), case["old"], None, full_ids[:, -L:],
                         case["adv"], case["mask"], temperature=1.0, beta=0.0, loss_type="grpo", reduce=True)
        add("completion_ids = full_ids[:, -L:] (strided)", {"ran": True})
    except Exception as exc:
        add("completion_ids = full_ids[:, -L:] (strided)", {"error": err_text(exc)})
    try:
        triton_grpo_loss(case["logits"].clone().requires_grad_(True), case["old"], None, case["ids"],
                         case["adv"], full_mask[:, -L:], temperature=1.0, beta=0.0, loss_type="grpo", reduce=True)
        add("completion_mask = full_mask[:, -L:] (strided)", {"ran": True})
    except Exception as exc:
        add("completion_mask = full_mask[:, -L:] (strided)", {"error": err_text(exc)})

    # bool / float mask, (B,1) advantages, vllm ratio shapes
    base = liger_run(case, cfg)
    for name, c in (("bool mask", {**case, "mask": case["mask"].bool()}),
                    ("float mask", {**case, "mask": case["mask"].float()}),
                    ("advantages (B,1)", {**case, "adv": case["adv"][:, None].contiguous()})):
        try:
            res = liger_run(c, cfg)
            add(name, {"loss_rel_vs_long_mask": scalar_rel(res[0], base[0]), "grad_bit_equal": bool(torch.equal(res[1], base[1]))})
        except Exception as exc:
            add(name, {"error": err_text(exc)})
    vr = case["vllm"][:, :1].contiguous()
    v_ref = ref_run(case, {"loss_type": "dapo", "beta": 0.0, "vllm": vr}, "fp64")
    for name, v in (("vllm (B,)", vr[:, 0].contiguous()), ("vllm (B,1)", vr), ("vllm (B,L) broadcast", vr.expand(B, L).contiguous())):
        try:
            res = liger_run(case, {"loss_type": "dapo", "beta": 0.0, "vllm": v})
            add(name, {"loss_rel": scalar_rel(res[0], v_ref[0]), "grad_rel": rel(res[1], v_ref[1])})
        except Exception as exc:
            add(name, {"error": err_text(exc)})

    # all-masked row
    m0 = case["mask"].clone()
    m0[1] = 0
    c0 = {**case, "mask": m0}
    res = liger_run(c0, cfg)
    rr = ref_run(c0, cfg, "fp64")
    add("one all-masked row (grpo)", {"loss_rel": scalar_rel(res[0], rr[0]), "grad_rel": rel(res[1], rr[1]),
                                      "row_grad_max": float(res[1][1].abs().max())})
    m_all = torch.zeros_like(case["mask"])
    res = liger_run({**case, "mask": m_all}, {"loss_type": "dapo", "beta": 0.0})
    add("all tokens masked (dapo)", {"loss": res[0], "grad_max": float(res[1].abs().max())})

    # reduce=False + manual reduction equals reduce=True
    lg = case["logits"].clone().requires_grad_(True)
    ptl, _, _ = triton_grpo_loss(lg, case["old"], None, case["ids"], case["adv"], case["mask"], temperature=1.0,
                                 beta=0.0, eps_high=0.28, loss_type="grpo", reduce=False, inplace=False)
    manual = reduce_loss(ptl, case["mask"].float(), "grpo", B, L)
    (gm,) = torch.autograd.grad(manual, lg)
    add("reduce=False + manual grpo reduction", {"loss_rel": scalar_rel(float(manual), r_loss), "grad_rel": rel(gm, r_g)})

    # luspo: reduce=True backward builds dloss as (B, 1) and the kernel indexes it with (B, L) strides
    lcfg = {"loss_type": "luspo", "beta": 0.0}
    l_ref = ref_run(case, lcfg, "fp64")
    grads = [liger_run(case, lcfg)[1] for _ in range(2)]
    add("luspo reduce=True backward", {
        "grad_rel": rel(grads[0], l_ref[1]), "grad_finite_frac": float(torch.isfinite(grads[0]).float().mean()),
        "two_runs_bit_equal": bool(torch.equal(grads[0], grads[1]))})
    lg = case["logits"].clone().requires_grad_(True)
    ptl, _, _ = triton_grpo_loss(lg, case["old"], None, case["ids"], case["adv"], case["mask"], temperature=1.0,
                                 beta=0.0, eps_high=0.28, loss_type="luspo", reduce=False, inplace=False)
    manual = reduce_loss(ptl, case["mask"].float(), "luspo", B, L)
    (gm,) = torch.autograd.grad(manual, lg)
    add("luspo reduce=False + manual reduction", {"loss_rel": scalar_rel(float(manual), l_ref[0]),
                                                  "grad_rel": rel(gm, l_ref[1])})
    del grads, gm, lg, ptl

    # temperature 0
    try:
        res = liger_run({**case, "T": 0.0}, cfg)
        add("temperature 0", {"loss": res[0], "grad_finite_frac": float(torch.isfinite(res[1]).float().mean())})
    except Exception as exc:
        add("temperature 0", {"error": err_text(exc)})

    del case, r_g
    cleanup()
    return {"table": table(["case", "result"], rows), "data": data}


# ---------------------------------------------------------------- main
def main():
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    random.seed(SEED)
    t0 = time.time()
    sections = {}
    md = [
        "# 0042 Liger GRPO loss results",
        "",
        f"- GPU: {GPU.get('name')} (torch {GPU.get('torch')}, cuda {GPU.get('cuda')}, triton {triton.__version__})",
        f"- Upstream Liger-Kernel: {upstream_commit()[:12]}",
        f"- Triton cache: fresh temp dir per run; runtime-L copy replaces {RT_N_REPLACED} `L: tl.constexpr`",
        f"- Seed: {SEED}",
        "",
    ]

    print("== numerics ==", flush=True)
    sections["numerics"] = sec_numerics()
    md += ["## Numerics vs fp64 (B 8, L 200, V 32003, bf16 logits, T 0.9, beta 0.04, eps 0.2/0.28; rel L2)", "",
           sections["numerics"]["table"], "", "### Temperature (grpo)", "", sections["numerics"]["t_table"], ""]

    print("== inplace ==", flush=True)
    sections["inplace"] = sec_inplace()
    md += ["## In-place dlogits", "", sections["inplace"]["table"], ""]

    print("== recompile ==", flush=True)
    sections["recompile"] = sec_recompile()
    md += ["## constexpr L: first-call cost per completion length (B 4, V 32000, fwd+bwd)", "",
           sections["recompile"]["sweep_table"], "", "### Warm fwd+bwd (B 4, median of 10)", "",
           sections["recompile"]["warm_table"], "", "### Other constexpr scalars", "",
           sections["recompile"]["scalar_table"], "",
           "### Simulated run: 24 steps, max completion length uniform in [64, 512], B 4, V 151936", "",
           sections["recompile"]["sim_table"], "",
           f"Runtime-L results bit-identical to upstream: {sections['recompile']['data']['runtime_L_identical']}", ""]

    print("== edges ==", flush=True)
    sections["edges"] = sec_edges()
    md += ["## Edges / API", "", sections["edges"]["table"], ""]

    print("== perf ==", flush=True)
    sections["perf"] = sec_perf()
    md += ["## Latency / memory (bf16 logits, dapo, beta 0.04, T 1; extra peak excludes the logits)", "",
           sections["perf"]["table"], ""]

    elapsed = time.time() - t0
    cleanup()
    payload = {
        "id": "0042",
        "slug": "liger-grpo-loss",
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
