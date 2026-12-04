"""Simulated (fake) weight quantization of a Qwen2.5 model with RTN, GPTQ or AWQ.

All three methods share the same quantization grid: asymmetric min-max, groups of 128
input channels, `bits` bits. After quantizing, the weights are stored back in FP16
("dequantized"), so every model is evaluated by the same vLLM script and 3-bit works
for every method. Accuracy equals that of a real quantized model with the same grid.

Usage:
    python quantize.py --model Qwen/Qwen2.5-1.5B-Instruct --method gptq --bits 3 \
        --source S1 --seed 0 --out /kaggle/tmp/qmodel

Calibration sources (all packed into nsamples sequences of seqlen tokens, so every
source gives the same token budget, 128 x 512 = 65,536 tokens by default):
    S1  WikiText2 (generic text), random windows
    S2  GSM8K train with the dataset's own solutions
    S3  self-generated correct reasoning   (--pool file, built on Day 3)
    S4  self-generated incorrect reasoning (--pool file, built on Day 3)

Self-check: for every linear layer, the script prints the relative output error of
the method and of plain RTN on held calibration tokens. GPTQ and AWQ should be lower
than RTN (ratio < 1). If they are not, something is wrong.
"""
import argparse, json, math, os, random, re, time

import torch
import torch.nn as nn

PROMPT_SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."
LINEARS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
           "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
# AWQ searches one scale per group of layers that read the same input
AWQ_GROUPS = [["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
              ["self_attn.o_proj"], ["mlp.gate_proj", "mlp.up_proj"], ["mlp.down_proj"]]


# ---------------------------------------------------------------- quantization grid
def minmax_params(w, bits):
    """Asymmetric min-max scale and zero point per row of w ([out, n])."""
    maxq = 2 ** bits - 1
    wmin = w.min(dim=1).values.clamp(max=0)
    wmax = w.max(dim=1).values.clamp(min=0)
    scale = ((wmax - wmin) / maxq).clamp(min=1e-8)
    zero = torch.round(-wmin / scale)
    return scale, zero, maxq


def qdq(w, scale, zero, maxq):
    """Quantize then dequantize; scale/zero broadcast over the last dim."""
    q = torch.clamp(torch.round(w / scale) + zero, 0, maxq)
    return (q - zero) * scale


def rtn(W, bits, group):
    """Round-to-nearest, per group of `group` input channels."""
    out, cols = W.shape
    Wg = W.float().reshape(out, cols // group, group)
    flat = Wg.reshape(-1, group)
    scale, zero, maxq = minmax_params(flat, bits)
    return qdq(flat, scale[:, None], zero[:, None], maxq).reshape(out, cols)


def gptq(W, H, bits, group, percdamp=0.01):
    """GPTQ (Frantar et al., 2023): quantize columns one at a time and use the inverse
    Hessian H^-1 (H = 2XX^T) to push each column's rounding error onto later columns.
    Lazy batch updates over blocks of `group` columns, scale/zero fixed per group."""
    W = W.float().clone()
    H = H.clone()
    cols = W.shape[1]
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    diag = torch.arange(cols, device=W.device)
    damp = percdamp * torch.mean(torch.diag(H))
    for _ in range(5):  # increase damping if H is not positive definite
        try:
            Hd = H.clone()
            Hd[diag, diag] += damp
            L = torch.linalg.cholesky(Hd)
            Hinv = torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True)
            break
        except RuntimeError:
            damp *= 10
    else:
        raise RuntimeError("Cholesky failed even with strong damping")

    Q = torch.zeros_like(W)
    block = group
    for i1 in range(0, cols, block):
        i2 = min(i1 + block, cols)
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        scale, zero, maxq = minmax_params(W1, bits)  # this block = one quantization group
        for i in range(i2 - i1):
            w = W1[:, i]
            d = Hinv1[i, i]
            q = qdq(w, scale, zero, maxq)
            Q1[:, i] = q
            err = (w - q) / d
            W1[:, i:] -= err.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err
        Q[:, i1:i2] = Q1
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return Q


def awq_search(Ws, x_mean, X, bits, group, n_grid=20):
    """AWQ (Lin et al., 2024): scale input channels by s = s_X^alpha before quantizing,
    alpha in {0, 1/20, ..., 19/20}, keeping the alpha with the lowest output error.
    Simulated form: W_q = Q(W * s) / s, equal to folding 1/s into the previous op."""
    Xf = X.float()
    refs = [Xf @ W.float().T for W in Ws]
    best = (float("inf"), None)
    for i in range(n_grid):
        alpha = i / n_grid
        s = x_mean.pow(alpha).clamp(min=1e-4)
        s = s / (s.max() * s.min()).sqrt()
        loss = 0.0
        for W, ref in zip(Ws, refs):
            Wq = rtn(W.float() * s, bits, group) / s
            loss += (Xf @ Wq.T - ref).pow(2).mean().item()
        if loss < best[0]:
            best = (loss, s)
    s = best[1]
    return [rtn(W.float() * s, bits, group) / s for W in Ws]


def rel_err(X, W, Wq):
    Xf = X.float()
    ref = Xf @ W.float().T
    return ((Xf @ Wq.float().T - ref).norm() / ref.norm()).item()


# ---------------------------------------------------------------- calibration data
def pack(token_lists, nsamples, seqlen):
    flat = [t for ids in token_lists for t in ids]
    need = nsamples * seqlen
    if len(flat) < need:
        raise ValueError(f"Only {len(flat)} calibration tokens, need {need}")
    return [torch.tensor(flat[i * seqlen:(i + 1) * seqlen]).unsqueeze(0) for i in range(nsamples)]


def chat_example(tok, question, answer):
    msgs = [{"role": "user", "content": f"{question}\n{PROMPT_SUFFIX}"},
            {"role": "assistant", "content": answer}]
    return tok(tok.apply_chat_template(msgs, tokenize=False), add_special_tokens=False).input_ids


def clean_gsm8k(solution):
    body, final = solution.split("####")
    body = re.sub(r"<<[^>]*>>", "", body).strip()
    return f"{body}\nThe final answer is \\boxed{{{final.strip()}}}."


def calibration(tok, source, seed, nsamples, seqlen, pool=None):
    from datasets import load_dataset
    rng = random.Random(seed)
    if source == "S1":
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        ids = tok("\n\n".join(ds["text"]), add_special_tokens=False).input_ids
        starts = [rng.randint(0, len(ids) - seqlen - 1) for _ in range(nsamples)]
        return [torch.tensor(ids[s:s + seqlen]).unsqueeze(0) for s in starts]
    if source == "S2":
        ds = load_dataset("openai/gsm8k", "main", split="train")
        rows = list(zip(ds["question"], ds["answer"]))
        rng.shuffle(rows)
        return pack([chat_example(tok, q, clean_gsm8k(a)) for q, a in rows], nsamples, seqlen)
    if source in ("S3", "S4"):
        rows = [json.loads(l) for l in open(pool)]
        rng.shuffle(rows)  # same seed + same pool order = same problems for S3 and S4
        return pack([chat_example(tok, r["question"], r["response"]) for r in rows],
                    nsamples, seqlen)
    raise ValueError(source)


# ---------------------------------------------------------------- layer-by-layer pass
class Catcher(nn.Module):
    """Stands in for layer 0 to capture its inputs, then stops the forward pass."""
    def __init__(self, layer, store):
        super().__init__()
        self.layer, self.store = layer, store

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.layer, name)

    def forward(self, *args, **kwargs):
        hidden = args[0] if args else kwargs.pop("hidden_states")
        self.store["inps"].append(hidden)
        self.store["kwargs"] = kwargs
        raise ValueError("captured")


def get_module(layer, name):
    for part in name.split("."):
        layer = getattr(layer, part)
    return layer


@torch.no_grad()
def quantize_model(model, samples, method, bits, group, dev):
    layers = model.model.layers
    store = {"inps": [], "kwargs": None}
    layers[0] = Catcher(layers[0], store)
    for s in samples:
        try:
            model(s.to(dev), use_cache=False)
        except ValueError:
            pass
    layers[0] = layers[0].layer
    inps, kw = store["inps"], store["kwargs"]
    log = []
    gen = torch.Generator().manual_seed(0)

    def run(layer, xs):
        outs = []
        for x in xs:
            o = layer(x, **kw)
            outs.append(o[0] if isinstance(o, (tuple, list)) else o)
        return outs

    for li, layer in enumerate(layers):
        if method == "rtn":
            for name in LINEARS:
                m = get_module(layer, name)
                m.weight.data = rtn(m.weight.data, bits, group).to(m.weight.dtype)
            inps = run(layer, inps)
            continue

        stats = {}
        def hook(name):
            def f(mod, inp, out):
                x = inp[0].reshape(-1, inp[0].shape[-1])
                st = stats.setdefault(name, {"n": 0, "H": None, "abs": 0, "X": []})
                idx = torch.randint(0, x.shape[0], (32,), generator=gen).to(x.device)
                st["X"].append(x[idx].clone())  # held tokens for loss and self-check
                n = x.shape[0]
                if method == "gptq":
                    xf = x.float()
                    if st["H"] is None:
                        st["H"] = torch.zeros(x.shape[1], x.shape[1], device=x.device)
                    st["H"] *= st["n"] / (st["n"] + n)
                    xf = math.sqrt(2 / (st["n"] + n)) * xf
                    st["H"] += xf.T @ xf
                else:
                    st["abs"] = st["abs"] + x.abs().float().sum(0)
                st["n"] += n
            return f
        hs = [get_module(layer, n).register_forward_hook(hook(n)) for n in LINEARS]
        run(layer, inps)
        for h in hs:
            h.remove()

        if method == "gptq":
            for name in LINEARS:
                m, st = get_module(layer, name), stats[name]
                X = torch.cat(st["X"])
                Wq = gptq(m.weight.data, st["H"], bits, group)
                log.append((li, name, rel_err(X, m.weight.data, Wq),
                            rel_err(X, m.weight.data, rtn(m.weight.data, bits, group))))
                m.weight.data = Wq.to(m.weight.dtype)
                del st["H"]
        else:  # awq
            for names in AWQ_GROUPS:
                st = stats[names[0]]
                X = torch.cat(st["X"])
                x_mean = st["abs"] / st["n"]
                mods = [get_module(layer, n) for n in names]
                Wqs = awq_search([m.weight.data for m in mods], x_mean, X, bits, group)
                for name, m, Wq in zip(names, mods, Wqs):
                    log.append((li, name, rel_err(X, m.weight.data, Wq),
                                rel_err(X, m.weight.data, rtn(m.weight.data, bits, group))))
                    m.weight.data = Wq.to(m.weight.dtype)
        inps = run(layer, inps)  # next layer sees outputs of the quantized layer
        ratio = sum(e for l, _, e, _ in log if l == li) / sum(r for l, _, _, r in log if l == li)
        print(f"  layer {li:2d}: {method} error / RTN error = {ratio:.3f}", flush=True)
        torch.cuda.empty_cache()
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--method", required=True, choices=["rtn", "gptq", "awq"])
    ap.add_argument("--bits", type=int, required=True)
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--source", default="-")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pool", default=None, help="JSONL pool for S3/S4")
    ap.add_argument("--nsamples", type=int, default=128)
    ap.add_argument("--seqlen", type=int, default=512)
    ap.add_argument("--out", required=True)
    ap.add_argument("--log", default="results/quant_log.csv")
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(a.seed)
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16).to(dev).eval()
    model.config.use_cache = False

    t0 = time.time()
    samples = [] if a.method == "rtn" else calibration(
        tok, a.source, a.seed, a.nsamples, a.seqlen, a.pool)
    log = quantize_model(model, samples, a.method, a.bits, a.group, dev)
    secs = time.time() - t0

    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    if log:
        ratio = sum(e for *_, e, _ in log) / sum(r for *_, r in log)
        worse = sum(e > r for *_, e, r in log)
        print(f"\nOverall {a.method} error / RTN error = {ratio:.3f} "
              f"({worse} of {len(log)} layers worse than RTN)")
    else:
        ratio, worse = 1.0, 0
    os.makedirs(os.path.dirname(a.log) or ".", exist_ok=True)
    new = not os.path.exists(a.log)
    with open(a.log, "a") as f:
        if new:
            f.write("date,method,bits,source,seed,nsamples,seqlen,err_vs_rtn,layers_worse,quant_seconds\n")
        f.write(f"{time.strftime('%Y-%m-%d %H:%M')},{a.method},{a.bits},{a.source},{a.seed},"
                f"{a.nsamples},{a.seqlen},{ratio:.4f},{worse},{secs:.0f}\n")
    print(f"Saved dequantized model to {a.out} ({secs:.0f}s)")


if __name__ == "__main__":
    main()
