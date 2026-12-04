"""Evaluate a (full-precision or quantized) model on the GSM8K test set with vLLM.

Usage (FP16 baseline):
    python eval_gsm8k.py --model Qwen/Qwen2.5-1.5B-Instruct --method fp16 --bits 16

Quick smoke test on 50 problems:
    python eval_gsm8k.py --model Qwen/Qwen2.5-1.5B-Instruct --method fp16 --bits 16 --limit 50

Every run appends one row to results.csv and saves per-question outputs as JSONL,
so each number in the paper can be traced back to the model's answers.
"""
import argparse, csv, json, os, re, time

PROMPT_SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."


def gold_answer(solution: str) -> str:
    """GSM8K solutions end with '#### <number>'."""
    return normalize(solution.split("####")[-1])


def normalize(x: str) -> str:
    x = x.strip().replace(",", "").replace("$", "").rstrip(".")
    try:
        f = float(x)
        if f != f or f in (float("inf"), float("-inf")):  # absurdly long digit strings
            return x
        return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        return x


def extract_answer(text: str) -> str:
    """Use the last \\boxed{...}; if there is none, fall back to the last number."""
    # allows one level of nested braces, e.g. \\boxed{\\text{18 dollars}}
    boxed = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", text)
    if boxed:
        nums = re.findall(r"-?\d[\d,]*\.?\d*", boxed[-1])
        return normalize(nums[-1]) if nums else normalize(boxed[-1])
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return normalize(nums[-1]) if nums else ""


def chat_prompts(tok, questions):
    return [tok.apply_chat_template(
                [{"role": "user", "content": f"{q}\n{PROMPT_SUFFIX}"}],
                tokenize=False, add_generation_prompt=True)
            for q in questions]


def generate_vllm(a, questions):
    from vllm import LLM, SamplingParams
    # dtype="half": T4 GPUs do not support bfloat16
    llm = LLM(model=a.model, dtype="half", max_model_len=2048,
              gpu_memory_utilization=0.85, seed=0)
    prompts = chat_prompts(llm.get_tokenizer(), questions)
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=a.max_tokens))
    return ([o.outputs[0].text for o in outs],
            [o.outputs[0].finish_reason != "length" for o in outs])


def generate_hf(a, questions):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.float16, device_map="cuda").eval()
    prompts = chat_prompts(tok, questions)
    texts, finished = [], []
    for i in range(0, len(prompts), a.batch):
        enc = tok(prompts[i:i + a.batch], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=a.max_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        for row in out[:, enc["input_ids"].shape[1]:]:
            ids = row.tolist()
            eos = [tok.eos_token_id] + [t for t in [tok.convert_tokens_to_ids("<|im_end|>")] if t is not None]
            hit = [k for k, t in enumerate(ids) if t in eos]
            texts.append(tok.decode(ids[:hit[0]] if hit else ids, skip_special_tokens=True))
            finished.append(bool(hit))
        print(f"  {min(i + a.batch, len(prompts))}/{len(prompts)} done", flush=True)
    return texts, finished


def versions():
    from importlib.metadata import version, PackageNotFoundError
    out = []
    for p in ["vllm", "torch", "transformers"]:
        try:
            out.append(f"{p}={version(p)}")
        except PackageNotFoundError:
            pass
    return " ".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF id or local folder")
    ap.add_argument("--name", default=None, help="model name to record (default: --model)")
    ap.add_argument("--method", default="fp16")      # fp16 / rtn / gptq / awq
    ap.add_argument("--bits", default="16")
    ap.add_argument("--source", default="-")         # S1..S4, or - for none
    ap.add_argument("--seed", default="-")           # calibration draw
    ap.add_argument("--limit", type=int, default=0)  # 0 = all 1,319 problems
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--out", default="results")
    ap.add_argument("--backend", default="vllm", choices=["vllm", "hf"],
                    help="hf = plain Hugging Face generation (slower fallback)")
    ap.add_argument("--batch", type=int, default=32, help="batch size for --backend hf")
    a = ap.parse_args()

    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    if a.limit:
        ds = ds.select(range(a.limit))

    t0 = time.time()
    if a.backend == "vllm":
        texts, finished = generate_vllm(a, ds["question"])
    else:
        texts, finished = generate_hf(a, ds["question"])
    secs = time.time() - t0

    os.makedirs(a.out, exist_ok=True)
    run = f"{a.method}_w{a.bits}_{a.source}_seed{a.seed}".replace("-", "na")
    correct = truncated = 0
    with open(os.path.join(a.out, f"{run}.jsonl"), "w") as f:
        for ex, text, fin in zip(ds, texts, finished):
            pred, gold = extract_answer(text), gold_answer(ex["answer"])
            ok = pred == gold
            correct += ok
            truncated += not fin
            f.write(json.dumps({"question": ex["question"], "gold": gold,
                                "pred": pred, "correct": ok, "output": text}) + "\n")

    acc = 100 * correct / len(ds)
    row = {"date": time.strftime("%Y-%m-%d %H:%M"), "model": a.name or a.model, "method": a.method,
           "bits": a.bits, "source": a.source, "seed": a.seed, "n": len(ds),
           "accuracy": round(acc, 2), "truncated": truncated, "gen_seconds": round(secs),
           "backend": a.backend, "versions": versions()}
    path = os.path.join(a.out, "results.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=row.keys())
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"\n{run}: accuracy {acc:.2f}% on {len(ds)} problems "
          f"({truncated} truncated, {secs:.0f}s)")


if __name__ == "__main__":
    main()
