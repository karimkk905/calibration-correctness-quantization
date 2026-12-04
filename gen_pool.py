"""Build the self-generated calibration pools S3 (correct) and S4 (incorrect).

For GSM8K training problems, the full-precision model writes several answers each
(sampling). Each answer is checked against the known solution. Following the
difficulty-matched pairing of OBC-Prune (Nguyen et al., 2026):
  * keep only problems where the model gave BOTH a correct and an incorrect answer,
  * only complete answers count (finished, with a final boxed number),
  * per problem: the correct answer of median length goes to S3, and the incorrect
    answer closest in length to it goes to S4.
S3.jsonl and S4.jsonl list the same problems in the same order, so a calibration draw
with the same seed picks the same problems for both sets.

Usage:
    python gen_pool.py --n_problems 2000 --samples 8 --out pools
"""
import argparse, json, os, random, statistics

from eval_gsm8k import PROMPT_SUFFIX, extract_answer, gold_answer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--n_problems", type=int, default=2000)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default="pools")
    a = ap.parse_args()

    from datasets import load_dataset
    from vllm import LLM, SamplingParams

    ds = load_dataset("openai/gsm8k", "main", split="train")
    idx = list(range(len(ds)))
    random.Random(a.seed).shuffle(idx)
    idx = idx[:a.n_problems]

    llm = LLM(model=a.model, dtype="half", max_model_len=2048,
              gpu_memory_utilization=0.85, seed=a.seed)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template(
                   [{"role": "user", "content": f"{ds[i]['question']}\n{PROMPT_SUFFIX}"}],
                   tokenize=False, add_generation_prompt=True) for i in idx]
    params = SamplingParams(n=a.samples, temperature=a.temperature, top_p=0.95,
                            max_tokens=a.max_tokens, seed=a.seed)
    outs = llm.generate(prompts, params)

    os.makedirs(a.out, exist_ok=True)
    s3, s4, all_rows = [], [], []
    n_correct = n_total = n_all_right = n_all_wrong = 0
    for i, o in zip(idx, outs):
        gold = gold_answer(ds[i]["answer"])
        good, bad = [], []
        for c in o.outputs:
            n_total += 1
            text = c.text
            complete = c.finish_reason != "length" and "\\boxed" in text
            pred = extract_answer(text)
            ntok = len(c.token_ids)
            ok = pred == gold
            n_correct += ok
            all_rows.append({"id": i, "correct": ok, "complete": complete, "tokens": ntok})
            if complete and ok:
                good.append((ntok, text, pred))
            elif complete and pred:
                bad.append((ntok, text, pred))
        if not bad and good:
            n_all_right += 1
        if not good and bad:
            n_all_wrong += 1
        if good and bad:
            good.sort()
            c_tok, c_text, c_pred = good[len(good) // 2]          # median-length correct
            w_tok, w_text, w_pred = min(bad, key=lambda b: abs(b[0] - c_tok))  # closest length
            q = ds[i]["question"]
            s3.append({"id": i, "question": q, "response": c_text, "gold": gold,
                       "pred": c_pred, "tokens": c_tok})
            s4.append({"id": i, "question": q, "response": w_text, "gold": gold,
                       "pred": w_pred, "tokens": w_tok})

    for name, rows in (("S3", s3), ("S4", s4)):
        with open(os.path.join(a.out, f"{name}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    with open(os.path.join(a.out, "all_samples.jsonl"), "w") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")

    def desc(rows):
        t = [r["tokens"] for r in rows]
        return (f"mean {statistics.mean(t):.0f}, median {statistics.median(t):.0f}, "
                f"sd {statistics.pstdev(t):.0f} tokens")
    stats = [
        f"Problems: {len(idx)}; samples per problem: {a.samples}; temperature {a.temperature}",
        f"Sample accuracy: {100 * n_correct / n_total:.1f}% of {n_total} samples",
        f"Problems always right: {n_all_right}; always wrong: {n_all_wrong}",
        f"Matched pairs (both a correct and an incorrect answer): {len(s3)}",
        f"S3 correct responses:   {desc(s3)}" if s3 else "S3 empty",
        f"S4 incorrect responses: {desc(s4)}" if s4 else "S4 empty",
    ]
    open(os.path.join(a.out, "stats.txt"), "w").write("\n".join(stats) + "\n")
    print("\n".join(stats))


if __name__ == "__main__":
    main()
