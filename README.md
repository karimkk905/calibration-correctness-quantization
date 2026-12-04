# Calibration Correctness in Small-Model Quantization

Code, notebooks and result logs for the COE749 (Advanced Large Language Models, LAU) final project:
**does the correctness of self-generated calibration reasoning matter for GPTQ and AWQ?**
Models: Qwen2.5-1.5B-Instruct and Qwen2.5-0.5B-Instruct. Benchmark: GSM8K. Bit-widths: 4-bit (main) and 3-bit (1.5B).

## Repository layout

```
quantize.py          RTN, GPTQ and AWQ (own implementation; groups of 128; simulated quantization, weights stored as FP16)
run.py               batch runner: quantize -> evaluate -> delete model; skips runs already in results.csv
eval_gsm8k.py        GSM8K test evaluation with vLLM: greedy decoding, <= 1,024 tokens, last \boxed{} answer
gen_pool.py          builds the matched correct (S3) and incorrect (S4) calibration pools
notebooks/           the Kaggle notebooks that ran the experiments (day 1 to day 5b)
results/
  qwen2.5-1.5b_4bit/   results.csv, quant_log.csv, predictions/ (per-problem outputs)
  qwen2.5-1.5b_3bit/   first 500 test problems
  qwen2.5-0.5b_4bit/
  qwen2.5-1.5b_preliminary_100/   first 100 test problems: 3-bit RTN and GPTQ (S1) check, 4-bit counterparts
pools/qwen2.5-1.5b/  S3.jsonl, S4.jsonl (796 matched pairs), all_samples.jsonl, stats.txt
pools/qwen2.5-0.5b/  stats.txt (1,267 matched pairs)
analysis/            summarize.py recomputes the paper's tables; summary.txt is its output
figures/             paper figures and make_figures.py
```

`results.csv`: one row per run (model, method, bits, source, seed, number of problems, accuracy %, truncated answers, generation time, software versions).
`quant_log.csv`: one row per quantization (output error relative to RTN on the calibration data, number of layers worse than RTN, quantization time).

## Setup

Kaggle notebook with one NVIDIA T4 GPU:

```
pip install -q vllm==0.33.0 datasets==4.8.5
```

## Reproducing the experiments

Qwen2.5-1.5B-Instruct:

```
python eval_gsm8k.py --model Qwen/Qwen2.5-1.5B-Instruct --method fp16 --bits 16
python run.py --methods rtn --bits 4
python gen_pool.py --n_problems 2000 --samples 8 --out pools
python run.py --methods gptq awq --bits 4 --sources S1 S2 S3 S4 --seeds 0 1 2
python run.py --methods gptq awq --bits 4 --sources S3 S4 --seeds 3 4
python run.py --methods gptq awq --bits 3 --sources S1 S2 S3 S4 --seeds 0 --limit 500 --out results_3bit
python run.py --methods gptq --bits 3 --sources S3 S4 --seeds 1 2 3 4 --limit 500 --out results_3bit
python run.py --methods rtn --bits 3 4 --limit 100                     # preliminary check -> results_limit100
python run.py --methods gptq --bits 3 4 --sources S1 --seeds 0 --limit 100
```

Qwen2.5-0.5B-Instruct:

```
python eval_gsm8k.py --model Qwen/Qwen2.5-0.5B-Instruct --method fp16 --bits 16 --out results_05b
python gen_pool.py --model Qwen/Qwen2.5-0.5B-Instruct --n_problems 2000 --samples 8 --out pools_05b
python run.py --model Qwen/Qwen2.5-0.5B-Instruct --methods rtn --bits 4 --out results_05b
python run.py --model Qwen/Qwen2.5-0.5B-Instruct --methods gptq awq --bits 4 --sources S1 S2 S3 S4 --seeds 0 1 2 --pool_dir pools_05b --out results_05b
```

Then `python analysis/summarize.py` prints the accuracy tables and the paired S3 − S4 confidence intervals.

## Data

GSM8K (`openai/gsm8k`, `main`): train split for calibration and pool generation, test split (1,319 problems) for evaluation.
WikiText-2 (`Salesforce/wikitext`, `wikitext-2-raw-v1`, train split) for the generic calibration source S1.
Both are loaded with Hugging Face `datasets`.

## Notes

- Per-problem prediction files are included for all 3-bit and 0.5B runs and for the 1.5B 4-bit seed-0 runs; the other 1.5B 4-bit draws are recorded in `results.csv` only.
- For the 0.5B model only the pool statistics are included; its S3/S4 files can be regenerated with `gen_pool.py` (seed 1234).
