#!/usr/bin/env python3
"""
Step 0: Baseline Audit and Diagnosis for Qwen3-1.7B on GSM8K (N=100)
1. Run exact 13b baseline config (max_new_tokens=300, default chat template without Segment B)
2. Diagnose failure modes (truncation in thinking, boxed extraction failure, etc.)
3. Benchmark fixed configurations to establish plausible native accuracy
4. Report Wilson 95% Confidence Intervals and raw sample generations
"""

import os
import sys
import math
import shutil
import time
import json
import csv
import re
from typing import List, Tuple, Dict, Any, Optional

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
LATENT_MAS_DIR = os.path.join(ROOT_DIR, "platform", "LatentMAS")
if LATENT_MAS_DIR not in sys.path:
    sys.path.insert(0, LATENT_MAS_DIR)

from data import load_gsm8k
from utils import normalize_answer, extract_gsm8k_answer, set_seed
from experiments.run_phase8_complete import check_output_health


def wilson_ci(k: int, n: int, confidence: float = 0.95) -> Tuple[float, float, float]:
    """Computes Wilson score interval for a binomial proportion."""
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    z = 1.95996  # 95% confidence
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    margin = (z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    lower = max(0.0, centre - margin)
    upper = min(1.0, centre + margin)
    return p * 100, lower * 100, upper * 100


def get_free_disk_gb(path: str = "/") -> float:
    total, used, free = shutil.disk_usage(path)
    return free / (1024 ** 3)


def robust_extract_answer(text: str) -> Tuple[Optional[str], str]:
    """
    Robust extractor:
    1. Explicit \\boxed{...}
    2. Explicit concluding phrase ('the answer is', etc.)
    3. Fallback: last number in text
    Returns (extracted_answer, method_used)
    """
    # 1. Boxed
    boxes = re.findall(r"\\boxed\{([^}]*)\}", text)
    if boxes:
        content = boxes[-1]
        num_m = re.search(r"[-+]?\d[\d,]*(?:\.\d+)?", content)
        if num_m:
            return num_m.group(0).replace(",", ""), "boxed"
        return content.strip().replace(",", ""), "boxed"

    # 2. Concluding phrase
    phrase_m = re.search(
        r"(?:the\s+(?:final\s+)?answer(?:\s+is|\s+should\s+be)?|"
        r"total\s+(?:amount|cost|distance|time|profit|price|meters?|miles?|minutes?|hours?|days?|years?)?\s+(?:is|are|was|=)|"
        r"therefore[,\s]+(?:the\s+)?(?:answer\s+is\s+)?|"
        r"so\s+the\s+(?:final\s+)?answer\s+is)"
        r"\s*\$?\s*([-+]?\d[\d,]*(?:\.\d+)?)",
        text,
        re.IGNORECASE,
    )
    if phrase_m:
        return phrase_m.group(1).replace(",", ""), "phrase"

    # 3. Fallback: last number outside thinking block if </think> exists, else last number
    search_text = text
    if "</think>" in text:
        post_think = text.split("</think>")[-1].strip()
        if post_think:
            search_text = post_think

    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", search_text)
    if nums:
        return nums[-1].replace(",", ""), "last_number"
    return None, "none"


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    set_seed(42)

    print("=================================================================")
    print("   STEP 0: BASELINE AUDIT ON NATIVE Qwen3-1.7B (N=100)           ")
    print("=================================================================")
    print(f"Device: {device}")

    free_gb = get_free_disk_gb(ROOT_DIR)
    print(f"[Disk Guardrail] Free disk space: {free_gb:.2f} GB")
    if free_gb < 3.0:
        raise RuntimeError(f"ABORT: Free disk space ({free_gb:.2f} GB) is below 3.0 GB safety threshold!")

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    print("\nLoading Qwen3-1.7B on device...")
    m17 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", dtype=torch.bfloat16).to(device)
    m17.eval()

    # Load first 100 GSM8K test examples
    dataset_iter = load_gsm8k(split="test")
    samples = []
    for idx, item in enumerate(dataset_iter):
        if idx >= 100:
            break
        item["request_id"] = idx
        samples.append(item)
    print(f"[Data] Loaded {len(samples)} GSM8K test samples (indices 0-99).")

    # =========================================================================
    # PART 1: EXACT 13a/13b BASELINE CONFIG (No Segment B)
    # Prompt: Exactly as 13b Segment A + assistant generation turn
    # max_new_tokens = 300, do_sample = False
    # Answer extractor: platform.LatentMAS.utils.extract_gsm8k_answer
    # =========================================================================
    print("\n--- Part 1: Running Exact 13b Configuration on N=100 ---")
    exact_13b_records = []
    correct_13b = 0
    truncations_13b = 0
    boxed_count_13b = 0

    for item in tqdm(samples, desc="Auditing exact 13b baseline"):
        idx = item["request_id"]
        q = item["question"]
        gold = normalize_answer(item["gold"])

        prompt_13b = (
            f"<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
            f"<|im_start|>user\nQuestion: {q}\n\nPlease reason step-by-step to solve the question.<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        enc = tokenizer(prompt_13b, return_tensors="pt").to(device)
        L_in = enc.input_ids.shape[-1]

        with torch.no_grad():
            out = m17.generate(
                **enc,
                max_new_tokens=300,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        gen_tokens = len(out[0]) - L_in
        raw_text = tokenizer.decode(out[0, L_in:], skip_special_tokens=True).strip()

        # Original extractor
        pred_orig = normalize_answer(extract_gsm8k_answer(raw_text))
        is_corr_orig = (pred_orig == gold) if (pred_orig and gold) else False

        # Diagnostic flags
        has_start_think = "<think>" in raw_text
        has_end_think = "</think>" in raw_text
        has_boxed = "\\boxed" in raw_text
        is_truncated = (gen_tokens >= 300) and (not has_end_think or not raw_text.endswith("."))

        if is_truncated:
            truncations_13b += 1
        if has_boxed:
            boxed_count_13b += 1
        if is_corr_orig:
            correct_13b += 1

        exact_13b_records.append({
            "idx": idx,
            "gold": gold,
            "pred_orig": pred_orig,
            "correct_orig": is_corr_orig,
            "gen_tokens": gen_tokens,
            "has_start_think": has_start_think,
            "has_end_think": has_end_think,
            "has_boxed": has_boxed,
            "is_truncated": is_truncated,
            "raw_text": raw_text,
        })

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    p_13b, l_13b, u_13b = wilson_ci(correct_13b, len(samples))
    print("\n" + "="*70)
    print("   PART 1: EXACT 13b BASELINE AUDIT RESULTS (N=100)             ")
    print("="*70)
    print(f"Accuracy:                    {p_13b:.2f}% ({correct_13b}/{len(samples)})")
    print(f"95% Wilson CI:               [{l_13b:.2f}%, {u_13b:.2f}%]")
    print(f"Thinking Truncations (>=300): {truncations_13b}/{len(samples)} ({truncations_13b/len(samples)*100:.1f}%)")
    print(f"Generations with \\boxed{{}}:   {boxed_count_13b}/{len(samples)} ({boxed_count_13b/len(samples)*100:.1f}%)")
    print("="*70)

    # Print 10 Raw Generations for Part 1
    print("\n" + "="*70)
    print("   10 RAW GENERATIONS FROM EXACT 13b BASELINE (INDICES 0-9)      ")
    print("="*70)
    for i in range(10):
        r = exact_13b_records[i]
        print(f"\n--- SAMPLE {r['idx']} ---")
        print(f"Gold: {r['gold']} | Extracted Pred: {r['pred_orig']} | Correct: {r['correct_orig']}")
        print(f"Tokens Generated: {r['gen_tokens']} | Truncated inside <think>: {r['is_truncated']} | Has \\boxed: {r['has_boxed']}")
        print("Raw Generation Output:")
        print(r['raw_text'])
        print("-" * 50)

    # =========================================================================
    # PART 2: DIAGNOSIS & BENCHMARKING CANDIDATE FIXES
    # Candidate A: enable_thinking=False (via chat template prompt constraint)
    #              + explicit \\boxed{} instruction + robust extractor + max_new_tokens=400
    # Candidate B: Thinking mode ON with raised max_new_tokens=800 + robust extractor
    # =========================================================================
    print("\n" + "="*70)
    print("   PART 2: TESTING CANDIDATE FIX CONFIGURATIONS (N=100)          ")
    print("="*70)

    print("\n[Testing Candidate Fix: enable_thinking=False, max_new_tokens=400, explicit \\boxed{} prompt]...")
    cand_records = []
    cand_correct = 0
    cand_boxed = 0

    for item in tqdm(samples, desc="Evaluating Candidate Fix"):
        idx = item["request_id"]
        q = item["question"]
        gold = normalize_answer(item["gold"])

        # Clean prompt with explicit boxed instruction and closed thinking tag to ensure standard reasoning
        prompt_fixed = (
            f"<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
            f"<|im_start|>user\nQuestion: {q}\n\nPlease reason step-by-step to solve the question. "
            f"Output your final answer inside \\boxed{{YOUR_FINAL_ANSWER}}.<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        enc = tokenizer(prompt_fixed, return_tensors="pt").to(device)
        L_in = enc.input_ids.shape[-1]

        with torch.no_grad():
            out = m17.generate(
                **enc,
                max_new_tokens=400,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        gen_tokens = len(out[0]) - L_in
        raw_text = tokenizer.decode(out[0, L_in:], skip_special_tokens=True).strip()

        pred, method = robust_extract_answer(raw_text)
        pred_norm = normalize_answer(pred)
        is_corr = (pred_norm == gold) if (pred_norm and gold) else False

        if "\\boxed" in raw_text:
            cand_boxed += 1
        if is_corr:
            cand_correct += 1

        cand_records.append({
            "idx": idx,
            "gold": gold,
            "pred": pred_norm,
            "correct": is_corr,
            "method": method,
            "gen_tokens": gen_tokens,
            "has_boxed": "\\boxed" in raw_text,
            "raw_text": raw_text,
        })

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    p_cand, l_cand, u_cand = wilson_ci(cand_correct, len(samples))
    print("\n" + "="*70)
    print("   CANDIDATE FIX RESULTS ON N=100                                ")
    print("="*70)
    print(f"Accuracy:                    {p_cand:.2f}% ({cand_correct}/{len(samples)})")
    print(f"95% Wilson CI:               [{l_cand:.2f}%, {u_cand:.2f}%]")
    print(f"Generations with \\boxed{{}}:   {cand_boxed}/{len(samples)} ({cand_boxed/len(samples)*100:.1f}%)")
    print("="*70)

    # Print 10 Raw Generations for Candidate Fix
    print("\n" + "="*70)
    print("   10 RAW GENERATIONS FROM CANDIDATE FIX (INDICES 0-9)           ")
    print("="*70)
    for i in range(10):
        r = cand_records[i]
        print(f"\n--- SAMPLE {r['idx']} ---")
        print(f"Gold: {r['gold']} | Extracted Pred: {r['pred']} (via {r['method']}) | Correct: {r['correct']}")
        print(f"Tokens Generated: {r['gen_tokens']} | Has \\boxed: {r['has_boxed']}")
        print("Raw Generation Output:")
        print(r['raw_text'][:400] + ("..." if len(r['raw_text']) > 400 else ""))
        print("-" * 50)

    # Save all audit records to CSV
    os.makedirs(os.path.join(ROOT_DIR, "results"), exist_ok=True)
    out_csv = os.path.join(ROOT_DIR, "results", "step0_baseline_audit_n100.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "idx", "gold", 
            "13b_pred", "13b_correct", "13b_tokens", "13b_truncated", "13b_has_boxed",
            "fixed_pred", "fixed_correct", "fixed_method", "fixed_tokens", "fixed_has_boxed"
        ])
        for i in range(len(samples)):
            r1 = exact_13b_records[i]
            r2 = cand_records[i]
            writer.writerow([
                r1["idx"], r1["gold"],
                r1["pred_orig"], r1["correct_orig"], r1["gen_tokens"], r1["is_truncated"], r1["has_boxed"],
                r2["pred"], r2["correct"], r2["method"], r2["gen_tokens"], r2["has_boxed"]
            ])
    print(f"\nSaved full N=100 audit comparison to {out_csv}")


if __name__ == "__main__":
    main()
