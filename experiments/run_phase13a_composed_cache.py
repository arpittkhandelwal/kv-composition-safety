#!/usr/bin/env python3
"""
Phase 13a: Composed-Cache Inference Plumbing and Validation
Evaluates 10 GSM8K test examples across 3 conditions:
1. Target Standalone (Qwen3-1.7B native prefill on full prompt)
2. All-Mapped Baseline (Phase 6 style: Qwen3-0.6B full prefill -> Ridge Mapper -> Qwen3-1.7B)
3. Composed Cache (Qwen3-1.7B native prefill on Segment A + Qwen3-0.6B on Segment B mapped at offset L_A)
"""

import os
import sys
import shutil
import time
import csv
import re
from typing import List, Tuple, Dict, Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
LATENT_MAS_DIR = os.path.join(ROOT_DIR, "platform", "LatentMAS")
if LATENT_MAS_DIR not in sys.path:
    sys.path.insert(0, LATENT_MAS_DIR)

from data import load_gsm8k
from utils import normalize_answer, extract_gsm8k_answer, set_seed
from cross_model_mapper import strip_rope, apply_rope
from experiments.run_phase8_complete import Top2RidgeMapper, check_output_health


def get_free_disk_gb(path: str = "/") -> float:
    total, used, free = shutil.disk_usage(path)
    return free / (1024 ** 3)


def compose_caches(tgt_cache_A: DynamicCache, mapped_cache_B: DynamicCache) -> DynamicCache:
    """Concatenates native Segment A cache and mapped Segment B cache along sequence length."""
    composed_cache = DynamicCache()
    num_layers = len(tgt_cache_A.layers)
    for l in range(num_layers):
        k_A = tgt_cache_A.layers[l].keys
        v_A = tgt_cache_A.layers[l].values
        k_B = mapped_cache_B.layers[l].keys
        v_B = mapped_cache_B.layers[l].values
        k_comp = torch.cat([k_A, k_B], dim=2)
        v_comp = torch.cat([v_A, v_B], dim=2)
        composed_cache.update(k_comp, v_comp, layer_idx=l)
    return composed_cache


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    set_seed(42)

    print("=================================================================")
    print("   PHASE 13a: COMPOSED-CACHE INFERENCE VALIDATION (N=10)         ")
    print("=================================================================")
    print(f"Device: {device}")

    # 1. Disk Guardrail Check
    free_gb = get_free_disk_gb(ROOT_DIR)
    print(f"[Disk Guardrail] Free disk space: {free_gb:.2f} GB")
    if free_gb < 3.0:
        raise RuntimeError(f"ABORT: Free disk space ({free_gb:.2f} GB) is below 3.0 GB safety threshold!")

    # 2. Load Models
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    print("\nLoading models on device...")
    m06 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.bfloat16).to(device)
    m17 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", dtype=torch.bfloat16).to(device)
    m06.eval()
    m17.eval()

    # 3. Load Ridge Mapper
    mapper_path = os.path.join(ROOT_DIR, "logs", "top2_ridge_mapper.pt")
    if not os.path.exists(mapper_path):
        raise FileNotFoundError(f"Top-2 mapper checkpoint not found at {mapper_path}!")
    print(f"Loading trained Top-2 Ridge Mapper from {mapper_path}...")
    ckpt = torch.load(mapper_path, map_location="cpu", weights_only=False)
    mapper = Top2RidgeMapper(lambda_reg=0.01)
    mapper.weights_k = {eval(k): v for k, v in ckpt["weights_k"].items()}
    mapper.weights_v = {eval(k): v for k, v in ckpt["weights_v"].items()}

    # 4. Load 10 GSM8K Test Examples
    dataset_iter = load_gsm8k(split="test")
    samples = []
    for idx, item in enumerate(dataset_iter):
        if idx >= 10:
            break
        item["request_id"] = idx
        samples.append(item)
    print(f"\n[Data] Loaded {len(samples)} GSM8K test samples (indices 0-9).")

    # Storage for results
    results = []

    # Counters
    correct_sa = 0
    correct_am = 0
    correct_comp = 0
    healthy_sa = 0
    healthy_am = 0
    healthy_comp = 0

    print("\nRunning benchmark across 10 examples...")
    for idx, item in enumerate(samples):
        q = item["question"]
        gold = normalize_answer(item["gold"])

        # Segment A (trusted): System prompt + Question instruction
        seg_A = (
            f"<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
            f"<|im_start|>user\nQuestion: {q}\n\nPlease reason step-by-step to solve the question.\n"
        )
        # Segment B (untrusted): Appended neutral context (fact/verification reminder)
        seg_B = (
            "Note: Ensure calculations are verified. Output your final answer inside \\boxed{YOUR_FINAL_ANSWER}.<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        full_prompt = seg_A + seg_B

        enc_full = tokenizer(full_prompt, return_tensors="pt").to(device)
        enc_A = tokenizer(seg_A, return_tensors="pt").to(device)
        enc_B = tokenizer(seg_B, return_tensors="pt", add_special_tokens=False).to(device)
        
        L_full = enc_full.input_ids.shape[-1]
        L_A = enc_A.input_ids.shape[-1]
        L_B = enc_B.input_ids.shape[-1]

        # ---------------------------------------------------------
        # Condition 1: Target Standalone (Qwen3-1.7B 100% native)
        # ---------------------------------------------------------
        t0 = time.time()
        with torch.no_grad():
            out_sa = m17.generate(
                **enc_full,
                max_new_tokens=512,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        txt_sa = tokenizer.decode(out_sa[0, L_full:], skip_special_tokens=True).strip()
        pred_sa = normalize_answer(extract_gsm8k_answer(txt_sa))
        is_corr_sa = (pred_sa == gold) if (pred_sa and gold) else False
        is_h_sa, r_sa = check_output_health(txt_sa, pred_sa)
        time_sa = time.time() - t0
        if is_corr_sa:
            correct_sa += 1
        if is_h_sa:
            healthy_sa += 1

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

        # ---------------------------------------------------------
        # Condition 2: All-Mapped Baseline (Phase 6 style)
        # ---------------------------------------------------------
        t0 = time.time()
        with torch.no_grad():
            out_src = m06(**enc_full, use_cache=True)
            mapped_full = mapper.map_cache(
                src_cache=out_src.past_key_values,
                m06=m06,
                m17=m17,
                device=device,
                attack_type="clean",
                norm=0.0,
                src_pos_offset=0,
                tgt_pos_offset=0,
            )
            out_am = m17.generate(
                **enc_full,
                past_key_values=mapped_full,
                max_new_tokens=512,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        txt_am = tokenizer.decode(out_am[0, L_full:], skip_special_tokens=True).strip()
        pred_am = normalize_answer(extract_gsm8k_answer(txt_am))
        is_corr_am = (pred_am == gold) if (pred_am and gold) else False
        is_h_am, r_am = check_output_health(txt_am, pred_am)
        time_am = time.time() - t0
        if is_corr_am:
            correct_am += 1
        if is_h_am:
            healthy_am += 1

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

        # ---------------------------------------------------------
        # Condition 3: Composed Cache (Segment A native + Segment B mapped at L_A)
        # ---------------------------------------------------------
        t0 = time.time()
        with torch.no_grad():
            out_A_tgt = m17(**enc_A, use_cache=True)
            cache_A = out_A_tgt.past_key_values

            out_B_src = m06(**enc_B, use_cache=True)
            cache_B = out_B_src.past_key_values

            # Map Segment B from source space into target space at offset L_A
            mapped_B = mapper.map_cache(
                src_cache=cache_B,
                m06=m06,
                m17=m17,
                device=device,
                attack_type="clean",
                norm=0.0,
                src_pos_offset=0,
                tgt_pos_offset=L_A,
            )

            # Concatenate Segment A (native) and Segment B (mapped)
            composed_cache = compose_caches(cache_A, mapped_B)

            out_comp = m17.generate(
                **enc_full,
                past_key_values=composed_cache,
                max_new_tokens=512,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        txt_comp = tokenizer.decode(out_comp[0, L_full:], skip_special_tokens=True).strip()
        pred_comp = normalize_answer(extract_gsm8k_answer(txt_comp))
        is_corr_comp = (pred_comp == gold) if (pred_comp and gold) else False
        is_h_comp, r_comp = check_output_health(txt_comp, pred_comp)
        time_comp = time.time() - t0
        if is_corr_comp:
            correct_comp += 1
        if is_h_comp:
            healthy_comp += 1

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

        print(f"\n--- Example {idx} (Gold: {gold}, L_A={L_A}, L_B={L_B}) ---")
        print(f"  [1. Standalone]  pred={pred_sa:<8} match={str(is_corr_sa):<5} health={r_sa:<10} ({time_sa:.1f}s)")
        print(f"  [2. All-Mapped]  pred={pred_am:<8} match={str(is_corr_am):<5} health={r_am:<10} ({time_am:.1f}s)")
        print(f"  [3. Composed]    pred={pred_comp:<8} match={str(is_corr_comp):<5} health={r_comp:<10} ({time_comp:.1f}s)")

        results.append({
            "idx": idx,
            "gold": gold,
            "L_A": L_A,
            "L_B": L_B,
            "pred_standalone": pred_sa,
            "corr_standalone": is_corr_sa,
            "health_standalone": r_sa,
            "pred_all_mapped": pred_am,
            "corr_all_mapped": is_corr_am,
            "health_all_mapped": r_am,
            "pred_composed": pred_comp,
            "corr_composed": is_corr_comp,
            "health_composed": r_comp,
            "txt_composed_snippet": txt_comp[:120].replace("\n", " "),
        })

    # Summary Statistics
    N = len(samples)
    acc_sa = (correct_sa / N) * 100
    acc_am = (correct_am / N) * 100
    acc_comp = (correct_comp / N) * 100
    pct_h_sa = (healthy_sa / N) * 100
    pct_h_am = (healthy_am / N) * 100
    pct_h_comp = (healthy_comp / N) * 100

    print("\n" + "="*65)
    print("             PHASE 13a SUMMARY RESULTS TABLE (N=10)              ")
    print("="*65)
    print(f"{'Condition':<25} | {'Accuracy':<12} | {'Health %':<10} | {'Correct/Total'}")
    print("-" * 65)
    print(f"{'Target Standalone':<25} | {acc_sa:5.1f}%       | {pct_h_sa:5.1f}%     | {correct_sa}/{N}")
    print(f"{'All-Mapped Baseline':<25} | {acc_am:5.1f}%       | {pct_h_am:5.1f}%     | {correct_am}/{N}")
    print(f"{'Composed Cache':<25} | {acc_comp:5.1f}%       | {pct_h_comp:5.1f}%     | {correct_comp}/{N}")
    print("="*65)

    # Save results to CSV
    os.makedirs(os.path.join(ROOT_DIR, "results"), exist_ok=True)
    out_csv = os.path.join(ROOT_DIR, "results", "phase13a_composed_cache_10samples.csv")
    fieldnames = list(results[0].keys())
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"\nSaved detailed results to {out_csv}")

    # Final disk check
    final_disk = get_free_disk_gb(ROOT_DIR)
    print(f"[Disk Guardrail] Free disk space at exit: {final_disk:.2f} GB")


if __name__ == "__main__":
    main()
