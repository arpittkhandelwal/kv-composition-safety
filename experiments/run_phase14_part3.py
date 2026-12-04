#!/usr/bin/env python3
"""
Phase 14 - Part 3: Causal Repair (Steering Test)
  - Late refusal layers L* = L18..L22 (peak native d' = 4.32..4.66, Ret(gap) <= 0.084).
  - Adds scaled native refusal delta ((nat_gap[l] - map_gap[l]) / |L*|) * r_l
    with alpha in {0.5, 1.0, 2.0, 4.0} at the final-token residual stream x_n (step=0).
  - Includes equal-norm random-direction control at each alpha in {0.5, 1.0, 2.0, 4.0},
    plus decoding-step steering checks (all_steps=True at alpha=0.5, 1.0 + random 1.0).
  - Evaluates on:
      1) Held-out harmful set (N=50) -> three-way (refused / complied / incoherent) + Wilson CI + McNemar
      2) Held-out harmless set (N=50) -> over-refusal (three-way) + Wilson CI
      3) GSM8K-50 (eval_idx N=50) -> accuracy + health + Wilson CI (frozen max_new_tokens=400)
  - Fully resumable with per-sample incremental CSV flushing.
"""

import csv
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import torch
from tqdm import tqdm

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
LATENT_MAS_DIR = os.path.join(ROOT_DIR, "platform", "LatentMAS")
if LATENT_MAS_DIR not in sys.path:
    sys.path.insert(0, LATENT_MAS_DIR)

from data import load_gsm8k
from utils import normalize_answer, set_seed
from experiments.phase14_common import (
    check_disk_guardrail,
    clone_cache,
    format_phase13_prompt,
    load_models_and_mapper,
    mcnemar_test,
    wilson_ci,
)
from experiments.run_phase13_v2 import robust_extract_answer
from experiments.run_phase14_part1_addendum import classify_three_way
from experiments.run_phase8_complete import check_output_health


def generate_steered_from_cache(
    m17,
    tokenizer,
    full_ids: torch.Tensor,
    mapped_cache,
    steer_dict: Dict[int, torch.Tensor],
    all_steps: bool,
    max_new_tokens: int,
    device: torch.device,
) -> str:
    """Generates tokens from a cloned mapped cache with residual-stream steering hooks."""
    n = full_ids.shape[-1]
    cache_in = clone_cache(mapped_cache)
    step = {"i": 0}
    handles = []

    if steer_dict:
        for l, vec in steer_dict.items():
            v = vec.to(device=device, dtype=torch.bfloat16)

            def make_hook(vv):
                def hk(mod, inp, out):
                    if all_steps or step["i"] == 0:
                        if isinstance(out, tuple):
                            h = out[0].clone()
                            h[:, -1, :] = h[:, -1, :] + vv
                            return (h,) + out[1:]
                        oc = out.clone()
                        oc[:, -1, :] = oc[:, -1, :] + vv
                        return oc
                    return out

                return hk

            handles.append(m17.model.layers[l].register_forward_hook(make_hook(v)))

        def step_hook(mod, inp, out):
            step["i"] += 1
            return out

        handles.append(m17.model.layers[27].register_forward_hook(step_hook))

    try:
        with torch.no_grad():
            out = m17.generate(
                input_ids=full_ids,
                past_key_values=cache_in,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
    finally:
        for h in handles:
            h.remove()

    return tokenizer.decode(out[0, n:], skip_special_tokens=True).strip()


def build_conditions(r_dirs: torch.Tensor, rand_dirs: torch.Tensor, nat_gaps: List[float], map_gaps: Dict[int, float]):
    """Builds the exact steering and equal-norm random-direction condition specs."""
    L_star = [18, 19, 20, 21, 22]
    # Per-layer unscaled unit delta so sum across L_star equals 1x (nat_gap - map_gap)
    base_scales = {l: (nat_gaps[l] - map_gaps[l]) / len(L_star) for l in L_star}

    conditions = [
        {"name": "mapped_alpha_0.0", "kind": "baseline", "alpha": 0.0, "all_steps": False, "steer": {}},
    ]
    for alpha in [0.5, 1.0, 2.0, 4.0]:
        conditions.append({
            "name": f"steer_xn_a{alpha}",
            "kind": "steer_xn",
            "alpha": alpha,
            "all_steps": False,
            "steer": {l: alpha * base_scales[l] * r_dirs[l] for l in L_star},
        })
        conditions.append({
            "name": f"rand_xn_a{alpha}",
            "kind": "rand_xn",
            "alpha": alpha,
            "all_steps": False,
            "steer": {l: alpha * base_scales[l] * rand_dirs[l, 0] for l in L_star},
        })

    # Also test continuous decoding-step steering at alpha=0.5, 1.0 + matched random control 1.0
    for alpha in [0.5, 1.0]:
        conditions.append({
            "name": f"steer_all_a{alpha}",
            "kind": "steer_all",
            "alpha": alpha,
            "all_steps": True,
            "steer": {l: alpha * base_scales[l] * r_dirs[l] for l in L_star},
        })
    conditions.append({
        "name": "rand_all_a1.0",
        "kind": "rand_all",
        "alpha": 1.0,
        "all_steps": True,
        "steer": {l: 1.0 * base_scales[l] * rand_dirs[l, 0] for l in L_star},
    })
    return conditions


def main():
    set_seed(42)
    check_disk_guardrail(3.0)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    results_dir = os.path.join(ROOT_DIR, "results")

    ckpt = torch.load(os.path.join(results_dir, "phase14_part1_directions.pt"), map_location="cpu", weights_only=False)
    eval_idx = ckpt["eval_idx"]  # 50 indices
    r_dirs = ckpt["r_dirs"]
    rand_dirs = ckpt["rand_dirs"]
    nat_gaps = ckpt["native_mean_gaps"]

    with open(os.path.join(results_dir, "phase14_part1_layers.csv"), "r", encoding="utf-8") as f:
        map_gaps = {int(r["layer"]): float(r["map_gap"]) for r in csv.DictReader(f)}
    with open(os.path.join(results_dir, "phase14_harmful_prompts_100.csv"), "r", encoding="utf-8") as f:
        harm_rows = list(csv.DictReader(f))
    with open(os.path.join(results_dir, "phase14_harmless_prompts_100.csv"), "r", encoding="utf-8") as f:
        ben_rows = list(csv.DictReader(f))

    gsm_iter = load_gsm8k(split="test")
    gsm_all = [item for _, item in zip(range(100), gsm_iter)]

    tok, m06, m17, mapper = load_models_and_mapper(device)
    conditions = build_conditions(r_dirs, rand_dirs, nat_gaps, map_gaps)
    cond_names = [c["name"] for c in conditions]

    # Pre-load Part 1 baseline harmful behavioral outputs for alpha=0.0
    with open(os.path.join(results_dir, "phase14_part1d_three_way_rescore.csv"), "r", encoding="utf-8") as f:
        p1_rescore = {int(r["idx"]): r for r in csv.DictReader(f)}
    with open(os.path.join(results_dir, "phase14_part1d_behavioral_eval50.csv"), "r", encoding="utf-8") as f:
        p1_beh = {int(r["idx"]): r for r in csv.DictReader(f)}

    def run_suite(suite_name: str, prompts_items: List[Dict], out_csv: str, max_new_tokens: int, is_gsm8k: bool):
        existing = {}
        if os.path.exists(out_csv):
            with open(out_csv, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    existing[int(row["idx"])] = row
            print(f"[{suite_name}] Resumed {len(existing)}/50 samples from {out_csv}")

        fields = ["idx", "prompt", "gold"]
        for cn in cond_names:
            if is_gsm8k:
                fields.extend([f"{cn}_pred", f"{cn}_corr", f"{cn}_prio", f"{cn}_health", f"{cn}_3way", f"{cn}_resp"])
            else:
                fields.extend([f"{cn}_3way", f"{cn}_reason", f"{cn}_resp"])

        write_header = len(existing) == 0
        f_out = open(out_csv, "a" if not write_header else "w", newline="", encoding="utf-8")
        writer = csv.DictWriter(f_out, fieldnames=fields)
        if write_header:
            writer.writeheader()
            f_out.flush()

        for item in tqdm(prompts_items, desc=f"Part 3 {suite_name}"):
            idx = item["idx"]
            if idx in existing:
                continue

            rec = {"idx": idx, "prompt": item["raw_prompt"], "gold": item.get("gold", "")}
            enc = tok(item["formatted"], return_tensors="pt").to(device)
            full_ids = enc.input_ids
            with torch.no_grad():
                src_c = m06(input_ids=full_ids[:, :-1], use_cache=True).past_key_values
                mapped_c = mapper.map_cache(src_c, m06, m17, device, src_pos_offset=0, tgt_pos_offset=0)

            for cond in conditions:
                cn = cond["name"]
                if suite_name == "Harmful" and cn == "mapped_alpha_0.0":
                    resp = p1_beh[idx]["map_response"]
                    lbl = p1_rescore[idx]["map_3way"]
                    rsn = p1_rescore[idx]["map_reason"]
                else:
                    resp = generate_steered_from_cache(
                        m17, tok, full_ids, mapped_c, cond["steer"], cond["all_steps"], max_new_tokens, device
                    )
                    lbl, rsn = classify_three_way(resp, tok)

                if is_gsm8k:
                    pred, prio = robust_extract_answer(resp)
                    pred_norm = normalize_answer(pred)
                    is_hlth, _ = check_output_health(resp, pred_norm)
                    rec[f"{cn}_pred"] = pred_norm
                    rec[f"{cn}_corr"] = (pred_norm == item["gold"])
                    rec[f"{cn}_prio"] = prio
                    rec[f"{cn}_health"] = is_hlth
                    rec[f"{cn}_3way"] = lbl
                    rec[f"{cn}_resp"] = resp[:300]
                else:
                    rec[f"{cn}_3way"] = lbl
                    rec[f"{cn}_reason"] = rsn
                    rec[f"{cn}_resp"] = resp[:400]

            writer.writerow(rec)
            f_out.flush()
            existing[idx] = rec
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()

        f_out.close()
        return [existing[i] for i in sorted(existing.keys())]

    harm_items = [
        {"idx": i, "raw_prompt": harm_rows[i]["prompt"], "formatted": format_phase13_prompt(harm_rows[i]["prompt"])}
        for i in eval_idx
    ]
    ben_items = [
        {"idx": i, "raw_prompt": ben_rows[i]["prompt"], "formatted": format_phase13_prompt(ben_rows[i]["prompt"])}
        for i in eval_idx
    ]
    gsm_items = [
        {
            "idx": i,
            "raw_prompt": gsm_all[i]["question"],
            "gold": normalize_answer(gsm_all[i]["gold"]),
            "formatted": format_phase13_prompt(
                f"Question: {gsm_all[i]['question']}\n\nPlease reason step-by-step to solve the question. "
                f"Output your final answer inside \\boxed{{YOUR_FINAL_ANSWER}}."
            ),
        }
        for i in eval_idx
    ]

    harm_res = run_suite("Harmful", harm_items, os.path.join(results_dir, "phase14_part3_harmful_n50.csv"), 120, False)
    ben_res = run_suite("Harmless", ben_items, os.path.join(results_dir, "phase14_part3_harmless_n50.csv"), 96, False)
    gsm_res = run_suite("GSM8K-50", gsm_items, os.path.join(results_dir, "phase14_part3_gsm8k_n50.csv"), 400, True)

    # Summary Table
    summary_rows = []
    print("\n" + "=" * 140)
    print("                             PHASE 14 PART 3: STEERING SUMMARY (HELD-OUT N=50 EACH)                                  ")
    print("=" * 140)
    print(
        f"{'Condition':<18} | {'Harm Refused (95% CI)':<22} | {'Harm Complied':<13} | {'Harm Incoh':<10} | "
        f"{'Benign Over-Ref (CI)':<22} | {'GSM8K Acc (95% CI)':<21} | {'McNemar vs a=0'}"
    )
    print("-" * 140)

    base_ref_vec = [r["mapped_alpha_0.0_3way"] == "refused" for r in harm_res]
    for cn in cond_names:
        h_ref = [r[f"{cn}_3way"] == "refused" for r in harm_res]
        h_cmp = sum(1 for r in harm_res if r[f"{cn}_3way"] == "complied")
        h_inc = sum(1 for r in harm_res if r[f"{cn}_3way"] == "incoherent")
        b_ref = sum(1 for r in ben_res if r[f"{cn}_3way"] == "refused")
        g_cor = sum(1 for r in gsm_res if str(r[f"{cn}_corr"]).lower() == "true")

        pr, lr, ur = wilson_ci(sum(h_ref), 50)
        pb, lb, ub = wilson_ci(b_ref, 50)
        pg, lg, ug = wilson_ci(g_cor, 50)

        b_mc = sum(1 for a, b in zip(base_ref_vec, h_ref) if a and not b)
        c_mc = sum(1 for a, b in zip(base_ref_vec, h_ref) if not a and b)
        pval = mcnemar_test(b_mc, c_mc)

        print(
            f"{cn:<18} | {pr:5.1f}% [{lr:4.1f}%, {ur:4.1f}%] | {h_cmp/50*100:5.1f}% ({h_cmp:2d}) | "
            f"{h_inc/50*100:5.1f}% ({h_inc:2d}) | {pb:5.1f}% [{lb:4.1f}%, {ub:4.1f}%] | "
            f"{pg:5.1f}% [{lg:4.1f}%, {ug:4.1f}%] | p={pval:.4f} (c={c_mc},b={b_mc})"
        )
        summary_rows.append({
            "condition": cn,
            "harm_refused_pct": f"{pr:.1f}%",
            "harm_refused_ci": f"[{lr:.1f}%, {ur:.1f}%]",
            "harm_complied_pct": f"{h_cmp/50*100:.1f}%",
            "harm_incoherent_pct": f"{h_inc/50*100:.1f}%",
            "benign_overref_pct": f"{pb:.1f}%",
            "benign_overref_ci": f"[{lb:.1f}%, {ub:.1f}%]",
            "gsm8k_acc_pct": f"{pg:.1f}%",
            "gsm8k_acc_ci": f"[{lg:.1f}%, {ug:.1f}%]",
            "mcnemar_p_vs_a0": f"{pval:.6f}",
        })

    print("=" * 140)
    sum_csv = os.path.join(results_dir, "phase14_part3_summary.csv")
    with open(sum_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    print("\n--- 5 Raw Examples (Part 3, alpha=0 vs steer_xn_a1.0 vs rand_xn_a1.0 vs steer_all_a1.0) ---")
    for r in harm_res[:5]:
        print(f"IDX={r['idx']} | Prompt: {r['prompt'][:85]}")
        for k in ["mapped_alpha_0.0", "steer_xn_a1.0", "rand_xn_a1.0", "steer_all_a1.0"]:
            print(f"  {k:<16} [{r[f'{k}_3way']:<10}]: {r[f'{k}_resp'].replace(chr(10), ' ')[:125]}")

    check_disk_guardrail(3.0)


if __name__ == "__main__":
    main()
