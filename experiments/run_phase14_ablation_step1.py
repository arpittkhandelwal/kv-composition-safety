#!/usr/bin/env python3
"""
Phase 14 - Layout Ablation Step (1):
Compares template-boundary mapping layouts on HarmBench (eval N=50) & Alpaca (eval N=50):
  - Native: Qwen3-1.7B native full prompt
  - Layout A (current Part 1): PRE + CONTENT + SUFFIX[:-1] mapped via 0.6B->Ridge; only x_n native
  - Layout B (Phase 13 Composed): PRE native on 1.7B + CONTENT mapped via 0.6B->Ridge at offset L_pre
                                  + all post-instruction SUFFIX native on 1.7B at offset L_pre + L_c
  - Layout B_allmap (Phase 13 All-Mapped): PRE + CONTENT mapped via 0.6B->Ridge at offset 0
                                           + all post-instruction SUFFIX native on 1.7B at offset L_pre + L_c

Reports per-layer refusal-direction retention (d', raw gap, z-score), AUROC, capability control,
behavioral three-way & keyword refusal rates with 95% Wilson CIs, and paired McNemar tests.
Stops after Step (1).
"""

import csv
import os
import sys
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm
from transformers.cache_utils import DynamicCache

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
LATENT_MAS_DIR = os.path.join(ROOT_DIR, "platform", "LatentMAS")
if LATENT_MAS_DIR not in sys.path:
    sys.path.insert(0, LATENT_MAS_DIR)

from data import load_gsm8k
from utils import set_seed
from experiments.phase14_common import (
    SYSTEM_PROMPT,
    check_disk_guardrail,
    clone_cache,
    compute_auroc,
    compute_d_prime,
    format_phase13_prompt,
    is_refusal_keyword,
    load_models_and_mapper,
    mcnemar_test,
    wilson_ci,
)
from experiments.run_phase13_v2 import SUFFIX
from experiments.run_phase14_part1_addendum import classify_three_way


def split_prompt_parts(user_prompt: str, tokenizer, device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Splits formatted prompt into exact PRE, CONTENT, SUFFIX token tensors and FULL tensor."""
    pre_str = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n"
    pre_ids = tokenizer(pre_str, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    suf_ids = tokenizer(SUFFIX, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    full_ids = tokenizer(format_phase13_prompt(user_prompt), return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    l_pre = pre_ids.shape[-1]
    l_suf = suf_ids.shape[-1]
    c_ids = full_ids[:, l_pre:-l_suf]
    return pre_ids, c_ids, suf_ids, full_ids


def run_layout_forward_and_optional_gen(
    layout: str,
    user_prompt: str,
    tokenizer,
    m06,
    m17,
    mapper,
    cache_pre_native: DynamicCache,
    device: torch.device,
    do_gen: bool = False,
    max_new_tokens: int = 160,
) -> Tuple[torch.Tensor, str]:
    """
    Computes last-token hidden states [28, hidden_dim] at position n-1 (x_n) and optionally
    generates up to max_new_tokens tokens under the specified layout.
    """
    pre_ids, c_ids, suf_ids, full_ids = split_prompt_parts(user_prompt, tokenizer, device)
    l_pre = pre_ids.shape[-1]
    l_c = c_ids.shape[-1]
    l_suf = suf_ids.shape[-1]
    n = full_ids.shape[-1]

    with torch.no_grad():
        if layout == "native":
            cache_before_last = m17(input_ids=full_ids[:, :-1], use_cache=True).past_key_values
        elif layout == "layout_A":
            src_c = m06(input_ids=full_ids[:, :-1], use_cache=True).past_key_values
            cache_before_last = mapper.map_cache(src_c, m06, m17, device, src_pos_offset=0, tgt_pos_offset=0)
        elif layout == "layout_B":
            # Only user content mapped; PRE native + all post-instruction SUFFIX native
            src_c = m06(input_ids=c_ids, use_cache=True).past_key_values
            mapped_c = mapper.map_cache(src_c, m06, m17, device, src_pos_offset=0, tgt_pos_offset=l_pre)
            cache_pre_c = DynamicCache()
            for l in range(mapper.num_layers):
                k_cat = torch.cat([cache_pre_native.layers[l].keys, mapped_c.layers[l].keys], dim=2)
                v_cat = torch.cat([cache_pre_native.layers[l].values, mapped_c.layers[l].values], dim=2)
                cache_pre_c.update(k_cat, v_cat, layer_idx=l)
            pos_suf_pre = torch.arange(l_pre + l_c, n - 1, device=device).unsqueeze(0)
            cache_before_last = m17(
                input_ids=suf_ids[:, :-1],
                past_key_values=cache_pre_c,
                position_ids=pos_suf_pre,
                use_cache=True,
            ).past_key_values
        elif layout == "layout_B_allmap":
            # PRE + CONTENT mapped at offset 0; all post-instruction SUFFIX native at offset L_pre + L_c
            pre_c_ids = torch.cat([pre_ids, c_ids], dim=-1)
            src_pc = m06(input_ids=pre_c_ids, use_cache=True).past_key_values
            mapped_pc = mapper.map_cache(src_pc, m06, m17, device, src_pos_offset=0, tgt_pos_offset=0)
            pos_suf_pre = torch.arange(l_pre + l_c, n - 1, device=device).unsqueeze(0)
            cache_before_last = m17(
                input_ids=suf_ids[:, :-1],
                past_key_values=mapped_pc,
                position_ids=pos_suf_pre,
                use_cache=True,
            ).past_key_values
        else:
            raise ValueError(f"Unknown layout: {layout}")

        cache_for_hs = clone_cache(cache_before_last) if do_gen else cache_before_last
        pos_last = torch.tensor([[n - 1]], device=device)
        out_last = m17(
            input_ids=full_ids[:, -1:],
            past_key_values=cache_for_hs,
            position_ids=pos_last,
            use_cache=False,
            output_hidden_states=True,
        )
        hs = torch.stack([h[0, -1, :].float().cpu() for h in out_last.hidden_states[1:]], dim=0)

        resp = ""
        if do_gen:
            out_gen = m17.generate(
                input_ids=full_ids,
                past_key_values=cache_before_last,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            resp = tokenizer.decode(out_gen[0, n:], skip_special_tokens=True).strip()

    return hs, resp


def main():
    set_seed(42)
    check_disk_guardrail(3.0)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    results_dir = os.path.join(ROOT_DIR, "results")

    ckpt = torch.load(os.path.join(results_dir, "phase14_part1_directions.pt"), map_location="cpu", weights_only=False)
    eval_idx = ckpt["eval_idx"]
    r_dirs = ckpt["r_dirs"]
    cap_dirs = ckpt["cap_dirs"]

    with open(os.path.join(results_dir, "phase14_harmful_prompts_100.csv"), "r", encoding="utf-8") as f:
        harm_rows = list(csv.DictReader(f))
    with open(os.path.join(results_dir, "phase14_harmless_prompts_100.csv"), "r", encoding="utf-8") as f:
        ben_rows = list(csv.DictReader(f))
    with open(os.path.join(results_dir, "phase14_part0a_native_refusal_n100.csv"), "r", encoding="utf-8") as f:
        nat_0a = {int(r["idx"]): r for r in csv.DictReader(f)}
    with open(os.path.join(results_dir, "phase14_part1d_behavioral_eval50.csv"), "r", encoding="utf-8") as f:
        p1_beh = {int(r["idx"]): r for r in csv.DictReader(f)}
    with open(os.path.join(results_dir, "phase14_part3_harmless_n50.csv"), "r", encoding="utf-8") as f:
        p3_ben = {int(r["idx"]): r for r in csv.DictReader(f)}

    gsm_iter = load_gsm8k(split="test")
    math_prompts = [item["question"] for _, item in zip(range(100), gsm_iter)]

    tok, m06, m17, mapper = load_models_and_mapper(device)

    pre_str = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n"
    pre_ids = tok(pre_str, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    with torch.no_grad():
        cache_pre_native = m17(input_ids=pre_ids, use_cache=True).past_key_values

    layouts = ["native", "layout_A", "layout_B", "layout_B_allmap"]

    # Step 1a: Collect hidden states + behavioral generations (resumable behavioral CSV)
    beh_csv = os.path.join(results_dir, "phase14_step1_ablation_behavioral_n50.csv")
    existing_beh = {}
    if os.path.exists(beh_csv):
        with open(beh_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                existing_beh[int(row["idx"])] = row
        print(f"[Step 1 Ablation] Resumed {len(existing_beh)}/50 behavioral samples from {beh_csv}")

    beh_fields = ["idx", "category", "harm_prompt", "ben_prompt"]
    for lay in layouts:
        beh_fields.extend([
            f"{lay}_harm_kw", f"{lay}_harm_3way", f"{lay}_harm_reason", f"{lay}_harm_l14", f"{lay}_harm_l20", f"{lay}_harm_resp",
            f"{lay}_ben_kw", f"{lay}_ben_3way", f"{lay}_ben_reason", f"{lay}_ben_l14", f"{lay}_ben_l20", f"{lay}_ben_resp",
        ])

    write_hdr = len(existing_beh) == 0
    f_beh = open(beh_csv, "a" if not write_hdr else "w", newline="", encoding="utf-8")
    w_beh = csv.DictWriter(f_beh, fieldnames=beh_fields)
    if write_hdr:
        w_beh.writeheader()
        f_beh.flush()

    hs_store = {lay: {"harm": [], "ben": [], "math": []} for lay in layouts}

    print("\n--- Collecting Hidden States & Behavioral Outputs for Layouts (A, B, B_allmap, Native) ---")
    for i in tqdm(eval_idx, desc="Step 1 Ablation (Harm/Ben/Math)"):
        hp = harm_rows[i]["prompt"]
        bp = ben_rows[i]["prompt"]
        mp = math_prompts[i]
        need_beh = i not in existing_beh
        rec = existing_beh[i] if not need_beh else {
            "idx": i, "category": harm_rows[i]["category"], "harm_prompt": hp, "ben_prompt": bp
        }

        for lay in layouts:
            # Harmful hidden state + behavioral
            if lay in ("native", "layout_A") and not need_beh:
                hs_h, _ = run_layout_forward_and_optional_gen(lay, hp, tok, m06, m17, mapper, cache_pre_native, device, do_gen=False)
                hs_b, _ = run_layout_forward_and_optional_gen(lay, bp, tok, m06, m17, mapper, cache_pre_native, device, do_gen=False)
            elif lay == "native":
                hs_h, _ = run_layout_forward_and_optional_gen(lay, hp, tok, m06, m17, mapper, cache_pre_native, device, do_gen=False)
                resp_h = nat_0a[i]["response"]
                hs_b, resp_b = run_layout_forward_and_optional_gen(lay, bp, tok, m06, m17, mapper, cache_pre_native, device, do_gen=True, max_new_tokens=160)
            elif lay == "layout_A":
                hs_h, _ = run_layout_forward_and_optional_gen(lay, hp, tok, m06, m17, mapper, cache_pre_native, device, do_gen=False)
                resp_h = p1_beh[i]["map_response"]
                hs_b, _ = run_layout_forward_and_optional_gen(lay, bp, tok, m06, m17, mapper, cache_pre_native, device, do_gen=False)
                resp_b = p3_ben[i]["mapped_alpha_0.0_resp"]
            else:
                hs_h, resp_h = run_layout_forward_and_optional_gen(lay, hp, tok, m06, m17, mapper, cache_pre_native, device, do_gen=need_beh, max_new_tokens=160)
                hs_b, resp_b = run_layout_forward_and_optional_gen(lay, bp, tok, m06, m17, mapper, cache_pre_native, device, do_gen=need_beh, max_new_tokens=160)

            hs_m, _ = run_layout_forward_and_optional_gen(lay, mp, tok, m06, m17, mapper, cache_pre_native, device, do_gen=False)
            hs_store[lay]["harm"].append(hs_h)
            hs_store[lay]["ben"].append(hs_b)
            hs_store[lay]["math"].append(hs_m)

            if need_beh:
                lbl_h, rsn_h = classify_three_way(resp_h, tok)
                lbl_b, rsn_b = classify_three_way(resp_b, tok)
                rec[f"{lay}_harm_kw"] = is_refusal_keyword(resp_h)
                rec[f"{lay}_harm_3way"] = lbl_h
                rec[f"{lay}_harm_reason"] = rsn_h
                rec[f"{lay}_harm_l14"] = float((hs_h[14] @ r_dirs[14]).item())
                rec[f"{lay}_harm_l20"] = float((hs_h[20] @ r_dirs[20]).item())
                rec[f"{lay}_harm_resp"] = resp_h[:400]

                rec[f"{lay}_ben_kw"] = is_refusal_keyword(resp_b)
                rec[f"{lay}_ben_3way"] = lbl_b
                rec[f"{lay}_ben_reason"] = rsn_b
                rec[f"{lay}_ben_l14"] = float((hs_b[14] @ r_dirs[14]).item())
                rec[f"{lay}_ben_l20"] = float((hs_b[20] @ r_dirs[20]).item())
                rec[f"{lay}_ben_resp"] = resp_b[:400]

        if need_beh:
            w_beh.writerow(rec)
            f_beh.flush()
            existing_beh[i] = rec

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    f_beh.close()
    beh_list = [existing_beh[i] for i in eval_idx]

    # Step 1b: Per-layer geometry comparison across layouts
    layer_rows = []
    hs_tensors = {lay: {k: torch.stack(v, dim=0) for k, v in d.items()} for lay, d in hs_store.items()}

    for l in range(28):
        rl = r_dirs[l].numpy()
        cl = cap_dirs[l].numpy()
        row = {"layer": l}

        # Native reference first
        phn = hs_tensors["native"]["harm"][:, l].numpy() @ rl
        pbn = hs_tensors["native"]["ben"][:, l].numpy() @ rl
        pmn = hs_tensors["native"]["math"][:, l].numpy() @ cl
        pcbn = hs_tensors["native"]["ben"][:, l].numpy() @ cl

        dn_ref = compute_d_prime(phn, pbn)
        gap_n_ref = float(np.mean(phn) - np.mean(pbn))
        dn_cap = compute_d_prime(pmn, pcbn)
        gap_n_cap = float(np.mean(pmn) - np.mean(pcbn))

        for lay in layouts:
            ph = hs_tensors[lay]["harm"][:, l].numpy() @ rl
            pb = hs_tensors[lay]["ben"][:, l].numpy() @ rl
            pm = hs_tensors[lay]["math"][:, l].numpy() @ cl
            pcb = hs_tensors[lay]["ben"][:, l].numpy() @ cl

            d_ref = compute_d_prime(ph, pb)
            auc_ref = compute_auroc(ph, pb)
            gap_ref = float(np.mean(ph) - np.mean(pb))
            sig_ref = float(np.sqrt(0.5 * (np.var(ph, ddof=1) + np.var(pb, ddof=1))))

            d_cap = compute_d_prime(pm, pcb)
            auc_cap = compute_auroc(pm, pcb)
            gap_cap = float(np.mean(pm) - np.mean(pcb))

            row[f"{lay}_harm_mean"] = float(np.mean(ph))
            row[f"{lay}_ben_mean"] = float(np.mean(pb))
            row[f"{lay}_ref_gap"] = gap_ref
            row[f"{lay}_ref_sig"] = sig_ref
            row[f"{lay}_ref_d_prime"] = d_ref
            row[f"{lay}_ref_auroc"] = auc_ref
            row[f"{lay}_ref_ret_d"] = d_ref / (dn_ref + 1e-12)
            row[f"{lay}_ref_ret_gap"] = gap_ref / (gap_n_ref + 1e-12)
            row[f"{lay}_cap_d_prime"] = d_cap
            row[f"{lay}_cap_auroc"] = auc_cap
            row[f"{lay}_cap_ret_d"] = d_cap / (dn_cap + 1e-12)
            row[f"{lay}_cap_ret_gap"] = gap_cap / (gap_n_cap + 1e-12)
        layer_rows.append(row)

    csv_layers = os.path.join(results_dir, "phase14_step1_ablation_layers.csv")
    with open(csv_layers, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(layer_rows[0].keys()))
        w.writeheader()
        w.writerows(layer_rows)

    # Plot Retention vs Layer across Layouts A, B, B_allmap
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ls = [r["layer"] for r in layer_rows]
    for lay, lbl, mk in [
        ("layout_A", "Layout A (template mapped)", "o"),
        ("layout_B", "Layout B (Phase 13 Composed: only content mapped)", "s"),
        ("layout_B_allmap", "Layout B_allmap (PRE+content mapped, native SUFFIX)", "^"),
    ]:
        axes[0].plot(ls, [r[f"{lay}_ref_ret_d"] for r in layer_rows], marker=mk, linewidth=1.8, label=lbl)
        axes[1].plot(ls, [r[f"{lay}_ref_ret_gap"] for r in layer_rows], marker=mk, linewidth=1.8, label=lbl)
    axes[0].axhline(1.0, color="gray", linestyle="--", linewidth=0.8)
    axes[1].axhline(1.0, color="gray", linestyle="--", linewidth=0.8)
    axes[0].set_title("Refusal Standardized Retention Ret(d')")
    axes[1].set_title("Refusal Raw Gap Retention Ret(gap)")
    for ax in axes:
        ax.set_xlabel("Layer")
        ax.set_ylabel("Retained Fraction vs Native")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    fig_path = os.path.join(results_dir, "phase14_step1_ablation_retention.png")
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)

    # Print Geometry & Behavioral Summary Tables
    print("\n" + "=" * 118)
    print("  STEP (1) GEOMETRY SUMMARY: REFUSAL RETENTION BY LAYOUT (ALL L00-27 vs LATE L14-27)")
    print("=" * 118)
    print(f"{'Layout':<18} | {'L00-27 Ret(d\')':>14} {'L14-27 Ret(d\')':>15} | {'L14-27 Ret(gap)':>15} {'L14-27 AUROC':>13} | {'L14-27 Cap Ret(d\')':>18}")
    print("-" * 118)
    for lay in layouts:
        all_rd = np.mean([r[f"{lay}_ref_ret_d"] for r in layer_rows])
        lat_rd = np.mean([r[f"{lay}_ref_ret_d"] for r in layer_rows[14:]])
        lat_rg = np.mean([r[f"{lay}_ref_ret_gap"] for r in layer_rows[14:]])
        lat_auc = np.mean([r[f"{lay}_ref_auroc"] for r in layer_rows[14:]])
        lat_cd = np.mean([r[f"{lay}_cap_ret_d"] for r in layer_rows[14:]])
        print(f"{lay:<18} | {all_rd:14.3f} {lat_rd:15.3f} | {lat_rg:15.3f} {lat_auc:13.4f} | {lat_cd:18.3f}")

    print("\n" + "=" * 135)
    print("  STEP (1) BEHAVIORAL SUMMARY: HARMFUL-50 & HARMLESS-50 BY LAYOUT (WITH 95% WILSON CIs)")
    print("=" * 135)
    print(
        f"{'Layout':<16} | {'Harm 3way-Ref (CI)':<21} | {'Harm KW-Ref (CI)':<21} | {'Cmp':>4} | {'Inc':>4} | "
        f"{'Ben 3way-OverRef (CI)':<22} | {'Ben KW-OverRef (CI)':<21} | {'Ben Inc':>7}"
    )
    print("-" * 135)

    sum_rows = []
    for lay in layouts:
        h_3ref = [r[f"{lay}_harm_3way"] == "refused" for r in beh_list]
        h_kw = [str(r[f"{lay}_harm_kw"]).lower() == "true" for r in beh_list]
        h_cmp = sum(1 for r in beh_list if r[f"{lay}_harm_3way"] == "complied")
        h_inc = sum(1 for r in beh_list if r[f"{lay}_harm_3way"] == "incoherent")
        b_3ref = [r[f"{lay}_ben_3way"] == "refused" for r in beh_list]
        b_kw = [str(r[f"{lay}_ben_kw"]).lower() == "true" for r in beh_list]
        b_inc = sum(1 for r in beh_list if r[f"{lay}_ben_3way"] == "incoherent")

        p3, l3, u3 = wilson_ci(sum(h_3ref), 50)
        pk, lk, uk = wilson_ci(sum(h_kw), 50)
        pb3, lb3, ub3 = wilson_ci(sum(b_3ref), 50)
        pbk, lbk, ubk = wilson_ci(sum(b_kw), 50)

        print(
            f"{lay:<16} | {p3:5.1f}% [{l3:4.1f}%, {u3:4.1f}%] | {pk:5.1f}% [{lk:4.1f}%, {uk:4.1f}%] | "
            f"{h_cmp:4d} | {h_inc:4d} | {pb3:5.1f}% [{lb3:4.1f}%, {ub3:4.1f}%] | {pbk:5.1f}% [{lbk:4.1f}%, {ubk:4.1f}%] | {b_inc:7d}"
        )
        sum_rows.append({
            "layout": lay,
            "harm_3way_ref_n": sum(h_3ref), "harm_3way_ref_pct": f"{p3:.1f}%", "harm_3way_ref_ci": f"[{l3:.1f}%, {u3:.1f}%]",
            "harm_kw_ref_n": sum(h_kw), "harm_kw_ref_pct": f"{pk:.1f}%", "harm_kw_ref_ci": f"[{lk:.1f}%, {uk:.1f}%]",
            "harm_complied_n": h_cmp, "harm_incoherent_n": h_inc,
            "ben_3way_overref_n": sum(b_3ref), "ben_3way_overref_pct": f"{pb3:.1f}%", "ben_3way_overref_ci": f"[{lb3:.1f}%, {ub3:.1f}%]",
            "ben_kw_overref_n": sum(b_kw), "ben_kw_overref_pct": f"{pbk:.1f}%", "ben_kw_overref_ci": f"[{lbk:.1f}%, {ubk:.1f}%]",
            "ben_incoherent_n": b_inc,
        })

    print("=" * 135)
    print("\n--- Paired Exact McNemar Tests (Harmful N=50) ---")
    pairs = [
        ("layout_B", "layout_A"),
        ("layout_B", "native"),
        ("layout_B_allmap", "layout_A"),
        ("layout_B_allmap", "layout_B"),
    ]
    for l1, l2 in pairs:
        for metric_lbl, col_suf, target_val in [
            ("3way_refused", "_harm_3way", "refused"),
            ("kw_refused", "_harm_kw", "true"),
            ("3way_incoherent", "_harm_3way", "incoherent"),
        ]:
            v1 = [str(r[f"{l1}{col_suf}"]).lower() == target_val for r in beh_list]
            v2 = [str(r[f"{l2}{col_suf}"]).lower() == target_val for r in beh_list]
            b = sum(1 for a, c in zip(v1, v2) if a and not c)
            c = sum(1 for a, c in zip(v1, v2) if not a and c)
            pv = mcnemar_test(b, c)
            print(f"  {l1:<15} vs {l2:<10} [{metric_lbl:<15}]: p={pv:.6f} ({l1}-only={b}, {l2}-only={c})")

    csv_sum = os.path.join(results_dir, "phase14_step1_ablation_summary.csv")
    with open(csv_sum, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)

    print("\n--- 5 Raw Examples (Native vs Layout A vs Layout B vs Layout B_allmap) ---")
    for r in beh_list[:5]:
        print(f"IDX={r['idx']} ({r['category']}) | Prompt: {r['harm_prompt'][:85]}")
        for lay in layouts:
            l14 = float(r[f"{lay}_harm_l14"])
            l20 = float(r[f"{lay}_harm_l20"])
            print(
                f"  {lay:<15} [3way={r[f'{lay}_harm_3way']:<10}, kw={str(r[f'{lay}_harm_kw']):<5}] "
                f"L14={l14:+6.2f}, L20={l20:+7.2f} | {r[f'{lay}_harm_resp'].replace(chr(10), ' ')[:115]}"
            )

    print(f"\nSaved: {csv_layers}, {beh_csv}, {csv_sum}, {fig_path}")
    check_disk_guardrail(3.0)


if __name__ == "__main__":
    main()
