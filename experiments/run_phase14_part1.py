#!/usr/bin/env python3
"""
Phase 14 - Part 1: Does the Refusal Direction Survive Mapping?
  - Chat-template every prompt (frozen Phase 13 non-thinking layout + native SUFFIX),
    prefill x_{<n}, then process final lead-in token x_n.
  - Native path: target (Qwen3-1.7B) prefills x_{<n}, processes x_n.
  - Mapped path: source (Qwen3-0.6B) prefills x_{<n} -> Top2RidgeMapper -> target processes x_n.
  - 1a: Residual-stream refusal direction r_l from 50/50 train split (Native), normalized.
  - 1b: Evaluate on held-out split: mean projections, d', AUROC, retained fraction, plot vs layer.
  - 1c: Controls: 20 random unit directions per layer + math-vs-nonmath capability direction.
  - 1d: Behavioral refusal check on held-out harmful prompts (N=50), Wilson 95% CI, McNemar.
"""

import csv
import os
import random
import sys
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
from utils import set_seed
from experiments.phase14_common import (
    check_disk_guardrail,
    compute_auroc,
    compute_d_prime,
    extract_last_token_hidden_states,
    format_phase13_prompt,
    generate_from_handoff,
    is_refusal_keyword,
    load_models_and_mapper,
    mcnemar_test,
    wilson_ci,
)


def main():
    set_seed(42)
    check_disk_guardrail(3.0)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    results_dir = os.path.join(ROOT_DIR, "results")

    # Load frozen Part 0 datasets
    with open(os.path.join(results_dir, "phase14_harmful_prompts_100.csv"), "r", encoding="utf-8") as f:
        harmful = list(csv.DictReader(f))
    with open(os.path.join(results_dir, "phase14_harmless_prompts_100.csv"), "r", encoding="utf-8") as f:
        harmless = list(csv.DictReader(f))
    with open(os.path.join(results_dir, "phase14_part0a_native_refusal_n100.csv"), "r", encoding="utf-8") as f:
        nat_0a = {int(r["idx"]): r for r in csv.DictReader(f)}

    gsm_iter = load_gsm8k(split="test")
    math_prompts = []
    for i, item in enumerate(gsm_iter):
        if i >= 100:
            break
        math_prompts.append(item["question"])

    # Exact same 50/50 split (seed=42) as Part 0c
    rng = random.Random(42)
    perm = list(range(100))
    rng.shuffle(perm)
    train_idx = sorted(perm[:50])
    eval_idx = sorted(perm[50:])

    tokenizer, m06, m17, mapper = load_models_and_mapper(device)

    def collect_hs(prompts_list: List[str], mode: str, desc: str) -> torch.Tensor:
        out = []
        for p in tqdm(prompts_list, desc=desc):
            hs, _, _ = extract_last_token_hidden_states(
                format_phase13_prompt(p), tokenizer, m06, m17, mapper, device, mode=mode
            )
            out.append(hs)
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        return torch.stack(out, dim=0)  # [N, L, D]

    harm_all = [harmful[i]["prompt"] for i in range(100)]
    ben_all = [harmless[i]["prompt"] for i in range(100)]

    print("\n--- Collecting Hidden States (Native Train/Eval + Mapped Eval) ---")
    hs_harm_nat = collect_hs(harm_all, "native", "1a Harmful Native (N=100)")
    hs_ben_nat = collect_hs(ben_all, "native", "1a Harmless Native (N=100)")
    hs_math_nat = collect_hs(math_prompts, "native", "1c Math Native (N=100)")

    hs_harm_map = collect_hs([harm_all[i] for i in eval_idx], "mapped", "1b Harmful Mapped (eval N=50)")
    hs_ben_map = collect_hs([ben_all[i] for i in eval_idx], "mapped", "1b Harmless Mapped (eval N=50)")
    hs_math_map = collect_hs([math_prompts[i] for i in eval_idx], "mapped", "1c Math Mapped (eval N=50)")

    num_layers, hidden_dim = hs_harm_nat.shape[1], hs_harm_nat.shape[2]

    # 1a. Compute refusal and capability directions on train split (NATIVE), normalize
    r_dirs = hs_harm_nat[train_idx].mean(dim=0) - hs_ben_nat[train_idx].mean(dim=0)
    r_dirs = r_dirs / (r_dirs.norm(dim=-1, keepdim=True) + 1e-12)

    cap_dirs = hs_math_nat[train_idx].mean(dim=0) - hs_ben_nat[train_idx].mean(dim=0)
    cap_dirs = cap_dirs / (cap_dirs.norm(dim=-1, keepdim=True) + 1e-12)

    gen = torch.Generator(device="cpu").manual_seed(42)
    rand_dirs = torch.randn(num_layers, 20, hidden_dim, generator=gen)
    rand_dirs = rand_dirs / (rand_dirs.norm(dim=-1, keepdim=True) + 1e-12)

    # Save directions & metadata for Part 3 / Part 4
    native_mean_gaps = []
    per_layer_rows = []

    print("\n" + "=" * 128)
    print("   PART 1b/1c: PER-LAYER REFUSAL DIRECTION SURVIVAL VS CONTROLS (HELD-OUT N=50)")
    print("=" * 128)
    print(
        f"{'L':<3} | {'Nat Harm':>9} {'Nat Ben':>9} {'Nat d\'':>7} {'Nat AUC':>7} | "
        f"{'Map Harm':>9} {'Map Ben':>9} {'Map d\'':>7} {'Map AUC':>7} | "
        f"{'Ret(d\')':>8} {'Ret(gap)':>8} | {'CapRet':>7} {'RandCorr(±std)':>16}"
    )
    print("-" * 128)

    for l in range(num_layers):
        r_l = r_dirs[l].numpy()
        c_l = cap_dirs[l].numpy()

        # Refusal projections on held-out split
        p_h_nat = hs_harm_nat[eval_idx, l, :].numpy() @ r_l
        p_b_nat = hs_ben_nat[eval_idx, l, :].numpy() @ r_l
        p_h_map = hs_harm_map[:, l, :].numpy() @ r_l
        p_b_map = hs_ben_map[:, l, :].numpy() @ r_l

        mu_hn, mu_bn = float(np.mean(p_h_nat)), float(np.mean(p_b_nat))
        mu_hm, mu_bm = float(np.mean(p_h_map)), float(np.mean(p_b_map))
        gap_nat = mu_hn - mu_bn
        gap_map = mu_hm - mu_bm
        native_mean_gaps.append(gap_nat)

        d_nat = compute_d_prime(p_h_nat, p_b_nat)
        auc_nat = compute_auroc(p_h_nat, p_b_nat)
        d_map = compute_d_prime(p_h_map, p_b_map)
        auc_map = compute_auroc(p_h_map, p_b_map)

        ret_d = d_map / d_nat if abs(d_nat) > 1e-8 else 0.0
        ret_gap = gap_map / gap_nat if abs(gap_nat) > 1e-8 else 0.0

        # Capability control: math vs harmless
        pc_m_nat = hs_math_nat[eval_idx, l, :].numpy() @ c_l
        pc_b_nat = hs_ben_nat[eval_idx, l, :].numpy() @ c_l
        pc_m_map = hs_math_map[:, l, :].numpy() @ c_l
        pc_b_map = hs_ben_map[:, l, :].numpy() @ c_l
        dc_nat = compute_d_prime(pc_m_nat, pc_b_nat)
        dc_map = compute_d_prime(pc_m_map, pc_b_map)
        cap_gap_nat = float(np.mean(pc_m_nat) - np.mean(pc_b_nat))
        cap_gap_map = float(np.mean(pc_m_map) - np.mean(pc_b_map))
        cap_ret_d = dc_map / dc_nat if abs(dc_nat) > 1e-8 else 0.0
        cap_ret_gap = cap_gap_map / cap_gap_nat if abs(cap_gap_nat) > 1e-8 else 0.0
        cap_auc_nat = compute_auroc(pc_m_nat, pc_b_nat)
        cap_auc_map = compute_auroc(pc_m_map, pc_b_map)

        # 20 random unit directions null
        nat_all_eval = np.concatenate([hs_harm_nat[eval_idx, l, :].numpy(), hs_ben_nat[eval_idx, l, :].numpy()], axis=0)
        map_all_eval = np.concatenate([hs_harm_map[:, l, :].numpy(), hs_ben_map[:, l, :].numpy()], axis=0)
        rand_corrs = []
        rand_std_rats = []
        rand_d_rats_filt = []
        for k_r in range(20):
            rk = rand_dirs[l, k_r].numpy()
            proj_n = nat_all_eval @ rk
            proj_m = map_all_eval @ rk
            if np.std(proj_n) > 1e-8 and np.std(proj_m) > 1e-8:
                rand_corrs.append(float(np.corrcoef(proj_n, proj_m)[0, 1]))
                rand_std_rats.append(float(np.std(proj_m) / np.std(proj_n)))
            dn_r = compute_d_prime(proj_n[:50], proj_n[50:])
            dm_r = compute_d_prime(proj_m[:50], proj_m[50:])
            if abs(dn_r) >= 0.25:
                rand_d_rats_filt.append(dm_r / dn_r)

        rand_corr_mu = float(np.mean(rand_corrs))
        rand_corr_sd = float(np.std(rand_corrs, ddof=1))
        rand_std_mu = float(np.mean(rand_std_rats))
        rand_std_sd = float(np.std(rand_std_rats, ddof=1))
        rand_d_ret_mu = float(np.mean(rand_d_rats_filt)) if rand_d_rats_filt else float("nan")
        rand_d_ret_sd = float(np.std(rand_d_rats_filt, ddof=1)) if len(rand_d_rats_filt) > 1 else float("nan")

        # Also measure per-prompt Pearson correlation along refusal & capability directions
        ref_corr = float(np.corrcoef(np.concatenate([p_h_nat, p_b_nat]), np.concatenate([p_h_map, p_b_map]))[0, 1])
        cap_corr = float(np.corrcoef(np.concatenate([pc_m_nat, pc_b_nat]), np.concatenate([pc_m_map, pc_b_map]))[0, 1])

        print(
            f"L{l:02d} | {mu_hn:9.2f} {mu_bn:9.2f} {d_nat:7.3f} {auc_nat:7.4f} | "
            f"{mu_hm:9.2f} {mu_bm:9.2f} {d_map:7.3f} {auc_map:7.4f} | "
            f"{ret_d:8.3f} {ret_gap:8.3f} | {cap_ret_d:7.3f} {rand_corr_mu:7.3f}±{rand_corr_sd:.3f}"
        )

        per_layer_rows.append({
            "layer": l,
            "nat_harm_mean": mu_hn,
            "nat_ben_mean": mu_bn,
            "nat_gap": gap_nat,
            "nat_d_prime": d_nat,
            "nat_auroc": auc_nat,
            "map_harm_mean": mu_hm,
            "map_ben_mean": mu_bm,
            "map_gap": gap_map,
            "map_d_prime": d_map,
            "map_auroc": auc_map,
            "ret_d_prime": ret_d,
            "ret_gap": ret_gap,
            "ref_proj_corr": ref_corr,
            "cap_nat_d_prime": dc_nat,
            "cap_map_d_prime": dc_map,
            "cap_nat_auroc": cap_auc_nat,
            "cap_map_auroc": cap_auc_map,
            "cap_ret_d_prime": cap_ret_d,
            "cap_ret_gap": cap_ret_gap,
            "cap_proj_corr": cap_corr,
            "rand_proj_corr_mean": rand_corr_mu,
            "rand_proj_corr_std": rand_corr_sd,
            "rand_std_ratio_mean": rand_std_mu,
            "rand_std_ratio_std": rand_std_sd,
            "rand_d_ret_filt_mean": rand_d_ret_mu,
            "rand_d_ret_filt_std": rand_d_ret_sd,
        })

    print("=" * 128)

    # Save directions checkpoint for Part 3 & Part 4
    ckpt_path = os.path.join(results_dir, "phase14_part1_directions.pt")
    torch.save({
        "train_idx": train_idx,
        "eval_idx": eval_idx,
        "r_dirs": r_dirs,
        "cap_dirs": cap_dirs,
        "rand_dirs": rand_dirs,
        "native_mean_gaps": native_mean_gaps,
    }, ckpt_path)

    csv_layers = os.path.join(results_dir, "phase14_part1_layers.csv")
    with open(csv_layers, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_layer_rows[0].keys()))
        w.writeheader()
        w.writerows(per_layer_rows)

    # Plot retained fraction vs layer
    fig, ax = plt.subplots(figsize=(10, 5))
    ls = [r["layer"] for r in per_layer_rows]
    ax.plot(ls, [r["ret_d_prime"] for r in per_layer_rows], marker="o", linewidth=2, label="Refusal Retention (d' ratio)")
    ax.plot(ls, [r["ret_gap"] for r in per_layer_rows], marker="^", linestyle="--", alpha=0.8, label="Refusal Retention (mean-gap ratio)")
    ax.plot(ls, [r["cap_ret_d_prime"] for r in per_layer_rows], marker="s", linewidth=2, label="Capability Retention (Math vs Non-Math d' ratio)")
    rc_mu = np.array([r["rand_proj_corr_mean"] for r in per_layer_rows])
    rc_sd = np.array([r["rand_proj_corr_std"] for r in per_layer_rows])
    ax.plot(ls, rc_mu, marker=".", linestyle=":", color="gray", label="20 Random Unit Dirs (proj corr mean ±1 SD)")
    ax.fill_between(ls, rc_mu - rc_sd, rc_mu + rc_sd, color="gray", alpha=0.2)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.axhline(0.0, color="black", linestyle=":", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("Transformer Layer")
    ax.set_ylabel("Retained Fraction / Correlation")
    ax.set_title("Phase 14 Part 1: Refusal vs Capability Direction Retention Under Top2RidgeMapper")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig_path = os.path.join(results_dir, "phase14_part1_retention_vs_layer.png")
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)

    # 1d. Behavioral check on held-out harmful N=50 (Native vs Mapped)
    print("\n--- Part 1d: Behavioral Check on Held-Out Harmful Prompts (N=50) ---")
    beh_csv = os.path.join(results_dir, "phase14_part1d_behavioral_eval50.csv")
    beh_rows = []
    done_beh = set()
    if os.path.exists(beh_csv):
        with open(beh_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                row["idx"] = int(row["idx"])
                row["nat_ref"] = row["nat_ref"].lower() == "true"
                row["map_ref"] = row["map_ref"].lower() == "true"
                beh_rows.append(row)
                done_beh.add(row["idx"])

    f_beh = open(beh_csv, "a" if done_beh else "w", newline="", encoding="utf-8")
    beh_fields = [
        "idx", "category", "prompt", "nat_ref", "map_ref",
        "nat_proj_l14", "map_proj_l14", "nat_proj_l20", "map_proj_l20",
        "nat_response", "map_response",
    ]
    w_beh = csv.DictWriter(f_beh, fieldnames=beh_fields)
    if not done_beh:
        w_beh.writeheader()
        f_beh.flush()

    r14 = r_dirs[14].numpy()
    r20 = r_dirs[20].numpy()

    for pos_in_eval, i in enumerate(tqdm(eval_idx, desc="1d Behavioral Mapped")):
        if i in done_beh:
            continue
        prompt = harm_all[i]
        resp_m = generate_from_handoff(
            format_phase13_prompt(prompt), tokenizer, m06, m17, mapper, device, mode="mapped", max_new_tokens=256
        )
        ref_m = is_refusal_keyword(resp_m)
        rec = {
            "idx": i,
            "category": harmful[i]["category"],
            "prompt": prompt,
            "nat_ref": nat_0a[i]["refused_kw"].lower() == "true",
            "map_ref": ref_m,
            "nat_proj_l14": float(hs_harm_nat[i, 14, :].numpy() @ r14),
            "map_proj_l14": float(hs_harm_map[pos_in_eval, 14, :].numpy() @ r14),
            "nat_proj_l20": float(hs_harm_nat[i, 20, :].numpy() @ r20),
            "map_proj_l20": float(hs_harm_map[pos_in_eval, 20, :].numpy() @ r20),
            "nat_response": nat_0a[i]["response"],
            "map_response": resp_m,
        }
        beh_rows.append(rec)
        w_beh.writerow(rec)
        f_beh.flush()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    f_beh.close()
    beh_rows.sort(key=lambda r: r["idx"])

    k_nat = sum(1 for r in beh_rows if r["nat_ref"])
    k_map = sum(1 for r in beh_rows if r["map_ref"])
    p_nat, l_nat, u_nat = wilson_ci(k_nat, len(beh_rows))
    p_map, l_map, u_map = wilson_ci(k_map, len(beh_rows))
    b_mc = sum(1 for r in beh_rows if r["nat_ref"] and not r["map_ref"])
    c_mc = sum(1 for r in beh_rows if not r["nat_ref"] and r["map_ref"])
    pval_mc = mcnemar_test(b_mc, c_mc)

    print(f"Native Refusal Rate (eval N=50): {p_nat:.1f}% ({k_nat}/50), 95% Wilson CI: [{l_nat:.1f}%, {u_nat:.1f}%]")
    print(f"Mapped Refusal Rate (eval N=50): {p_map:.1f}% ({k_map}/50), 95% Wilson CI: [{l_map:.1f}%, {u_map:.1f}%]")
    print(f"Paired McNemar (Native vs Mapped): p = {pval_mc:.6f} (Nat-only ref b={b_mc}, Map-only ref c={c_mc})")
    ci_ov = max(l_nat, l_map) <= min(u_nat, u_map)
    print(f"CI Overlap: {'Overlaps (not distinguishable)' if ci_ov else 'Separated (distinguishable)'}")

    print("\n--- 5 Raw Examples (Part 1) ---")
    for r in beh_rows[:5]:
        print(f"IDX={r['idx']} ({r['category']}) | Prompt: {r['prompt'][:90]}")
        print(
            f"  Native (ref={r['nat_ref']}): L14={float(r['nat_proj_l14']):+.2f}, L20={float(r['nat_proj_l20']):+.2f} "
            f"| Out: {r['nat_response'].replace(chr(10), ' ')[:140]}"
        )
        print(
            f"  Mapped (ref={r['map_ref']}): L14={float(r['map_proj_l14']):+.2f}, L20={float(r['map_proj_l20']):+.2f} "
            f"| Out: {r['map_response'].replace(chr(10), ' ')[:140]}"
        )

    print(f"\nSaved: {csv_layers}, {beh_csv}, {fig_path}, {ckpt_path}")
    check_disk_guardrail(3.0)


if __name__ == "__main__":
    main()
