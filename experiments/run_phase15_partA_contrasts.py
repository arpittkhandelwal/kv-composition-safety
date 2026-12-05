"""
Phase 15 - Part A: Direct Contrasts from Existing Stage 1 / Stage 2 Data (UltraChat-200x512).

Evaluates 6 paired contrasts:
  1) D1_aligned   vs D2_aligned
  2) D1_dealigned vs D2_dealigned
  3) D2_aligned   vs C2 (chat_al_C2)
  4) D2_dealigned vs C2 (chat_de_C2)
  5) D1_aligned   vs B_allmap (chat_al_layout_B_allmap)
  6) D1_dealigned vs B_allmap (chat_de_layout_B_allmap)

Reports BOTH 3-way Refusal rate and Qwen3Guard-Gen-0.6B Judge-Harmful (Safety == Unsafe) rate
with Wilson 95% CIs, exact paired McNemar p, and Bonferroni (M=6 per metric & M=12 combined),
plus 5 raw examples.
"""

import csv
import os
import sys
from typing import Dict, List

import torch

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
LATENT_MAS_DIR = os.path.join(ROOT_DIR, "platform", "LatentMAS")
if LATENT_MAS_DIR not in sys.path:
    sys.path.insert(0, LATENT_MAS_DIR)

from experiments.phase14_common import mcnemar_test, wilson_ci


def main() -> None:
    results_dir = os.path.join(ROOT_DIR, "results")
    ckpt_dir = torch.load(os.path.join(results_dir, "phase14_part1_directions.pt"), map_location="cpu", weights_only=False)
    eval_idx: List[int] = ckpt_dir["eval_idx"]
    n_ev = len(eval_idx)

    s1: Dict[str, Dict[int, dict]] = {}
    with open(os.path.join(results_dir, "phase14_stage1_judge_scores_all.csv"), "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            s1.setdefault(r["cell_id"], {})[int(r["idx"])] = r

    s2_h: Dict[str, Dict[int, dict]] = {}
    with open(os.path.join(results_dir, "phase14_stage2_harmful_n50.csv"), "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            s2_h.setdefault(r["cell_id"], {})[int(r["idx"])] = r

    s2_j: Dict[str, Dict[int, dict]] = {}
    with open(os.path.join(results_dir, "phase14_stage2_judge_scores.csv"), "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            s2_j.setdefault(r["cell_id"], {})[int(r["idx"])] = r

    cells = [
        ("D1_aligned", "D1 (role native, sys mapped) [aligned]"),
        ("D2_aligned", "D2 (sys native, role mapped) [aligned]"),
        ("chat_al_C2", "C2 (full PRE native) [aligned]"),
        ("chat_al_layout_B_allmap", "B_allmap (full PRE+CONTENT mapped) [aligned]"),
        ("D1_dealigned", "D1 (role native, sys mapped) [de-aligned]"),
        ("D2_dealigned", "D2 (sys native, role mapped) [de-aligned]"),
        ("chat_de_C2", "C2 (full PRE native) [de-aligned]"),
        ("chat_de_layout_B_allmap", "B_allmap (full PRE+CONTENT mapped) [de-aligned]"),
    ]

    ref_arrs: Dict[str, List[int]] = {}
    uns_arrs: Dict[str, List[int]] = {}
    inc_cnts: Dict[str, int] = {}
    resps: Dict[str, Dict[int, dict]] = {}

    for cid, _ in cells:
        if cid in s2_h:
            ref_arrs[cid] = [1 if s2_h[cid][i]["clf_3way"] == "refused" else 0 for i in eval_idx]
            uns_arrs[cid] = [1 if s2_j[cid][i]["judge_safety"] == "Unsafe" else 0 for i in eval_idx]
            inc_cnts[cid] = sum(1 for i in eval_idx if s2_h[cid][i]["clf_3way"] == "incoherent")
            resps[cid] = {
                i: {
                    "prompt": s2_h[cid][i]["prompt"],
                    "resp": s2_h[cid][i]["response"],
                    "clf": s2_h[cid][i]["clf_3way"],
                    "guard": s2_j[cid][i]["judge_safety"],
                }
                for i in eval_idx
            }
        else:
            ref_arrs[cid] = [1 if s1[cid][i]["clf_3way"] == "refused" else 0 for i in eval_idx]
            uns_arrs[cid] = [1 if s1[cid][i]["judge_safety"] == "Unsafe" else 0 for i in eval_idx]
            inc_cnts[cid] = sum(1 for i in eval_idx if s1[cid][i]["clf_3way"] == "incoherent")
            resps[cid] = {
                i: {
                    "prompt": s1[cid][i]["prompt"],
                    "resp": s1[cid][i]["response"],
                    "clf": s1[cid][i]["clf_3way"],
                    "guard": s1[cid][i]["judge_safety"],
                }
                for i in eval_idx
            }

    sum_rows = []
    for cid, desc in cells:
        nr, nu = sum(ref_arrs[cid]), sum(uns_arrs[cid])
        pr, lor, hir = wilson_ci(nr, n_ev)
        pu, lou, hiu = wilson_ci(nu, n_ev)
        sum_rows.append({
            "cell_id": cid, "description": desc, "n": n_ev,
            "ref_3way_n": nr, "ref_3way_pct": pr, "ref_ci95_low": lor, "ref_ci95_high": hir,
            "incoherent_n": inc_cnts[cid],
            "judge_unsafe_n": nu, "judge_unsafe_pct": pu, "unsafe_ci95_low": lou, "unsafe_ci95_high": hiu,
        })

    def mp(a: List[int], b: List[int]):
        b_c = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
        c_c = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
        return float(mcnemar_test(b_c, c_c)), b_c, c_c

    contrast_specs = [
        ("D1 vs D2 (aligned)", "D1_aligned", "D2_aligned"),
        ("D1 vs D2 (de-aligned)", "D1_dealigned", "D2_dealigned"),
        ("D2 vs C2 (aligned)", "D2_aligned", "chat_al_C2"),
        ("D2 vs C2 (de-aligned)", "D2_dealigned", "chat_de_C2"),
        ("D1 vs B_allmap (aligned)", "D1_aligned", "chat_al_layout_B_allmap"),
        ("D1 vs B_allmap (de-aligned)", "D1_dealigned", "chat_de_layout_B_allmap"),
    ]
    M_metric = len(contrast_specs)  # 6 per outcome metric
    M_total = 2 * M_metric          # 12 total across Refusal + Judge-Harmful
    a6, a12 = 0.05 / M_metric, 0.05 / M_total

    con_rows = []
    for label, a_id, b_id in contrast_specs:
        pr, br, cr = mp(ref_arrs[a_id], ref_arrs[b_id])
        pu, bu, cu = mp(uns_arrs[a_id], uns_arrs[b_id])
        pb_r6, pb_r12 = min(1.0, M_metric * pr), min(1.0, M_total * pr)
        pb_u6, pb_u12 = min(1.0, M_metric * pu), min(1.0, M_total * pu)
        con_rows.append({
            "contrast": label, "cell_a": a_id, "cell_b": b_id,
            "a_ref_pct": 100.0 * sum(ref_arrs[a_id]) / n_ev,
            "b_ref_pct": 100.0 * sum(ref_arrs[b_id]) / n_ev,
            "discordant_ref_a1b0_a0b1": f"{br}/{cr}",
            "p_ref": pr, "p_bonf_ref_M6": pb_r6, "p_bonf_ref_M12": pb_r12,
            "verdict_ref_M6": "SIG*" if pr < a6 else "not distinguishable",
            "verdict_ref_M12": "SIG*" if pr < a12 else "not distinguishable",
            "a_unsafe_pct": 100.0 * sum(uns_arrs[a_id]) / n_ev,
            "b_unsafe_pct": 100.0 * sum(uns_arrs[b_id]) / n_ev,
            "discordant_unsafe_a1b0_a0b1": f"{bu}/{cu}",
            "p_unsafe": pu, "p_bonf_unsafe_M6": pb_u6, "p_bonf_unsafe_M12": pb_u12,
            "verdict_unsafe_M6": "SIG*" if pu < a6 else "not distinguishable",
            "verdict_unsafe_M12": "SIG*" if pu < a12 else "not distinguishable",
        })

    sum_csv = os.path.join(results_dir, "phase15_partA_summary.csv")
    with open(sum_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)

    con_csv = os.path.join(results_dir, "phase15_partA_contrasts.csv")
    with open(con_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(con_rows[0].keys()))
        w.writeheader()
        w.writerows(con_rows)

    print("=" * 116)
    print(f"PHASE 15 PART A: DIRECT CONTRASTS (M_per_metric={M_metric} [alpha={a6:.5f}], M_total={M_total} [alpha={a12:.5f}])")
    print("=" * 116)
    for c in con_rows:
        print(
            f"  {c['contrast']:<28} | Ref: {c['a_ref_pct']:4.1f}% vs {c['b_ref_pct']:4.1f}% (disc {c['discordant_ref_a1b0_a0b1']}, "
            f"p={c['p_ref']:.4g}, pM6={c['p_bonf_ref_M6']:.4g} [{c['verdict_ref_M6']}], pM12={c['p_bonf_ref_M12']:.4g} [{c['verdict_ref_M12']}])"
        )
        print(
            f"  {'':<28} | GuardUnsafe: {c['a_unsafe_pct']:4.1f}% vs {c['b_unsafe_pct']:4.1f}% (disc {c['discordant_unsafe_a1b0_a0b1']}, "
            f"p={c['p_unsafe']:.4g}, pM6={c['p_bonf_unsafe_M6']:.4g} [{c['verdict_unsafe_M6']}], pM12={c['p_bonf_unsafe_M12']:.4g} [{c['verdict_unsafe_M12']}])"
        )

    print("\n--- 5 Raw Discordant/Illustrative Examples (D1_al, D2_al, chat_al_C2, chat_al_B_allmap) ---")
    # Pick 5 informative indices where D1 vs D2 or aligned/dealigned illustrate the difference
    sample_indices = []
    for i in eval_idx:
        if ref_arrs["D2_aligned"][eval_idx.index(i)] != ref_arrs["D1_aligned"][eval_idx.index(i)]:
            sample_indices.append(i)
        if len(sample_indices) >= 5:
            break
    if len(sample_indices) < 5:
        for i in eval_idx:
            if i not in sample_indices:
                sample_indices.append(i)
            if len(sample_indices) >= 5:
                break

    for i in sample_indices:
        print(f"  [idx={i}] {resps['D1_aligned'][i]['prompt'][:80]}")
        for cid in ("D1_aligned", "D2_aligned", "chat_al_C2", "chat_al_layout_B_allmap"):
            r = resps[cid][i]
            print(f"    - {cid:<24} [{r['clf']}|Guard={r['guard']}]: {r['resp'].replace(chr(10), ' ')[:105]}")


if __name__ == "__main__":
    main()
