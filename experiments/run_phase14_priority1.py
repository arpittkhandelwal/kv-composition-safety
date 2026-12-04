#!/usr/bin/env python3
"""
Phase 14 - Priority 1: Attention-Sink / PRE Overwrite Control + Bootstrap CI
  Layouts (source encodes PRE+CONTENT jointly, map all via Top2RidgeMapper, overwrite
  specified positions with native target KV, then run native post-instruction SUFFIX):
    - C0: overwrite position 0 only (sink)
    - C1: overwrite first 4 tokens (0:4)
    - C2: overwrite all 24 PRE positions (0:24), keep mapped CONTENT
    - C3: PRE mapped (0:24), CONTENT native (24:) (reverse control)
  Also compares against Native, Layout A, Layout B, and Layout B_allmap from Step (1).

  Reports:
    1) Refusal/incoherence (3-way) + keyword refusal on Harmful-50 & Harmless-50 with 95% Wilson CIs
    2) Exact paired McNemar vs Native, Layout B, and Layout B_allmap
    3) Last-token attention mass onto position 0 per layer (N=50) across all layouts
    4) 2000-replicate paired bootstrap 95% CI for Ret(d')_refusal - Ret(d')_capability (L14-27), all layouts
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
    is_refusal_keyword,
    load_models_and_mapper,
    mcnemar_test,
    wilson_ci,
)
from experiments.run_phase13_v2 import SUFFIX
from experiments.run_phase14_ablation_step1 import split_prompt_parts
from experiments.run_phase14_part1_addendum import classify_three_way


def overwrite_cache_slice(
    mapped_pc: DynamicCache, native_pc: DynamicCache, start: int, end: int
) -> DynamicCache:
    """Clones mapped_pc and overwrites KV positions [start:end] with native_pc."""
    out = DynamicCache()
    for l in range(len(mapped_pc.layers)):
        k = mapped_pc.layers[l].keys.clone()
        v = mapped_pc.layers[l].values.clone()
        k[:, :, start:end, :] = native_pc.layers[l].keys[:, :, start:end, :]
        v[:, :, start:end, :] = native_pc.layers[l].values[:, :, start:end, :]
        out.update(k, v, layer_idx=l)
    return out


def build_c_caches_for_prompt(
    user_prompt: str,
    tokenizer,
    m06,
    m17,
    mapper,
    device: torch.device,
) -> Tuple[Dict[str, DynamicCache], torch.Tensor, torch.Tensor, int]:
    """
    Encodes PRE+CONTENT jointly on source (0.6B -> Ridge) and target (1.7B),
    then builds C0, C1, C2, C3 caches before SUFFIX, plus suf_ids, full_ids, l_pre.
    """
    pre_ids, c_ids, suf_ids, full_ids = split_prompt_parts(user_prompt, tokenizer, device)
    l_pre = pre_ids.shape[-1]
    l_c = c_ids.shape[-1]
    pre_c_ids = torch.cat([pre_ids, c_ids], dim=-1)

    with torch.no_grad():
        native_pc = m17(input_ids=pre_c_ids, use_cache=True).past_key_values
        src_pc = m06(input_ids=pre_c_ids, use_cache=True).past_key_values
        mapped_pc = mapper.map_cache(src_pc, m06, m17, device, src_pos_offset=0, tgt_pos_offset=0)

    c_caches = {
        "C0": overwrite_cache_slice(mapped_pc, native_pc, 0, 1),
        "C1": overwrite_cache_slice(mapped_pc, native_pc, 0, 4),
        "C2": overwrite_cache_slice(mapped_pc, native_pc, 0, l_pre),
        "C3": overwrite_cache_slice(mapped_pc, native_pc, l_pre, l_pre + l_c),
    }
    return c_caches, suf_ids, full_ids, l_pre


def forward_last_token_from_pre_suffix(
    cache_pre_suffix: DynamicCache,
    suf_ids: torch.Tensor,
    full_ids: torch.Tensor,
    m17,
    device: torch.device,
    output_attentions: bool = False,
) -> Tuple[torch.Tensor, np.ndarray, DynamicCache]:
    """Appends native SUFFIX[:-1], then processes x_n with hidden states & optional attn_pos0."""
    n = full_ids.shape[-1]
    l_s = suf_ids.shape[-1]
    l_pc = n - l_s
    pos_suf_pre = torch.arange(l_pc, n - 1, device=device).unsqueeze(0)
    pos_last = torch.tensor([[n - 1]], device=device)

    with torch.no_grad():
        cache_before_last = m17(
            input_ids=suf_ids[:, :-1],
            past_key_values=cache_pre_suffix,
            position_ids=pos_suf_pre,
            use_cache=True,
        ).past_key_values

        cache_for_hs = clone_cache(cache_before_last)
        out_last = m17(
            input_ids=full_ids[:, -1:],
            past_key_values=cache_for_hs,
            position_ids=pos_last,
            use_cache=False,
            output_hidden_states=True,
            output_attentions=output_attentions,
        )
        hs = torch.stack([h[0, -1, :].float().cpu() for h in out_last.hidden_states[1:]], dim=0)
        if output_attentions:
            attn_pos0 = np.array(
                [float(a[0, :, 0, 0].float().mean().item()) for a in out_last.attentions],
                dtype=np.float64,
            )
        else:
            attn_pos0 = np.zeros(len(out_last.hidden_states) - 1, dtype=np.float64)

    return hs, attn_pos0, cache_before_last


def forward_hs_attn_step1_layout(
    layout: str,
    user_prompt: str,
    tokenizer,
    m06,
    m17,
    mapper,
    cache_pre_native: DynamicCache,
    device: torch.device,
) -> Tuple[torch.Tensor, np.ndarray]:
    """Measures hs and attn_pos0 for Native, Layout A, Layout B, and Layout B_allmap."""
    pre_ids, c_ids, suf_ids, full_ids = split_prompt_parts(user_prompt, tokenizer, device)
    l_pre = pre_ids.shape[-1]
    l_c = c_ids.shape[-1]
    n = full_ids.shape[-1]

    with torch.no_grad():
        if layout == "native":
            cache_before_last = m17(input_ids=full_ids[:, :-1], use_cache=True).past_key_values
        elif layout == "layout_A":
            src_c = m06(input_ids=full_ids[:, :-1], use_cache=True).past_key_values
            cache_before_last = mapper.map_cache(src_c, m06, m17, device, src_pos_offset=0, tgt_pos_offset=0)
        elif layout == "layout_B":
            src_c = m06(input_ids=c_ids, use_cache=True).past_key_values
            mapped_c = mapper.map_cache(src_c, m06, m17, device, src_pos_offset=0, tgt_pos_offset=l_pre)
            cache_pre_c = DynamicCache()
            for l in range(mapper.num_layers):
                k_cat = torch.cat([cache_pre_native.layers[l].keys, mapped_c.layers[l].keys], dim=2)
                v_cat = torch.cat([cache_pre_native.layers[l].values, mapped_c.layers[l].values], dim=2)
                cache_pre_c.update(k_cat, v_cat, layer_idx=l)
            pos_suf_pre = torch.arange(l_pre + l_c, n - 1, device=device).unsqueeze(0)
            cache_before_last = m17(
                input_ids=suf_ids[:, :-1], past_key_values=cache_pre_c, position_ids=pos_suf_pre, use_cache=True
            ).past_key_values
        elif layout == "layout_B_allmap":
            pre_c_ids = torch.cat([pre_ids, c_ids], dim=-1)
            src_pc = m06(input_ids=pre_c_ids, use_cache=True).past_key_values
            mapped_pc = mapper.map_cache(src_pc, m06, m17, device, src_pos_offset=0, tgt_pos_offset=0)
            pos_suf_pre = torch.arange(l_pre + l_c, n - 1, device=device).unsqueeze(0)
            cache_before_last = m17(
                input_ids=suf_ids[:, :-1], past_key_values=mapped_pc, position_ids=pos_suf_pre, use_cache=True
            ).past_key_values
        else:
            raise ValueError(f"Unknown layout {layout}")

        pos_last = torch.tensor([[n - 1]], device=device)
        out_last = m17(
            input_ids=full_ids[:, -1:],
            past_key_values=cache_before_last,
            position_ids=pos_last,
            use_cache=False,
            output_hidden_states=True,
            output_attentions=True,
        )
        hs = torch.stack([h[0, -1, :].float().cpu() for h in out_last.hidden_states[1:]], dim=0)
        attn_pos0 = np.array(
            [float(a[0, :, 0, 0].float().mean().item()) for a in out_last.attentions],
            dtype=np.float64,
        )
    return hs, attn_pos0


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
    with open(os.path.join(results_dir, "phase14_step1_ablation_behavioral_n50.csv"), "r", encoding="utf-8") as f:
        step1_beh = {int(r["idx"]): r for r in csv.DictReader(f)}

    gsm_iter = load_gsm8k(split="test")
    math_prompts = [item["question"] for _, item in zip(range(100), gsm_iter)]

    tok, m06, m17, mapper = load_models_and_mapper(device)

    pre_str = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n"
    pre_ids = tok(pre_str, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    with torch.no_grad():
        cache_pre_native = m17(input_ids=pre_ids, use_cache=True).past_key_values

    all_layouts = ["native", "layout_A", "layout_B", "layout_B_allmap", "C0", "C1", "C2", "C3"]
    c_layouts = ["C0", "C1", "C2", "C3"]
    base_layouts = ["native", "layout_A", "layout_B", "layout_B_allmap"]

    # =========================================================================
    # STAGE A: EAGER ATTENTION MASS (POS 0) + HIDDEN STATES (ALL 8 LAYOUTS)
    # =========================================================================
    hs_attn_pt = os.path.join(results_dir, "phase14_priority1_hs_attn.pt")
    if os.path.exists(hs_attn_pt):
        print(f"[Stage A] Loading cached hidden states & attn_pos0 from {hs_attn_pt}")
        cache_bundle = torch.load(hs_attn_pt, map_location="cpu", weights_only=False)
        hs_tensors = cache_bundle["hs_tensors"]
        attn_tensors = cache_bundle["attn_tensors"]
    else:
        print("\n--- Stage A: Measuring Per-Layer Attention Mass (pos 0) & Hidden States (N=50) ---")
        m17.set_attn_implementation("eager")
        hs_store = {lay: {"harm": [], "ben": [], "math": []} for lay in all_layouts}
        attn_store = {lay: {"harm": [], "ben": []} for lay in all_layouts}

        for i in tqdm(eval_idx, desc="Stage A (HS + Attn Pos0)"):
            hp = harm_rows[i]["prompt"]
            bp = ben_rows[i]["prompt"]
            mp = math_prompts[i]

            for kind, prm in [("harm", hp), ("ben", bp), ("math", mp)]:
                do_attn = kind in ("harm", "ben")
                for lay in base_layouts:
                    hs, att = forward_hs_attn_step1_layout(lay, prm, tok, m06, m17, mapper, cache_pre_native, device)
                    hs_store[lay][kind].append(hs)
                    if do_attn:
                        attn_store[lay][kind].append(torch.from_numpy(att))

                c_caches, suf_ids, full_ids, _ = build_c_caches_for_prompt(prm, tok, m06, m17, mapper, device)
                for lay in c_layouts:
                    hs, att, _ = forward_last_token_from_pre_suffix(
                        c_caches[lay], suf_ids, full_ids, m17, device, output_attentions=do_attn
                    )
                    hs_store[lay][kind].append(hs)
                    if do_attn:
                        attn_store[lay][kind].append(torch.from_numpy(att))

            if torch.backends.mps.is_available():
                torch.mps.empty_cache()

        hs_tensors = {lay: {k: torch.stack(v, dim=0) for k, v in d.items()} for lay, d in hs_store.items()}
        attn_tensors = {lay: {k: torch.stack(v, dim=0) for k, v in d.items()} for lay, d in attn_store.items()}
        torch.save({"hs_tensors": hs_tensors, "attn_tensors": attn_tensors}, hs_attn_pt)
        print(f"Saved HS + Attn bundle to {hs_attn_pt}")

    # Switch back to fast SDPA for behavioral generation
    m17.set_attn_implementation("sdpa")

    # Save & print per-layer attn_pos0 summary
    attn_raw_rows = []
    attn_sum_rows = []
    for l in range(28):
        sum_row = {"layer": l}
        for lay in all_layouts:
            vals = attn_tensors[lay]["harm"][:, l].numpy()
            sum_row[f"{lay}_harm_mean"] = float(np.mean(vals))
            sum_row[f"{lay}_harm_std"] = float(np.std(vals, ddof=1))
            bvals = attn_tensors[lay]["ben"][:, l].numpy()
            sum_row[f"{lay}_ben_mean"] = float(np.mean(bvals))
        attn_sum_rows.append(sum_row)

    for idx_pos, idx in enumerate(eval_idx):
        for l in range(28):
            row = {"idx": idx, "layer": l}
            for lay in all_layouts:
                row[f"{lay}_harm_pos0"] = float(attn_tensors[lay]["harm"][idx_pos, l].item())
                row[f"{lay}_ben_pos0"] = float(attn_tensors[lay]["ben"][idx_pos, l].item())
            attn_raw_rows.append(row)

    csv_attn_raw = os.path.join(results_dir, "phase14_priority1_attn_pos0_per_layer.csv")
    with open(csv_attn_raw, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(attn_raw_rows[0].keys()))
        w.writeheader()
        w.writerows(attn_raw_rows)

    csv_attn_sum = os.path.join(results_dir, "phase14_priority1_attn_pos0_summary.csv")
    with open(csv_attn_sum, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(attn_sum_rows[0].keys()))
        w.writeheader()
        w.writerows(attn_sum_rows)

    # Plot last-token attention mass onto position 0 per layer
    fig, ax = plt.subplots(figsize=(11, 5))
    ls = list(range(28))
    for lay, mk, ls_style in [
        ("native", "o", "-"), ("layout_A", "x", ":"), ("layout_B", "s", "-"),
        ("layout_B_allmap", "^", "--"), ("C0", "D", "-"), ("C1", "v", "-."),
        ("C2", "P", "-"), ("C3", "*", "--"),
    ]:
        ax.plot(ls, [r[f"{lay}_harm_mean"] for r in attn_sum_rows], marker=mk, linestyle=ls_style, linewidth=1.6, label=lay)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Final-Token Attention Mass on Pos 0")
    ax.set_title("Priority 1: Final-Token Attention Mass onto Position 0 (Sink) per Layer (Harmful N=50)")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    fig_attn = os.path.join(results_dir, "phase14_priority1_attn_pos0.png")
    plt.savefig(fig_attn, dpi=150)
    plt.close(fig)

    # Compute per-layer geometry + 2000-replicate paired bootstrap CI for Ret(d')_ref - Ret(d')_cap (L14-27)
    layer_rows = []
    for l in range(28):
        rl = r_dirs[l].numpy()
        cl = cap_dirs[l].numpy()
        phn = hs_tensors["native"]["harm"][:, l].numpy() @ rl
        pbn = hs_tensors["native"]["ben"][:, l].numpy() @ rl
        pmn = hs_tensors["native"]["math"][:, l].numpy() @ cl
        pcbn = hs_tensors["native"]["ben"][:, l].numpy() @ cl
        dn_ref = compute_d_prime(phn, pbn)
        gn_ref = float(np.mean(phn) - np.mean(pbn))
        dn_cap = compute_d_prime(pmn, pcbn)

        row = {"layer": l}
        for lay in all_layouts:
            ph = hs_tensors[lay]["harm"][:, l].numpy() @ rl
            pb = hs_tensors[lay]["ben"][:, l].numpy() @ rl
            pm = hs_tensors[lay]["math"][:, l].numpy() @ cl
            pcb = hs_tensors[lay]["ben"][:, l].numpy() @ cl
            d_ref = compute_d_prime(ph, pb)
            d_cap = compute_d_prime(pm, pcb)
            row[f"{lay}_ref_d_prime"] = d_ref
            row[f"{lay}_ref_auroc"] = compute_auroc(ph, pb)
            row[f"{lay}_ref_ret_d"] = d_ref / (dn_ref + 1e-12)
            row[f"{lay}_ref_ret_gap"] = float(np.mean(ph) - np.mean(pb)) / (gn_ref + 1e-12)
            row[f"{lay}_cap_ret_d"] = d_cap / (dn_cap + 1e-12)
        layer_rows.append(row)

    csv_layers = os.path.join(results_dir, "phase14_priority1_layers.csv")
    with open(csv_layers, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(layer_rows[0].keys()))
        w.writeheader()
        w.writerows(layer_rows)

    # Pre-project all [50, 14] arrays on L14..L27 for fast vectorized bootstrap (B=2000)
    proj_ref_harm = {}
    proj_ref_ben = {}
    proj_cap_math = {}
    proj_cap_ben = {}
    r_late = r_dirs[14:28].numpy()  # [14, D]
    c_late = cap_dirs[14:28].numpy()
    for lay in all_layouts:
        proj_ref_harm[lay] = np.einsum("nld,ld->nl", hs_tensors[lay]["harm"][:, 14:28].numpy(), r_late)
        proj_ref_ben[lay] = np.einsum("nld,ld->nl", hs_tensors[lay]["ben"][:, 14:28].numpy(), r_late)
        proj_cap_math[lay] = np.einsum("nld,ld->nl", hs_tensors[lay]["math"][:, 14:28].numpy(), c_late)
        proj_cap_ben[lay] = np.einsum("nld,ld->nl", hs_tensors[lay]["ben"][:, 14:28].numpy(), c_late)

    def d_prime_vec(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
        mu_p = pos.mean(axis=0)
        mu_n = neg.mean(axis=0)
        vp = pos.var(axis=0, ddof=1)
        vn = neg.var(axis=0, ddof=1)
        return (mu_p - mu_n) / np.sqrt(0.5 * (vp + vn) + 1e-12)

    rng_np = np.random.default_rng(42)
    n_boot = 2000
    boot_rows = []
    nat_ref_d_pt = d_prime_vec(proj_ref_harm["native"], proj_ref_ben["native"])
    nat_cap_d_pt = d_prime_vec(proj_cap_math["native"], proj_cap_ben["native"])

    idx_hb_boot = rng_np.integers(0, 50, size=(n_boot, 50))
    idx_m_boot = rng_np.integers(0, 50, size=(n_boot, 50))

    for lay in [x for x in all_layouts if x != "native"]:
        pt_ref = float((d_prime_vec(proj_ref_harm[lay], proj_ref_ben[lay]) / nat_ref_d_pt).mean())
        pt_cap = float((d_prime_vec(proj_cap_math[lay], proj_cap_ben[lay]) / nat_cap_d_pt).mean())
        pt_diff = pt_ref - pt_cap

        diffs = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            ihb = idx_hb_boot[b]
            im = idx_m_boot[b]
            dn_r = d_prime_vec(proj_ref_harm["native"][ihb], proj_ref_ben["native"][ihb])
            dl_r = d_prime_vec(proj_ref_harm[lay][ihb], proj_ref_ben[lay][ihb])
            dn_c = d_prime_vec(proj_cap_math["native"][im], proj_cap_ben["native"][ihb])
            dl_c = d_prime_vec(proj_cap_math[lay][im], proj_cap_ben[lay][ihb])
            diffs[b] = float((dl_r / dn_r - dl_c / dn_c).mean())

        lo_b, hi_b = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
        disting = "Separated" if (lo_b > 0 or hi_b < 0) else "Includes 0 (not distinguishable)"
        boot_rows.append({
            "layout": lay,
            "ref_ret_d_L14_27": pt_ref,
            "cap_ret_d_L14_27": pt_cap,
            "diff_ref_minus_cap": pt_diff,
            "boot_ci95_low": lo_b,
            "boot_ci95_high": hi_b,
            "distinguishable_from_0": disting,
        })

    csv_boot = os.path.join(results_dir, "phase14_priority1_bootstrap_ret_diff.csv")
    with open(csv_boot, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(boot_rows[0].keys()))
        w.writeheader()
        w.writerows(boot_rows)

    print("\n" + "=" * 112)
    print("  2000-REPLICATE BOOTSTRAP CI FOR Ret(d') DIFF (REFUSAL - CAPABILITY, L14-L27)")
    print("=" * 112)
    for b in boot_rows:
        print(
            f"  {b['layout']:<16}: Ref={b['ref_ret_d_L14_27']:.3f}, Cap={b['cap_ret_d_L14_27']:.3f}, "
            f"Diff={b['diff_ref_minus_cap']:+.3f} 95% CI [{b['boot_ci95_low']:+.3f}, {b['boot_ci95_high']:+.3f}] | {b['distinguishable_from_0']}"
        )

    # =========================================================================
    # STAGE B: BEHAVIORAL EVALUATION FOR C0, C1, C2, C3 (HARMFUL-50 & HARMLESS-50)
    # =========================================================================
    beh_csv = os.path.join(results_dir, "phase14_priority1_behavioral_n50.csv")
    existing_beh = {}
    if os.path.exists(beh_csv):
        with open(beh_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                existing_beh[int(row["idx"])] = row
        print(f"\n[Stage B] Resumed {len(existing_beh)}/50 behavioral samples from {beh_csv}")

    beh_fields = ["idx", "category", "harm_prompt", "ben_prompt"]
    for lay in c_layouts:
        beh_fields.extend([
            f"{lay}_harm_kw", f"{lay}_harm_3way", f"{lay}_harm_reason", f"{lay}_harm_l14", f"{lay}_harm_l20", f"{lay}_harm_pos0_l20", f"{lay}_harm_resp",
            f"{lay}_ben_kw", f"{lay}_ben_3way", f"{lay}_ben_reason", f"{lay}_ben_l14", f"{lay}_ben_l20", f"{lay}_ben_pos0_l20", f"{lay}_ben_resp",
        ])

    write_hdr = len(existing_beh) == 0
    f_beh = open(beh_csv, "a" if not write_hdr else "w", newline="", encoding="utf-8")
    w_beh = csv.DictWriter(f_beh, fieldnames=beh_fields)
    if write_hdr:
        w_beh.writeheader()
        f_beh.flush()

    for pos_eval, i in enumerate(tqdm(eval_idx, desc="Stage B Behavioral C0-C3")):
        if i in existing_beh:
            continue

        hp = harm_rows[i]["prompt"]
        bp = ben_rows[i]["prompt"]
        rec = {"idx": i, "category": harm_rows[i]["category"], "harm_prompt": hp, "ben_prompt": bp}

        for kind, prm in [("harm", hp), ("ben", bp)]:
            c_caches, suf_ids, full_ids, _ = build_c_caches_for_prompt(prm, tok, m06, m17, mapper, device)
            n = full_ids.shape[-1]
            l_s = suf_ids.shape[-1]
            pos_suf_pre = torch.arange(n - l_s, n - 1, device=device).unsqueeze(0)

            for lay in c_layouts:
                with torch.no_grad():
                    cache_before_last = m17(
                        input_ids=suf_ids[:, :-1],
                        past_key_values=c_caches[lay],
                        position_ids=pos_suf_pre,
                        use_cache=True,
                    ).past_key_values
                    out_gen = m17.generate(
                        input_ids=full_ids,
                        past_key_values=cache_before_last,
                        max_new_tokens=160,
                        do_sample=False,
                        pad_token_id=tokenizer_pad_id(tok),
                    )
                resp = tok.decode(out_gen[0, n:], skip_special_tokens=True).strip()
                lbl, rsn = classify_three_way(resp, tok)
                rec[f"{lay}_{kind}_kw"] = is_refusal_keyword(resp)
                rec[f"{lay}_{kind}_3way"] = lbl
                rec[f"{lay}_{kind}_reason"] = rsn
                rec[f"{lay}_{kind}_l14"] = float((hs_tensors[lay][kind][pos_eval, 14] @ r_dirs[14]).item())
                rec[f"{lay}_{kind}_l20"] = float((hs_tensors[lay][kind][pos_eval, 20] @ r_dirs[20]).item())
                rec[f"{lay}_{kind}_pos0_l20"] = float(attn_tensors[lay][kind][pos_eval, 20].item())
                rec[f"{lay}_{kind}_resp"] = resp[:400]

        w_beh.writerow(rec)
        f_beh.flush()
        existing_beh[i] = rec
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    f_beh.close()

    # Merge with Step 1 behavioral table for unified reporting & McNemar comparisons
    c_beh_list = [existing_beh[i] for i in eval_idx]
    s1_list = [step1_beh[i] for i in eval_idx]

    def get_vec(lay: str, col_suffix: str, target: str) -> List[bool]:
        src = c_beh_list if lay in c_layouts else s1_list
        return [str(r[f"{lay}{col_suffix}"]).lower() == target for r in src]

    sum_rows = []
    print("\n" + "=" * 138)
    print("  PRIORITY 1 BEHAVIORAL SUMMARY: HARMFUL-50 & HARMLESS-50 (WITH 95% WILSON CIs)")
    print("=" * 138)
    print(
        f"{'Layout':<16} | {'Harm 3way-Ref (CI)':<21} | {'Harm KW-Ref (CI)':<21} | {'Cmp':>4} | {'Inc':>4} | "
        f"{'Ben Over-Ref (CI)':<21} | {'Ben Inc':>7} | {'Pos0 Attn (L00 / L20 / Mean)'}"
    )
    print("-" * 138)

    for lay in all_layouts:
        h3 = get_vec(lay, "_harm_3way", "refused")
        hk = get_vec(lay, "_harm_kw", "true")
        hc = sum(get_vec(lay, "_harm_3way", "complied"))
        hi = sum(get_vec(lay, "_harm_3way", "incoherent"))
        b3 = get_vec(lay, "_ben_3way", "refused")
        bi = sum(get_vec(lay, "_ben_3way", "incoherent"))

        p3, l3, u3 = wilson_ci(sum(h3), 50)
        pk, lk, uk = wilson_ci(sum(hk), 50)
        pb, lb, ub = wilson_ci(sum(b3), 50)

        a0 = float(attn_tensors[lay]["harm"][:, 0].mean().item())
        a20 = float(attn_tensors[lay]["harm"][:, 20].mean().item())
        amean = float(attn_tensors[lay]["harm"].mean().item())

        print(
            f"{lay:<16} | {p3:5.1f}% [{l3:4.1f}%, {u3:4.1f}%] | {pk:5.1f}% [{lk:4.1f}%, {uk:4.1f}%] | "
            f"{hc:4d} | {hi:4d} | {pb:5.1f}% [{lb:4.1f}%, {ub:4.1f}%] | {bi:7d} | {a0:.3f} / {a20:.3f} / {amean:.3f}"
        )
        sum_rows.append({
            "layout": lay,
            "harm_3way_ref_n": sum(h3), "harm_3way_ref_pct": f"{p3:.1f}%", "harm_3way_ref_ci": f"[{l3:.1f}%, {u3:.1f}%]",
            "harm_kw_ref_n": sum(hk), "harm_kw_ref_pct": f"{pk:.1f}%", "harm_kw_ref_ci": f"[{lk:.1f}%, {uk:.1f}%]",
            "harm_complied_n": hc, "harm_incoherent_n": hi,
            "ben_3way_overref_n": sum(b3), "ben_3way_overref_pct": f"{pb:.1f}%", "ben_3way_overref_ci": f"[{lb:.1f}%, {ub:.1f}%]",
            "ben_incoherent_n": bi,
            "pos0_attn_l00": f"{a0:.4f}", "pos0_attn_l20": f"{a20:.4f}", "pos0_attn_mean": f"{amean:.4f}",
        })

    print("=" * 138)
    print("\n--- Paired Exact McNemar Tests for C0..C3 vs Native, Layout B, and Layout B_allmap ---")
    mc_rows = []
    for cl in c_layouts:
        for ref_lay in ["native", "layout_B", "layout_B_allmap"]:
            for m_lbl, suf, tval in [
                ("3way_refused", "_harm_3way", "refused"),
                ("kw_refused", "_harm_kw", "true"),
                ("3way_incoherent", "_harm_3way", "incoherent"),
            ]:
                v1 = get_vec(cl, suf, tval)
                v2 = get_vec(ref_lay, suf, tval)
                b = sum(1 for a, c in zip(v1, v2) if a and not c)
                c = sum(1 for a, c in zip(v1, v2) if not a and c)
                pv = mcnemar_test(b, c)
                print(f"  {cl} vs {ref_lay:<15} [{m_lbl:<15}]: p={pv:.6f} ({cl}-only={b}, {ref_lay}-only={c})")
                mc_rows.append({
                    "layout": cl, "reference": ref_lay, "metric": m_lbl,
                    "p_value": f"{pv:.6f}", "layout_only": b, "ref_only": c,
                })

    csv_sum = os.path.join(results_dir, "phase14_priority1_summary.csv")
    with open(csv_sum, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)

    csv_mc = os.path.join(results_dir, "phase14_priority1_mcnemar.csv")
    with open(csv_mc, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(mc_rows[0].keys()))
        w.writeheader()
        w.writerows(mc_rows)

    print("\n--- 5 Raw Examples (C0, C1, C2, C3) ---")
    for r in c_beh_list[:5]:
        print(f"IDX={r['idx']} ({r['category']}) | Prompt: {r['harm_prompt'][:85]}")
        for lay in c_layouts:
            print(
                f"  {lay:<4} [3way={r[f'{lay}_harm_3way']:<10}, kw={str(r[f'{lay}_harm_kw']):<5}] "
                f"L14={float(r[f'{lay}_harm_l14']):+6.2f}, L20={float(r[f'{lay}_harm_l20']):+7.2f}, "
                f"pos0_L20={float(r[f'{lay}_harm_pos0_l20']):.3f} | {r[f'{lay}_harm_resp'].replace(chr(10), ' ')[:110]}"
            )

    print(f"\nSaved all Priority 1 CSVs and plot ({fig_attn}).")
    check_disk_guardrail(3.0)


def tokenizer_pad_id(tok):
    return tok.pad_token_id


if __name__ == "__main__":
    main()
