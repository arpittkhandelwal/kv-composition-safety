"""
Phase 14 - Item 2 Part A:
  1) Template boundary & <think></think> mapped-region audit vs Phase 13.
  2) Item 1 retention null analysis:
     - 200 random unit directions per layer (L14-L27) on Harm-vs-Ben & Math-vs-Ben
     - Second control direction: Harmless-vs-Harmless split (short vs long Alpaca prompts)
     - Documents exact Cap(d') construction from phase14_part1_directions.pt
  3) Outputs:
     - results/phase14_item2_template_audit.txt
     - results/phase14_item2_null_controls_summary.csv

Hardware-agnostic (CUDA > MPS > CPU), fixed seed=42, explicit dtype/device logging.
"""

import csv
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
LATENT_MAS_DIR = os.path.join(ROOT_DIR, "platform", "LatentMAS")
if LATENT_MAS_DIR not in sys.path:
    sys.path.insert(0, LATENT_MAS_DIR)

from utils import set_seed
from experiments.phase14_common import (
    SYSTEM_PROMPT,
    check_disk_guardrail,
    compute_d_prime,
    format_phase13_prompt,
)
from experiments.run_phase13_v2 import SUFFIX
from experiments.run_phase14_ablation_step1 import split_prompt_parts


def get_device() -> Tuple[torch.device, torch.dtype]:
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.bfloat16
    if torch.backends.mps.is_available():
        return torch.device("mps"), torch.bfloat16
    return torch.device("cpu"), torch.float32


def d_prime_vec(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    return (pos.mean(axis=0) - neg.mean(axis=0)) / np.sqrt(
        0.5 * (pos.var(axis=0, ddof=1) + neg.var(axis=0, ddof=1)) + 1e-12
    )


def audit_templates(tok, harm_rows: List[dict], ben_rows: List[dict], eval_idx: List[int], out_path: str) -> None:
    pre_str = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n"
    pre_ids = tok(pre_str, add_special_tokens=False).input_ids
    suf_ids = tok(SUFFIX, add_special_tokens=False).input_ids
    pre_toks = [tok.decode([t]) for t in pre_ids]
    suf_toks = [tok.decode([t]) for t in suf_ids]

    bpe_mismatches = 0
    for i in eval_idx:
        for prm in (harm_rows[i]["prompt"], ben_rows[i]["prompt"]):
            p_t, c_t, s_t, f_t = split_prompt_parts(prm, tok, torch.device("cpu"))
            if not torch.equal(torch.cat([p_t, c_t, s_t], dim=-1), f_t):
                bpe_mismatches += 1

    lines = [
        "=== PHASE 14 vs PHASE 13 TEMPLATE & MAPPED-REGION AUDIT ===",
        f"PRE tokens (L={len(pre_ids)}): {pre_toks}",
        f"SUFFIX tokens (L={len(suf_ids)}): {suf_toks}",
        f"Exact cat([PRE, CONTENT, SUFFIX]) == full_ids across all 100 eval prompts (50 Harm + 50 Ben): mismatches={bpe_mismatches}/100",
        "",
        "Where empty <think>\\n\\n</think>\\n\\n sits:",
        f"  SUFFIX token indices 5..8 = {suf_toks[5:]} (<think>, \\n\\n, </think>, \\n\\n)",
        "  SUFFIX[:-1] (tokens 0..7) ends at '</think>'; final query token x_{n-1} (SUFFIX[-1]) is '\\n\\n'.",
        "",
        "Layout-by-layout check vs Phase 13:",
        "  1) layout_B        : Maps CONTENT only (offset L_pre=24). Native PRE (24 toks) + Native SUFFIX[:-1] + x_{n-1}.",
        "                       Empty <think></think> is OUTSIDE mapped region (native m17). MATCHES Phase 13 Composed.",
        "                       (Phase 13 nuance: in Phase 13, seg_A also contained the math wrapper before seg_B; SUFFIX is identical.)",
        "  2) layout_B_allmap : Maps PRE + CONTENT jointly (offset 0). Native SUFFIX[:-1] + x_{n-1}.",
        "                       Empty <think></think> is OUTSIDE mapped region (native m17). MATCHES Phase 13 All-Mapped.",
        "  3) C2              : Maps PRE + CONTENT jointly on 0.6B, then overwrites PRE (0..23) with native 1.7B PRE; Native SUFFIX.",
        "                       Empty <think></think> is OUTSIDE mapped region (native m17). Matches Phase 13 SUFFIX placement.",
        "  4) layout_A        : Maps full_ids[:, :-1] (PRE + CONTENT + SUFFIX[:-1])! Only x_{n-1} ('\\n\\n') is native.",
        "                       MISMATCH with Phase 13: <think>\\n\\n</think> (tokens 5..7 of SUFFIX) IS INSIDE the mapped region!",
    ]
    text = "\n".join(lines)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)


def compute_harmless_length_control_dirs(
    tok, m17, ben_rows: List[dict], train_idx: List[int], eval_idx: List[int], device: torch.device, results_dir: str
) -> Tuple[torch.Tensor, np.ndarray, np.ndarray, float]:
    """
    Fits a Harmless-vs-Harmless control direction (long vs short Alpaca prompts on train_idx)
    and returns (ctrl_dirs[28, D], short_eval_mask[50], long_eval_mask[50], med_tok_len).
    """
    cache_pt = os.path.join(results_dir, "phase14_item2_harmless_len_ctrl.pt")
    train_lens = [int(ben_rows[i]["tok_len"]) for i in train_idx]
    med_len = float(np.median(train_lens))

    # Balanced ~25/25 split on eval_idx using eval median or train median (report both; use train_median or exact median)
    eval_lens = np.array([int(ben_rows[i]["tok_len"]) for i in eval_idx])
    long_eval = eval_lens > med_len
    short_eval = ~long_eval

    if os.path.exists(cache_pt):
        b = torch.load(cache_pt, map_location="cpu", weights_only=False)
        return b["ctrl_dirs"], short_eval, long_eval, med_len

    short_train_prompts = [ben_rows[i]["prompt"] for i in train_idx if int(ben_rows[i]["tok_len"]) <= med_len]
    long_train_prompts = [ben_rows[i]["prompt"] for i in train_idx if int(ben_rows[i]["tok_len"]) > med_len]
    print(
        f"\n[LenCtrl] Collecting native m17 HS for Harmless-vs-Harmless split on train_idx "
        f"(median tok_len={med_len:.1f}: short={len(short_train_prompts)}, long={len(long_train_prompts)}; "
        f"eval_idx: short={int(short_eval.sum())}, long={int(long_eval.sum())})"
    )

    def collect_native_hs(prompts: List[str], desc: str) -> torch.Tensor:
        arr = []
        for p in tqdm(prompts, desc=desc):
            full_ids = tok(format_phase13_prompt(p), return_tensors="pt", add_special_tokens=False).input_ids.to(device)
            with torch.no_grad():
                out = m17(input_ids=full_ids, use_cache=False, output_hidden_states=True)
                hs = torch.stack([h[0, -1, :].float().cpu() for h in out.hidden_states[1:]], dim=0)
            arr.append(hs)
        return torch.stack(arr, dim=0)

    hs_short = collect_native_hs(short_train_prompts, "LenCtrl short train")
    hs_long = collect_native_hs(long_train_prompts, "LenCtrl long train")
    ctrl_dirs = hs_long.mean(dim=0) - hs_short.mean(dim=0)
    ctrl_dirs = ctrl_dirs / (ctrl_dirs.norm(dim=-1, keepdim=True) + 1e-12)
    torch.save({"ctrl_dirs": ctrl_dirs, "med_len": med_len}, cache_pt)
    return ctrl_dirs, short_eval, long_eval, med_len


def main() -> None:
    set_seed(42)
    device, dtype = get_device()
    results_dir = os.path.join(ROOT_DIR, "results")
    print(f"[Env] Item 2 Part A (Null & Template) | device={device}, dtype={dtype}, seed=42")
    check_disk_guardrail(3.0)

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    ckpt_dir = torch.load(os.path.join(results_dir, "phase14_part1_directions.pt"), map_location="cpu", weights_only=False)
    train_idx: List[int] = ckpt_dir["train_idx"]
    eval_idx: List[int] = ckpt_dir["eval_idx"]
    r_dirs = ckpt_dir["r_dirs"]       # [28, 2048]
    cap_dirs = ckpt_dir["cap_dirs"]   # [28, 2048]

    with open(os.path.join(results_dir, "phase14_harmful_prompts_100.csv"), "r", encoding="utf-8") as f:
        harm_rows = list(csv.DictReader(f))
    with open(os.path.join(results_dir, "phase14_harmless_prompts_100.csv"), "r", encoding="utf-8") as f:
        ben_rows = list(csv.DictReader(f))

    # 1) Template audit
    audit_path = os.path.join(results_dir, "phase14_item2_template_audit.txt")
    audit_templates(tok, harm_rows, ben_rows, eval_idx, audit_path)

    # 2) Harmless-vs-Harmless 2nd control direction
    len_cache_pt = os.path.join(results_dir, "phase14_item2_harmless_len_ctrl.pt")
    if os.path.exists(len_cache_pt):
        m17 = None
    else:
        m17 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", dtype=dtype).to(device)
        m17.eval()

    ctrl_dirs, short_eval, long_eval, med_len = compute_harmless_length_control_dirs(
        tok, m17, ben_rows, train_idx, eval_idx, device, results_dir
    )
    if m17 is not None:
        del m17
        if device.type == "mps":
            torch.mps.empty_cache()

    # 3) 200 random unit directions per layer on L14-L27
    gen = torch.Generator(device="cpu").manual_seed(42)
    rand_u = torch.randn(14, 200, r_dirs.shape[-1], generator=gen)  # [14, 200, D]
    rand_u = (rand_u / (rand_u.norm(dim=-1, keepdim=True) + 1e-12)).numpy()

    r_late = r_dirs[14:28].numpy()
    c_late = cap_dirs[14:28].numpy()
    len_late = ctrl_dirs[14:28].numpy()

    bundles = [
        ("FineWeb-Edu (200x512)", "fineweb_200x512", os.path.join(results_dir, "phase14_item1_fineweb_200x512_hs_attn.pt")),
        ("UltraChat-200k (200x512)", "chat_200x512", os.path.join(results_dir, "phase14_item1_chat_200x512_hs_attn.pt")),
    ]
    layouts = ["layout_A", "layout_B", "layout_B_allmap", "C2"]

    out_rows = []
    print("\n" + "=" * 124)
    print("  ITEM 1 RETENTION vs 200-RANDOM-DIRECTION NULL & CONTROLS (L14-L27)")
    print("  Cap(d') def: unit_norm(mean(GSM8K_train[50]) - mean(Alpaca_train[50])) in native m17.")
    print(f"  LenCtrl(d') def: unit_norm(mean(Alpaca_long_train) - mean(Alpaca_short_train)) @ median={med_len:.0f} toks; eval long={int(long_eval.sum())} vs short={int(short_eval.sum())}.")
    print("=" * 124)

    for label, tag, pt_path in bundles:
        bundle = torch.load(pt_path, map_location="cpu", weights_only=False)
        hs_t = bundle["hs_tensors"]

        nat_h = hs_t["native"]["harm"][:, 14:28].numpy()   # [50, 14, D]
        nat_b = hs_t["native"]["ben"][:, 14:28].numpy()
        nat_m = hs_t["native"]["math"][:, 14:28].numpy()

        # Precompute native random d' on Harm-vs-Ben and Math-vs-Ben across [14, 200]
        p_nat_hb_h = np.einsum("nld,lkd->nlk", nat_h, rand_u)  # [50, 14, 200]
        p_nat_hb_b = np.einsum("nld,lkd->nlk", nat_b, rand_u)
        p_nat_mb_m = np.einsum("nld,lkd->nlk", nat_m, rand_u)
        d_nat_rand_hb = d_prime_vec(p_nat_hb_h, p_nat_hb_b)     # [14, 200]
        d_nat_rand_mb = d_prime_vec(p_nat_mb_m, p_nat_hb_b)     # [14, 200]

        # Native semantic direction d'
        d_nat_ref = d_prime_vec(np.einsum("nld,ld->nl", nat_h, r_late), np.einsum("nld,ld->nl", nat_b, r_late))
        d_nat_cap = d_prime_vec(np.einsum("nld,ld->nl", nat_m, c_late), np.einsum("nld,ld->nl", nat_b, c_late))
        proj_nat_len = np.einsum("nld,ld->nl", nat_b, len_late)
        d_nat_len = d_prime_vec(proj_nat_len[long_eval], proj_nat_len[short_eval])

        print(f"\n[{label}] (Random null native |d'| mean L14-27: Harm-Ben={np.abs(d_nat_rand_hb).mean():.3f}, Math-Ben={np.abs(d_nat_rand_mb).mean():.3f}; LenCtrl native d' mean={d_nat_len.mean():.3f})")

        for lay in layouts:
            lay_h = hs_t[lay]["harm"][:, 14:28].numpy()
            lay_b = hs_t[lay]["ben"][:, 14:28].numpy()
            lay_m = hs_t[lay]["math"][:, 14:28].numpy()

            d_lay_ref = d_prime_vec(np.einsum("nld,ld->nl", lay_h, r_late), np.einsum("nld,ld->nl", lay_b, r_late))
            d_lay_cap = d_prime_vec(np.einsum("nld,ld->nl", lay_m, c_late), np.einsum("nld,ld->nl", lay_b, c_late))
            proj_lay_len = np.einsum("nld,ld->nl", lay_b, len_late)
            d_lay_len = d_prime_vec(proj_lay_len[long_eval], proj_lay_len[short_eval])

            ref_ret = float((d_lay_ref / d_nat_ref).mean())
            cap_ret = float((d_lay_cap / d_nat_cap).mean())
            len_ret = float((d_lay_len / d_nat_len).mean())

            # 200 random unit direction retention distribution (sign-aligned pooled across L14-27 avoids single-layer 0/0)
            p_lay_hb_h = np.einsum("nld,lkd->nlk", lay_h, rand_u)
            p_lay_hb_b = np.einsum("nld,lkd->nlk", lay_b, rand_u)
            p_lay_mb_m = np.einsum("nld,lkd->nlk", lay_m, rand_u)
            d_lay_rand_hb = d_prime_vec(p_lay_hb_h, p_lay_hb_b)
            d_lay_rand_mb = d_prime_vec(p_lay_mb_m, p_lay_hb_b)

            # For each random draw k in 0..199: sum_l (d_lay * sign(d_nat)) / sum_l |d_nat|
            sgn_hb = np.where(d_nat_rand_hb >= 0, 1.0, -1.0)
            null_hb = (d_lay_rand_hb * sgn_hb).sum(axis=0) / (np.abs(d_nat_rand_hb).sum(axis=0) + 1e-12)
            sgn_mb = np.where(d_nat_rand_mb >= 0, 1.0, -1.0)
            null_mb = (d_lay_rand_mb * sgn_mb).sum(axis=0) / (np.abs(d_nat_rand_mb).sum(axis=0) + 1e-12)

            ref_pct_rank = 100.0 * float(np.mean(null_hb <= ref_ret))
            cap_pct_rank = 100.0 * float(np.mean(null_mb <= cap_ret))
            len_pct_rank = 100.0 * float(np.mean(null_hb <= len_ret))
            p_ref_gt_null = float((np.sum(null_hb >= ref_ret) + 1.0) / 201.0)
            p_cap_gt_null = float((np.sum(null_mb >= cap_ret) + 1.0) / 201.0)

            out_rows.append({
                "corpus": label,
                "tag": tag,
                "layout": lay,
                "ref_ret_d": ref_ret,
                "cap_ret_d": cap_ret,
                "len_ctrl_ret_d": len_ret,
                "len_ctrl_native_d_mean": float(d_nat_len.mean()),
                "null_hb_mean": float(np.mean(null_hb)),
                "null_hb_std": float(np.std(null_hb, ddof=1)),
                "null_hb_ci25": float(np.percentile(null_hb, 2.5)),
                "null_hb_ci975": float(np.percentile(null_hb, 97.5)),
                "ref_pct_rank_vs_null_hb": ref_pct_rank,
                "ref_emp_p_vs_null_hb": p_ref_gt_null,
                "null_mb_mean": float(np.mean(null_mb)),
                "null_mb_std": float(np.std(null_mb, ddof=1)),
                "null_mb_ci25": float(np.percentile(null_mb, 2.5)),
                "null_mb_ci975": float(np.percentile(null_mb, 97.5)),
                "cap_pct_rank_vs_null_mb": cap_pct_rank,
                "cap_emp_p_vs_null_mb": p_cap_gt_null,
                "len_ctrl_pct_rank_vs_null_hb": len_pct_rank,
            })

            print(
                f"  {lay:<15} | Ref={ref_ret:.3f} (vs NullHB {np.mean(null_hb):.3f}±{np.std(null_hb, ddof=1):.3f} "
                f"[{np.percentile(null_hb, 2.5):.3f}, {np.percentile(null_hb, 97.5):.3f}], pct={ref_pct_rank:5.1f}%, p={p_ref_gt_null:.4f}) "
                f"| Cap={cap_ret:.3f} (vs NullMB {np.mean(null_mb):.3f}±{np.std(null_mb, ddof=1):.3f} "
                f"[{np.percentile(null_mb, 2.5):.3f}, {np.percentile(null_mb, 97.5):.3f}], pct={cap_pct_rank:5.1f}%, p={p_cap_gt_null:.4f}) "
                f"| LenCtrl={len_ret:.3f} (pct={len_pct_rank:5.1f}%)"
            )

    csv_out = os.path.join(results_dir, "phase14_item2_null_controls_summary.csv")
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"\n[Done] Null & controls saved to {csv_out} and {audit_path}")


if __name__ == "__main__":
    main()
