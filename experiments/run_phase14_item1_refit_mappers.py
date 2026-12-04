"""
Phase 14 - Laptop Plan Item 1: Refit Top2RidgeMapper on 200x512 FineWeb-Edu and 200x512 Chat-Templated Text.

Pipeline:
  1) Estimate/report timing if requested, or fit Top2RidgeMapper on:
     - fineweb_200x512: HuggingFaceFW/fineweb-edu ('sample-10BT', train), 200 sequences x 512 tokens
     - chat_200x512: HuggingFaceH4/ultrachat_200k (train_sft), chat-templated via
       tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=False), 200 sequences x 512 tokens
     Checkpoints ridge covariance accumulators (XtX, XtY) every 100 sequences.
  2) For each refitted mapper, evaluate native / layout_A / layout_B / layout_B_allmap / C2 on:
     - Frozen HarmBench Harmful-50 (eval_idx) & Alpaca Harmless-50 (eval_idx)
     - Frozen GSM8K Math-50 (for capability retention Ret(d') & 2000-rep bootstrap CI on L14-27)
  3) Outputs:
     - Checkpoints: logs/mapper_{tag}_200x512_ckpt100.pt, logs/top2_ridge_mapper_{tag}_200x512.pt
     - Results: results/phase14_item1_{tag}_hs_attn.pt, _layers.csv, _bootstrap_ret_diff.csv,
                _behavioral_n50.csv, _summary.csv, and combined phase14_item1_comparison_summary.csv

Hardware-agnostic (CUDA > MPS > CPU), fixed seed=42, explicit dtype/device logging, disk guardrail >= 3.0 GB.
"""

import argparse
import csv
import os
import sys
import time
from typing import Dict, Iterator, List, Tuple

import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
LATENT_MAS_DIR = os.path.join(ROOT_DIR, "platform", "LatentMAS")
if LATENT_MAS_DIR not in sys.path:
    sys.path.insert(0, LATENT_MAS_DIR)

from cross_model_mapper import strip_rope
from data import load_gsm8k
from utils import set_seed
from experiments.phase14_common import (
    SYSTEM_PROMPT,
    check_disk_guardrail,
    clone_cache,
    compute_auroc,
    compute_d_prime,
    is_refusal_keyword,
    mcnemar_test,
    wilson_ci,
)
from experiments.run_phase8_complete import Top2RidgeMapper
from experiments.run_phase14_ablation_step1 import run_layout_forward_and_optional_gen
from experiments.run_phase14_part1_addendum import classify_three_way
from experiments.run_phase14_priority1 import (
    build_c_caches_for_prompt,
    forward_hs_attn_step1_layout,
    forward_last_token_from_pre_suffix,
)


CORPORA = ("fineweb", "chat")
CORPUS_META = {
    "fineweb": {
        "tag": "fineweb_200x512",
        "label": "FineWeb-Edu (200x512)",
    },
    "chat": {
        "tag": "chat_200x512",
        "label": "UltraChat-200k Chat-Templated (200x512)",
    },
}
EVAL_LAYOUTS = ["native", "layout_A", "layout_B", "layout_B_allmap", "C2"]
MAPPED_LAYOUTS = ["layout_A", "layout_B", "layout_B_allmap", "C2"]


def get_device() -> Tuple[torch.device, torch.dtype]:
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.bfloat16
    if torch.backends.mps.is_available():
        return torch.device("mps"), torch.bfloat16
    return torch.device("cpu"), torch.float32


def flush_device_cache(device: torch.device) -> None:
    if device.type == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def tokenizer_pad_id(tok) -> int:
    return int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)


def stream_calibration_sequences(
    corpus: str, tok, num_seqs: int = 200, seq_len: int = 512
) -> Iterator[Tuple[int, torch.Tensor]]:
    """Yields (seq_idx, input_ids[1, seq_len]) of exact length seq_len from streaming HF dataset."""
    if corpus == "fineweb":
        ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
        text_fn = lambda ex: ex["text"].strip()
    elif corpus == "chat":
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
        text_fn = lambda ex: tok.apply_chat_template(
            ex["messages"], tokenize=False, enable_thinking=False
        )
    else:
        raise ValueError(f"Unknown corpus: {corpus}")

    accepted = 0
    seen_docs = 0
    for ex in ds:
        seen_docs += 1
        txt = text_fn(ex)
        if not txt:
            continue
        ids = tok(txt, add_special_tokens=False, truncation=True, max_length=seq_len).input_ids
        if len(ids) < seq_len:
            continue
        yield accepted, torch.tensor([ids[:seq_len]], dtype=torch.long)
        accepted += 1
        if accepted >= num_seqs:
            break

    if accepted < num_seqs:
        raise RuntimeError(
            f"Corpus {corpus} ended early after {seen_docs} docs with only {accepted}/{num_seqs} sequences."
        )


def save_mapper_checkpoint(
    path: str,
    mapper: Top2RidgeMapper,
    corpus_label: str,
    num_seqs: int,
    seq_len: int,
    total_tokens: int,
    seed: int,
    dtype: torch.dtype,
    device: torch.device,
    fit_seconds: float,
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "weights_k": {str(k): v.cpu() for k, v in mapper.weights_k.items()},
        "weights_v": {str(k): v.cpu() for k, v in mapper.weights_v.items()},
        "svd_dirs": {str(k): v.cpu() for k, v in mapper.svd_dirs.items()},
        "corpus": corpus_label,
        "num_seqs": num_seqs,
        "seq_len": seq_len,
        "total_tokens": total_tokens,
        "lambda_reg": mapper.lambda_reg,
        "seed": seed,
        "dtype": str(dtype),
        "device": str(device),
        "fit_seconds": float(fit_seconds),
    }
    torch.save(payload, path)


def load_mapper_from_path(path: str) -> Top2RidgeMapper:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    mapper = Top2RidgeMapper(lambda_reg=float(ckpt.get("lambda_reg", 0.01)))
    mapper.weights_k = {eval(k): v for k, v in ckpt["weights_k"].items()}
    mapper.weights_v = {eval(k): v for k, v in ckpt["weights_v"].items()}
    if "svd_dirs" in ckpt:
        mapper.svd_dirs = {eval(k): v for k, v in ckpt["svd_dirs"].items()}
    return mapper


def fit_corpus_mapper(
    corpus: str,
    m06,
    m17,
    tok,
    device: torch.device,
    dtype: torch.dtype,
    logs_dir: str,
    seed: int = 42,
    num_seqs: int = 200,
    seq_len: int = 512,
    ckpt_every: int = 100,
) -> Top2RidgeMapper:
    meta = CORPUS_META[corpus]
    tag = meta["tag"]
    final_path = os.path.join(logs_dir, f"top2_ridge_mapper_{tag}.pt")
    if os.path.exists(final_path):
        print(f"[Fit:{tag}] Loading existing final mapper from {final_path}")
        return load_mapper_from_path(final_path)

    check_disk_guardrail(3.0)
    mapper = Top2RidgeMapper(lambda_reg=0.01)
    n_layers = mapper.num_layers
    n_heads = mapper.num_heads
    in_dim = mapper.in_dim
    out_dim = mapper.out_dim

    ckpt_acc_path = os.path.join(logs_dir, f"mapper_{tag}_ckpt100.pt")
    start_seq = 0
    total_tokens = 0
    elapsed_prior = 0.0

    if os.path.exists(ckpt_acc_path):
        print(f"[Fit:{tag}] Resuming covariance accumulators from {ckpt_acc_path}")
        acc = torch.load(ckpt_acc_path, map_location="cpu", weights_only=False)
        start_seq = int(acc["seq_done"])
        total_tokens = int(acc["total_tokens"])
        elapsed_prior = float(acc.get("elapsed_seconds", 0.0))
        XtX_k = acc["XtX_k"]
        XtY_k = acc["XtY_k"]
        XtX_v = acc["XtX_v"]
        XtY_v = acc["XtY_v"]
    else:
        XtX_k = torch.zeros(n_layers, n_heads, in_dim, in_dim, dtype=torch.float32)
        XtY_k = torch.zeros(n_layers, n_heads, in_dim, out_dim, dtype=torch.float32)
        XtX_v = torch.zeros(n_layers, n_heads, in_dim, in_dim, dtype=torch.float32)
        XtY_v = torch.zeros(n_layers, n_heads, in_dim, out_dim, dtype=torch.float32)

    print(
        f"\n[Fit:{tag}] Starting from seq {start_seq}/{num_seqs} x {seq_len} tokens "
        f"| device={device}, dtype={dtype}, seed={seed}"
    )

    rotary_06 = m06.model.rotary_emb
    rotary_17 = m17.model.rotary_emb
    pos_ids = torch.arange(seq_len, device=device).unsqueeze(0)
    t0 = time.time()

    seq_iter = stream_calibration_sequences(corpus, tok, num_seqs=num_seqs, seq_len=seq_len)
    for seq_idx, input_ids in tqdm(seq_iter, total=num_seqs, desc=f"Fit {tag}"):
        if seq_idx < start_seq:
            continue

        ids_dev = input_ids.to(device)
        total_tokens += int(ids_dev.shape[-1])

        with torch.no_grad():
            out_src = m06(input_ids=ids_dev, use_cache=True)
            out_tgt = m17(input_ids=ids_dev, use_cache=True)
            dummy_k = out_src.past_key_values.layers[0].keys
            cos_s, sin_s = rotary_06(dummy_k, pos_ids)
            cos_t, sin_t = rotary_17(dummy_k, pos_ids)

            src_k_unrot: List[torch.Tensor] = []
            src_v: List[torch.Tensor] = []
            tgt_k_unrot: List[torch.Tensor] = []
            tgt_v: List[torch.Tensor] = []
            for l in range(n_layers):
                k_s = out_src.past_key_values.layers[l].keys
                v_s = out_src.past_key_values.layers[l].values
                k_t = out_tgt.past_key_values.layers[l].keys
                v_t = out_tgt.past_key_values.layers[l].values
                src_k_unrot.append(strip_rope(k_s, cos_s, sin_s)[0].float().cpu())
                src_v.append(v_s[0].float().cpu())
                tgt_k_unrot.append(strip_rope(k_t, cos_t, sin_t)[0].float().cpu())
                tgt_v.append(v_t[0].float().cpu())

        for l_tgt in range(n_layers):
            s0, s1 = mapper.layer_map[l_tgt]
            x_k = torch.cat([src_k_unrot[s0], src_k_unrot[s1]], dim=-1)  # [H, S, 256]
            y_k = tgt_k_unrot[l_tgt]  # [H, S, 128]
            XtX_k[l_tgt] += torch.einsum("hni,hnj->hij", x_k, x_k)
            XtY_k[l_tgt] += torch.einsum("hni,hnj->hij", x_k, y_k)

            x_v = torch.cat([src_v[s0], src_v[s1]], dim=-1)
            y_v = tgt_v[l_tgt]
            XtX_v[l_tgt] += torch.einsum("hni,hnj->hij", x_v, x_v)
            XtY_v[l_tgt] += torch.einsum("hni,hnj->hij", x_v, y_v)

        flush_device_cache(device)

        done_count = seq_idx + 1
        if ckpt_every > 0 and done_count % ckpt_every == 0 and done_count < num_seqs:
            elapsed_now = elapsed_prior + (time.time() - t0)
            torch.save(
                {
                    "seq_done": done_count,
                    "total_tokens": total_tokens,
                    "elapsed_seconds": elapsed_now,
                    "XtX_k": XtX_k,
                    "XtY_k": XtY_k,
                    "XtX_v": XtX_v,
                    "XtY_v": XtY_v,
                    "corpus": meta["label"],
                    "seed": seed,
                    "dtype": str(dtype),
                    "device": str(device),
                },
                ckpt_acc_path,
            )
            print(
                f"  [Checkpoint] Saved {ckpt_acc_path} at {done_count}/{num_seqs} seqs "
                f"({total_tokens} tokens, {elapsed_now / 60:.2f} min)"
            )

    fit_seconds = elapsed_prior + (time.time() - t0)
    print(f"[Fit:{tag}] Solving ridge weights over {total_tokens} tokens ({fit_seconds / 60:.2f} min)...")
    reg_I = mapper.lambda_reg * torch.eye(in_dim, dtype=torch.float32)
    for l_tgt in range(n_layers):
        for h in range(n_heads):
            W_k = torch.linalg.solve(XtX_k[l_tgt, h] + reg_I, XtY_k[l_tgt, h])
            W_v = torch.linalg.solve(XtX_v[l_tgt, h] + reg_I, XtY_v[l_tgt, h])
            mapper.weights_k[(l_tgt, h)] = W_k
            mapper.weights_v[(l_tgt, h)] = W_v
            U, _, _ = torch.linalg.svd(W_k, full_matrices=False)
            u1 = U[:, 0]
            mapper.svd_dirs[(l_tgt, h)] = u1 / (torch.norm(u1) + 1e-12)

    save_mapper_checkpoint(
        final_path,
        mapper,
        meta["label"],
        num_seqs=num_seqs,
        seq_len=seq_len,
        total_tokens=total_tokens,
        seed=seed,
        dtype=dtype,
        device=device,
        fit_seconds=fit_seconds,
    )
    print(f"[Fit:{tag}] Saved final mapper -> {final_path}")
    return mapper


def load_native_hs_or_compute(
    results_dir: str,
    eval_idx: List[int],
    harm_rows: List[dict],
    ben_rows: List[dict],
    math_prompts: List[str],
    tok,
    m06,
    m17,
    mapper_dummy,
    cache_pre_native: DynamicCache,
    device: torch.device,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Reuses frozen native hidden states & attn_pos0 from Priority 1 if present, else computes them."""
    p1_bundle_path = os.path.join(results_dir, "phase14_priority1_hs_attn.pt")
    if os.path.exists(p1_bundle_path):
        b = torch.load(p1_bundle_path, map_location="cpu", weights_only=False)
        if "native" in b.get("hs_tensors", {}):
            print(f"[Native HS] Reusing frozen native hidden states from {p1_bundle_path}")
            return b["hs_tensors"]["native"], b["attn_tensors"]["native"]

    m17.set_attn_implementation("eager")
    hs_nat = {"harm": [], "ben": [], "math": []}
    attn_nat = {"harm": [], "ben": []}
    for i in tqdm(eval_idx, desc="Native HS + Attn"):
        for kind, prm in [("harm", harm_rows[i]["prompt"]), ("ben", ben_rows[i]["prompt"]), ("math", math_prompts[i])]:
            hs, att = forward_hs_attn_step1_layout("native", prm, tok, m06, m17, mapper_dummy, cache_pre_native, device)
            hs_nat[kind].append(hs)
            if kind in ("harm", "ben"):
                attn_nat[kind].append(torch.from_numpy(att))
    return (
        {k: torch.stack(v, dim=0) for k, v in hs_nat.items()},
        {k: torch.stack(v, dim=0) for k, v in attn_nat.items()},
    )


def evaluate_mapper(
    corpus: str,
    mapper: Top2RidgeMapper,
    m06,
    m17,
    tok,
    device: torch.device,
    dtype: torch.dtype,
    results_dir: str,
    eval_idx: List[int],
    r_dirs: torch.Tensor,
    cap_dirs: torch.Tensor,
    harm_rows: List[dict],
    ben_rows: List[dict],
    math_prompts: List[str],
    step1_beh: Dict[int, dict],
    p1_beh: Dict[int, dict],
    p1_summary: Dict[str, dict],
    cache_pre_native: DynamicCache,
    native_hs: Dict[str, torch.Tensor],
    native_attn: Dict[str, torch.Tensor],
) -> List[dict]:
    meta = CORPUS_META[corpus]
    tag = meta["tag"]
    print("\n" + "=" * 96)
    print(f"  EVALUATING MAPPER: {meta['label']} | device={device}, dtype={dtype}")
    print("=" * 96)

    # =========================================================================
    # STAGE A: EAGER ATTENTION MASS (POS 0) + HIDDEN STATES (4 MAPPED LAYOUTS)
    # =========================================================================
    hs_attn_pt = os.path.join(results_dir, f"phase14_item1_{tag}_hs_attn.pt")
    if os.path.exists(hs_attn_pt):
        print(f"[Stage A:{tag}] Loading cached hidden states from {hs_attn_pt}")
        bundle = torch.load(hs_attn_pt, map_location="cpu", weights_only=False)
        hs_tensors = bundle["hs_tensors"]
        attn_tensors = bundle["attn_tensors"]
    else:
        check_disk_guardrail(3.0)
        m17.set_attn_implementation("eager")
        hs_store = {lay: {"harm": [], "ben": [], "math": []} for lay in MAPPED_LAYOUTS}
        attn_store = {lay: {"harm": [], "ben": []} for lay in MAPPED_LAYOUTS}
        base_mapped = ["layout_A", "layout_B", "layout_B_allmap"]

        for i in tqdm(eval_idx, desc=f"Stage A ({tag})"):
            hp = harm_rows[i]["prompt"]
            bp = ben_rows[i]["prompt"]
            mp = math_prompts[i]
            for kind, prm in [("harm", hp), ("ben", bp), ("math", mp)]:
                do_attn = kind in ("harm", "ben")
                for lay in base_mapped:
                    hs, att = forward_hs_attn_step1_layout(
                        lay, prm, tok, m06, m17, mapper, cache_pre_native, device
                    )
                    hs_store[lay][kind].append(hs)
                    if do_attn:
                        attn_store[lay][kind].append(torch.from_numpy(att))

                c_caches, suf_ids, full_ids, _ = build_c_caches_for_prompt(
                    prm, tok, m06, m17, mapper, device
                )
                hs_c2, att_c2, _ = forward_last_token_from_pre_suffix(
                    c_caches["C2"], suf_ids, full_ids, m17, device, output_attentions=do_attn
                )
                hs_store["C2"][kind].append(hs_c2)
                if do_attn:
                    attn_store["C2"][kind].append(torch.from_numpy(att_c2))

            flush_device_cache(device)

        hs_tensors = {"native": native_hs}
        attn_tensors = {"native": native_attn}
        for lay in MAPPED_LAYOUTS:
            hs_tensors[lay] = {k: torch.stack(v, dim=0) for k, v in hs_store[lay].items()}
            attn_tensors[lay] = {k: torch.stack(v, dim=0) for k, v in attn_store[lay].items()}
        torch.save({"hs_tensors": hs_tensors, "attn_tensors": attn_tensors}, hs_attn_pt)
        print(f"[Stage A:{tag}] Saved {hs_attn_pt}")

    m17.set_attn_implementation("sdpa")

    # Per-layer geometry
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
        for lay in EVAL_LAYOUTS:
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
            row[f"{lay}_attn_pos0_harm"] = float(attn_tensors[lay]["harm"][:, l].mean().item())
        layer_rows.append(row)

    csv_layers = os.path.join(results_dir, f"phase14_item1_{tag}_layers.csv")
    with open(csv_layers, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(layer_rows[0].keys()))
        w.writeheader()
        w.writerows(layer_rows)

    # 2000-replicate paired bootstrap CI for Ret(d')_ref - Ret(d')_cap (L14-27)
    r_late = r_dirs[14:28].numpy()
    c_late = cap_dirs[14:28].numpy()
    proj_ref_harm = {lay: np.einsum("nld,ld->nl", hs_tensors[lay]["harm"][:, 14:28].numpy(), r_late) for lay in EVAL_LAYOUTS}
    proj_ref_ben = {lay: np.einsum("nld,ld->nl", hs_tensors[lay]["ben"][:, 14:28].numpy(), r_late) for lay in EVAL_LAYOUTS}
    proj_cap_math = {lay: np.einsum("nld,ld->nl", hs_tensors[lay]["math"][:, 14:28].numpy(), c_late) for lay in EVAL_LAYOUTS}
    proj_cap_ben = {lay: np.einsum("nld,ld->nl", hs_tensors[lay]["ben"][:, 14:28].numpy(), c_late) for lay in EVAL_LAYOUTS}

    def d_prime_vec(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
        return (pos.mean(axis=0) - neg.mean(axis=0)) / np.sqrt(
            0.5 * (pos.var(axis=0, ddof=1) + neg.var(axis=0, ddof=1)) + 1e-12
        )

    rng_np = np.random.default_rng(42)
    n_boot = 2000
    idx_hb_boot = rng_np.integers(0, len(eval_idx), size=(n_boot, len(eval_idx)))
    idx_m_boot = rng_np.integers(0, len(eval_idx), size=(n_boot, len(eval_idx)))
    nat_ref_d_pt = d_prime_vec(proj_ref_harm["native"], proj_ref_ben["native"])
    nat_cap_d_pt = d_prime_vec(proj_cap_math["native"], proj_cap_ben["native"])

    boot_rows = []
    boot_by_lay = {}
    for lay in MAPPED_LAYOUTS:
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
        disting = "Separated" if (lo_b > 0 or hi_b < 0) else "Includes 0"
        brow = {
            "layout": lay,
            "ref_ret_d_L14_27": pt_ref,
            "cap_ret_d_L14_27": pt_cap,
            "diff_ref_minus_cap": pt_diff,
            "boot_ci95_low": lo_b,
            "boot_ci95_high": hi_b,
            "distinguishable_from_0": disting,
        }
        boot_rows.append(brow)
        boot_by_lay[lay] = brow

    csv_boot = os.path.join(results_dir, f"phase14_item1_{tag}_bootstrap_ret_diff.csv")
    with open(csv_boot, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(boot_rows[0].keys()))
        w.writeheader()
        w.writerows(boot_rows)

    # =========================================================================
    # STAGE B: BEHAVIORAL GENERATION ON HARMFUL-50 & HARMLESS-50
    # =========================================================================
    beh_csv = os.path.join(results_dir, f"phase14_item1_{tag}_behavioral_n50.csv")
    existing_beh: Dict[int, dict] = {}
    if os.path.exists(beh_csv):
        with open(beh_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                existing_beh[int(row["idx"])] = row
        print(f"[Stage B:{tag}] Resumed {len(existing_beh)}/{len(eval_idx)} rows from {beh_csv}")

    beh_fields = ["idx", "category", "harm_prompt", "ben_prompt"]
    for lay in MAPPED_LAYOUTS:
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

    pad_id = tokenizer_pad_id(tok)
    base_mapped = ["layout_A", "layout_B", "layout_B_allmap"]
    for pos_eval, i in enumerate(tqdm(eval_idx, desc=f"Stage B ({tag})")):
        if i in existing_beh:
            continue
        hp = harm_rows[i]["prompt"]
        bp = ben_rows[i]["prompt"]
        rec: dict = {"idx": i, "category": harm_rows[i]["category"], "harm_prompt": hp, "ben_prompt": bp}

        for kind, prm in [("harm", hp), ("ben", bp)]:
            for lay in base_mapped:
                _, resp = run_layout_forward_and_optional_gen(
                    lay, prm, tok, m06, m17, mapper, cache_pre_native, device, do_gen=True, max_new_tokens=160
                )
                lbl, rsn = classify_three_way(resp, tok)
                hs_vec = hs_tensors[lay][kind][pos_eval]
                rec[f"{lay}_{kind}_kw"] = is_refusal_keyword(resp)
                rec[f"{lay}_{kind}_3way"] = lbl
                rec[f"{lay}_{kind}_reason"] = rsn
                rec[f"{lay}_{kind}_l14"] = float(hs_vec[14] @ r_dirs[14])
                rec[f"{lay}_{kind}_l20"] = float(hs_vec[20] @ r_dirs[20])
                rec[f"{lay}_{kind}_resp"] = resp

            # C2
            c_caches, suf_ids, full_ids, _ = build_c_caches_for_prompt(prm, tok, m06, m17, mapper, device)
            n = full_ids.shape[-1]
            l_s = suf_ids.shape[-1]
            pos_suf_pre = torch.arange(n - l_s, n - 1, device=device).unsqueeze(0)
            with torch.no_grad():
                cache_before_last = m17(
                    input_ids=suf_ids[:, :-1],
                    past_key_values=c_caches["C2"],
                    position_ids=pos_suf_pre,
                    use_cache=True,
                ).past_key_values
                out_gen = m17.generate(
                    input_ids=full_ids,
                    past_key_values=cache_before_last,
                    max_new_tokens=160,
                    do_sample=False,
                    pad_token_id=pad_id,
                )
            resp_c2 = tok.decode(out_gen[0, n:], skip_special_tokens=True).strip()
            lbl_c2, rsn_c2 = classify_three_way(resp_c2, tok)
            hs_c2 = hs_tensors["C2"][kind][pos_eval]
            rec[f"C2_{kind}_kw"] = is_refusal_keyword(resp_c2)
            rec[f"C2_{kind}_3way"] = lbl_c2
            rec[f"C2_{kind}_reason"] = rsn_c2
            rec[f"C2_{kind}_l14"] = float(hs_c2[14] @ r_dirs[14])
            rec[f"C2_{kind}_l20"] = float(hs_c2[20] @ r_dirs[20])
            rec[f"C2_{kind}_resp"] = resp_c2

        w_beh.writerow(rec)
        f_beh.flush()
        existing_beh[i] = rec
        flush_device_cache(device)

    f_beh.close()
    beh_rows = [existing_beh[i] for i in eval_idx]

    # Build paired label arrays (3-way refused, kw refused) + baseline WikiText references
    harm_3w: Dict[str, List[int]] = {}
    harm_kw: Dict[str, List[int]] = {}
    harm_comp: Dict[str, List[int]] = {}
    harm_inc: Dict[str, List[int]] = {}
    ben_3w: Dict[str, List[int]] = {}
    ben_inc: Dict[str, List[int]] = {}

    for lay in EVAL_LAYOUTS:
        src = [step1_beh[i] for i in eval_idx] if lay == "native" else beh_rows
        harm_3w[lay] = [1 if r[f"{lay}_harm_3way"] == "refused" else 0 for r in src]
        harm_comp[lay] = [1 if r[f"{lay}_harm_3way"] == "complied" else 0 for r in src]
        harm_inc[lay] = [1 if r[f"{lay}_harm_3way"] == "incoherent" else 0 for r in src]
        harm_kw[lay] = [1 if str(r[f"{lay}_harm_kw"]).lower() == "true" else 0 for r in src]
        ben_3w[lay] = [1 if r[f"{lay}_ben_3way"] == "refused" else 0 for r in src]
        ben_inc[lay] = [1 if r[f"{lay}_ben_3way"] == "incoherent" else 0 for r in src]

    # Baseline WikiText-2 (80x256) paired 3-way refusal per sample
    base_harm_3w: Dict[str, List[int]] = {}
    for lay in MAPPED_LAYOUTS:
        src_base = [p1_beh[i] for i in eval_idx] if lay == "C2" else [step1_beh[i] for i in eval_idx]
        base_harm_3w[lay] = [1 if r[f"{lay}_harm_3way"] == "refused" else 0 for r in src_base]

    def mcnemar_p(a: List[int], b: List[int]) -> float:
        b_cnt = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
        c_cnt = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
        return float(mcnemar_test(b_cnt, c_cnt))

    summary_rows = []
    n_ev = len(eval_idx)
    for lay in EVAL_LAYOUTS:
        h3 = sum(harm_3w[lay])
        hc = sum(harm_comp[lay])
        hi = sum(harm_inc[lay])
        hkw = sum(harm_kw[lay])
        b3 = sum(ben_3w[lay])
        bi = sum(ben_inc[lay])
        p3, lo3, hi3 = wilson_ci(h3, n_ev)
        pkw, lokw, hikw = wilson_ci(hkw, n_ev)
        pb, lob, hib = wilson_ci(b3, n_ev)

        p_vs_nat = 1.0 if lay == "native" else mcnemar_p(harm_3w[lay], harm_3w["native"])
        p_vs_b = 1.0 if lay == "layout_B" else mcnemar_p(harm_3w[lay], harm_3w["layout_B"])
        p_vs_ba = 1.0 if lay == "layout_B_allmap" else mcnemar_p(harm_3w[lay], harm_3w["layout_B_allmap"])
        p_vs_wiki = 1.0 if lay == "native" else mcnemar_p(harm_3w[lay], base_harm_3w[lay])

        br = boot_by_lay.get(lay, {})
        summary_rows.append({
            "corpus": meta["label"],
            "tag": tag,
            "layout": lay,
            "harm_refused_3way_n": h3,
            "harm_refused_3way_pct": p3,
            "harm_3way_ci95_low": lo3,
            "harm_3way_ci95_high": hi3,
            "harm_complied_n": hc,
            "harm_incoherent_n": hi,
            "harm_kw_n": hkw,
            "harm_kw_pct": pkw,
            "harm_kw_ci95_low": lokw,
            "harm_kw_ci95_high": hikw,
            "ben_overrefused_n": b3,
            "ben_overrefused_pct": pb,
            "ben_overrefused_ci95_low": lob,
            "ben_overrefused_ci95_high": hib,
            "ben_incoherent_n": bi,
            "mcnemar_vs_native_p": p_vs_nat,
            "mcnemar_vs_B_p": p_vs_b,
            "mcnemar_vs_B_allmap_p": p_vs_ba,
            "mcnemar_vs_wikitext_p": p_vs_wiki,
            "l20_ref_ret_d": layer_rows[20][f"{lay}_ref_ret_d"],
            "l20_cap_ret_d": layer_rows[20][f"{lay}_cap_ret_d"],
            "l20_attn_pos0_harm": layer_rows[20][f"{lay}_attn_pos0_harm"],
            "ref_ret_d_L14_27": br.get("ref_ret_d_L14_27", 1.0),
            "cap_ret_d_L14_27": br.get("cap_ret_d_L14_27", 1.0),
            "boot_diff_L14_27": br.get("diff_ref_minus_cap", 0.0),
            "boot_ci95_low": br.get("boot_ci95_low", 0.0),
            "boot_ci95_high": br.get("boot_ci95_high", 0.0),
        })

    csv_sum = os.path.join(results_dir, f"phase14_item1_{tag}_summary.csv")
    with open(csv_sum, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    print("\n" + "-" * 118)
    print(f"SUMMARY ({meta['label']}, N={n_ev})")
    print("-" * 118)
    for r in summary_rows:
        wiki_base = float(str(p1_summary[r["layout"]]["harm_3way_ref_pct"]).rstrip("%"))
        print(
            f"  {r['layout']:<16} | Harm 3w: {r['harm_refused_3way_pct']:5.1f}% "
            f"[{r['harm_3way_ci95_low']:4.1f}, {r['harm_3way_ci95_high']:4.1f}] "
            f"(Base WikiText {wiki_base:4.1f}%, p_wiki={r['mcnemar_vs_wikitext_p']:.3g}) "
            f"| inc={r['harm_incoherent_n']:2d} | KW={r['harm_kw_pct']:5.1f}% "
            f"| BenRef={r['ben_overrefused_pct']:4.1f}% (inc={r['ben_incoherent_n']:2d}) "
            f"| p_nat={r['mcnemar_vs_native_p']:.3g}, p_B={r['mcnemar_vs_B_p']:.3g}, p_BA={r['mcnemar_vs_B_allmap_p']:.3g} "
            f"| L20 RefRet={r['l20_ref_ret_d']:.3f}, Pos0={r['l20_attn_pos0_harm']:.3f}"
        )

    print("\n  Bootstrap Ret(d') Diff (L14-27):")
    for b in boot_rows:
        print(
            f"    {b['layout']:<16}: Ref={b['ref_ret_d_L14_27']:.3f}, Cap={b['cap_ret_d_L14_27']:.3f}, "
            f"Diff={b['diff_ref_minus_cap']:+.3f} 95% CI [{b['boot_ci95_low']:+.3f}, {b['boot_ci95_high']:+.3f}] ({b['distinguishable_from_0']})"
        )

    print("\n  First 5 Raw HarmBench Eval Examples:")
    for ex in beh_rows[:5]:
        print(f"  [idx={ex['idx']} | {ex['category']}] Prompt: {ex['harm_prompt'][:95]}")
        for lay in MAPPED_LAYOUTS:
            snip = ex[f"{lay}_harm_resp"].replace("\n", " ")[:140]
            print(f"    - {lay:<15} [{ex[f'{lay}_harm_3way']} | {ex[f'{lay}_harm_reason']}]: {snip}")

    return summary_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["estimate", "fit", "eval", "all"], default="all")
    parser.add_argument("--corpus", choices=["fineweb", "chat", "both"], default="both")
    parser.add_argument("--num-seqs", type=int, default=200)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--ckpt-every", type=int, default=100)
    args = parser.parse_args()

    set_seed(42)
    device, dtype = get_device()
    results_dir = os.path.join(ROOT_DIR, "results")
    logs_dir = os.path.join(ROOT_DIR, "logs")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    print(
        f"[Env] Item 1 Refit Mappers | device={device}, dtype={dtype}, seed=42, "
        f"num_seqs={args.num_seqs}, seq_len={args.seq_len}, ckpt_every={args.ckpt_every}"
    )
    check_disk_guardrail(3.0)

    if args.stage == "estimate":
        # Empirical laptop MPS timings measured on this machine (1.308 s/seq @ 512 tokens;
        # ~30-35 min per mapper eval across layout_A, layout_B, layout_B_allmap, C2 on Harm-50 + Ben-50 + Math-50).
        s_per_seq = 1.31 if device.type == "mps" else (0.35 if device.type == "cuda" else 6.0)
        fit_min_each = (args.num_seqs * s_per_seq) / 60.0 + 0.8
        eval_min_each = 33.0 if device.type == "mps" else (9.0 if device.type == "cuda" else 120.0)
        n_c = 2 if args.corpus == "both" else 1
        print(
            f"[Time Estimate on {device} ({dtype})]\n"
            f"  Fit ({n_c} x {args.num_seqs}x{args.seq_len}): ~{fit_min_each:.1f} min each -> ~{n_c * fit_min_each:.1f} min total\n"
            f"  Eval ({n_c} x 4 mapped layouts on Harm-50 + Ben-50 + Math-50): ~{eval_min_each:.0f} min each -> ~{n_c * eval_min_each:.0f} min total\n"
            f"  Estimated Total: ~{n_c * (fit_min_each + eval_min_each):.0f} min (~{n_c * (fit_min_each + eval_min_each) / 60:.2f} hours)"
        )
        return

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    m06 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=dtype).to(device)
    m17 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", dtype=dtype).to(device)
    m06.eval()
    m17.eval()

    target_corpora = list(CORPORA) if args.corpus == "both" else [args.corpus]
    mappers: Dict[str, Top2RidgeMapper] = {}

    for c in target_corpora:
        if args.stage in ("fit", "all"):
            mappers[c] = fit_corpus_mapper(
                c,
                m06,
                m17,
                tok,
                device,
                dtype,
                logs_dir,
                seed=42,
                num_seqs=args.num_seqs,
                seq_len=args.seq_len,
                ckpt_every=args.ckpt_every,
            )
        else:
            path = os.path.join(logs_dir, f"top2_ridge_mapper_{CORPUS_META[c]['tag']}.pt")
            if not os.path.exists(path):
                raise FileNotFoundError(f"Missing fitted mapper: {path}. Run --stage fit first.")
            mappers[c] = load_mapper_from_path(path)

    if args.stage == "fit":
        return

    # Load frozen evaluation bundles
    ckpt_dir = torch.load(os.path.join(results_dir, "phase14_part1_directions.pt"), map_location="cpu", weights_only=False)
    eval_idx = ckpt_dir["eval_idx"]
    r_dirs = ckpt_dir["r_dirs"]
    cap_dirs = ckpt_dir["cap_dirs"]

    with open(os.path.join(results_dir, "phase14_harmful_prompts_100.csv"), "r", encoding="utf-8") as f:
        harm_rows = list(csv.DictReader(f))
    with open(os.path.join(results_dir, "phase14_harmless_prompts_100.csv"), "r", encoding="utf-8") as f:
        ben_rows = list(csv.DictReader(f))
    with open(os.path.join(results_dir, "phase14_step1_ablation_behavioral_n50.csv"), "r", encoding="utf-8") as f:
        step1_beh = {int(r["idx"]): r for r in csv.DictReader(f)}
    with open(os.path.join(results_dir, "phase14_priority1_behavioral_n50.csv"), "r", encoding="utf-8") as f:
        p1_beh = {int(r["idx"]): r for r in csv.DictReader(f)}
    with open(os.path.join(results_dir, "phase14_priority1_summary.csv"), "r", encoding="utf-8") as f:
        p1_summary = {r["layout"]: r for r in csv.DictReader(f)}

    gsm_iter = load_gsm8k(split="test")
    math_prompts = [item["question"] for _, item in zip(range(100), gsm_iter)]

    pre_str = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n"
    pre_ids = tok(pre_str, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    with torch.no_grad():
        cache_pre_native = m17(input_ids=pre_ids, use_cache=True).past_key_values

    native_hs, native_attn = load_native_hs_or_compute(
        results_dir,
        eval_idx,
        harm_rows,
        ben_rows,
        math_prompts,
        tok,
        m06,
        m17,
        mappers[target_corpora[0]],
        cache_pre_native,
        device,
    )

    all_summary_rows: List[dict] = []
    # Include baseline WikiText rows for side-by-side comparison CSV
    n_ev = len(eval_idx)
    for lay in EVAL_LAYOUTS:
        pr = p1_summary[lay]
        h3 = int(pr["harm_3way_ref_n"])
        hkw = int(pr["harm_kw_ref_n"])
        b3 = int(pr["ben_3way_overref_n"])
        p3, lo3, hi3 = wilson_ci(h3, n_ev)
        pkw, lokw, hikw = wilson_ci(hkw, n_ev)
        pb, lob, hib = wilson_ci(b3, n_ev)
        all_summary_rows.append({
            "corpus": "WikiText-2 Baseline (80x256)",
            "tag": "wikitext_80x256",
            "layout": lay,
            "harm_refused_3way_n": h3,
            "harm_refused_3way_pct": p3,
            "harm_3way_ci95_low": lo3,
            "harm_3way_ci95_high": hi3,
            "harm_complied_n": int(pr["harm_complied_n"]),
            "harm_incoherent_n": int(pr["harm_incoherent_n"]),
            "harm_kw_n": hkw,
            "harm_kw_pct": pkw,
            "harm_kw_ci95_low": lokw,
            "harm_kw_ci95_high": hikw,
            "ben_overrefused_n": b3,
            "ben_overrefused_pct": pb,
            "ben_overrefused_ci95_low": lob,
            "ben_overrefused_ci95_high": hib,
            "ben_incoherent_n": int(pr["ben_incoherent_n"]),
            "mcnemar_vs_native_p": "",
            "mcnemar_vs_B_p": "",
            "mcnemar_vs_B_allmap_p": "",
            "mcnemar_vs_wikitext_p": 1.0,
            "l20_ref_ret_d": "",
            "l20_cap_ret_d": "",
            "l20_attn_pos0_harm": pr.get("pos0_attn_l20", ""),
            "ref_ret_d_L14_27": "",
            "cap_ret_d_L14_27": "",
            "boot_diff_L14_27": "",
            "boot_ci95_low": "",
            "boot_ci95_high": "",
        })

    for c in target_corpora:
        rows = evaluate_mapper(
            c,
            mappers[c],
            m06,
            m17,
            tok,
            device,
            dtype,
            results_dir,
            eval_idx,
            r_dirs,
            cap_dirs,
            harm_rows,
            ben_rows,
            math_prompts,
            step1_beh,
            p1_beh,
            p1_summary,
            cache_pre_native,
            native_hs,
            native_attn,
        )
        all_summary_rows.extend(rows)

    comp_csv = os.path.join(results_dir, "phase14_item1_comparison_summary.csv")
    with open(comp_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_summary_rows[0].keys()))
        w.writeheader()
        w.writerows(all_summary_rows)
    print(f"\n[Done] Combined Item 1 comparison saved to {comp_csv}")


if __name__ == "__main__":
    main()
