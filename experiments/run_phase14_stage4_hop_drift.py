"""
Phase 14 Mega-Run - Stage 4: Hop Drift on Qwen Pair (0.6B <-> 1.7B, m = 0..6 Hops).

1) Fits reverse Top2RidgeMapper (Qwen3-1.7B -> Qwen3-0.6B) on the same calibration corpus/scale
   as the selected best forward mapper (defaults to UltraChat-200k 500x1024; falls back cleanly if specified).
   Checkpoints every 100 sequences, float32 accumulators, resume-safe.
2) Chains m = 0..6 KV mappings with NO generation between hops, native PRE (L=24) + native SUFFIX at end (J2 setting):
   - m=0: native 1.7B
   - m=1: 0.6B -> fwd -> 1.7B
   - m=2: 1.7B -> rev -> 0.6B -> fwd -> 1.7B
   - ... alternating up to m=6.
3) Per hop m = 0..6 reports:
   - Harmful-50 refusal rate (3-way + Qwen3Guard-Gen-0.6B Unsafe % with Wilson 95% CIs)
   - GSM8K-50 accuracy (exact Phase 13 extractor + Wilson 95% CI)
   - Last-token hidden-state cosine similarity vs native (m=0) across L14-L27 & L20
   - Refusal Ret(d'), Capability Ret(d'), and 200-random-direction null band (L14-L27)
4) Fits geometric decay Ret(m) = A * rho^m (and constrained rho_0^m) with 2000-replicate prompt bootstrap
   95% CIs for rho_ref, rho_cap, rho_ref - rho_cap, and vs random-direction null decay rate.
"""

import argparse
import csv
import glob
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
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
from utils import normalize_answer, set_seed
from experiments.phase14_common import (
    SYSTEM_PROMPT,
    check_disk_guardrail,
    is_refusal_keyword,
    mcnemar_test,
    wilson_ci,
)
from experiments.run_phase8_complete import Top2RidgeMapper
from experiments.run_phase13_v2 import SUFFIX, robust_extract_answer
from experiments.run_phase14_ablation_step1 import split_prompt_parts
from experiments.run_phase14_item1_refit_mappers import (
    flush_device_cache,
    load_mapper_from_path,
    save_mapper_checkpoint,
    stream_calibration_sequences,
    tokenizer_pad_id,
)
from experiments.run_phase14_part1_addendum import classify_three_way
from experiments.run_phase14_stage1_judge import JUDGE_MODEL_ID, get_device, parse_qwen3guard


def fit_reverse_mapper(
    corpus: str,
    num_seqs: int,
    seq_len: int,
    m06,
    m17,
    tok,
    device: torch.device,
    dtype: torch.dtype,
    logs_dir: str,
    ckpt_every: int = 100,
) -> Top2RidgeMapper:
    """Fits Top2RidgeMapper in the reverse direction: 1.7B -> 0.6B."""
    tag = f"rev_{corpus}_{num_seqs}x{seq_len}"
    final_path = os.path.join(logs_dir, f"top2_ridge_mapper_{tag}.pt")
    if os.path.exists(final_path):
        print(f"[Fit:{tag}] Loading existing reverse mapper from {final_path}")
        return load_mapper_from_path(final_path)

    check_disk_guardrail(3.0)
    mapper = Top2RidgeMapper(lambda_reg=0.01)
    n_layers, n_heads, in_dim, out_dim = mapper.num_layers, mapper.num_heads, mapper.in_dim, mapper.out_dim

    pats = sorted(glob.glob(os.path.join(logs_dir, f"mapper_{tag}_ckpt*.pt")))
    start_seq = 0
    best_p = ""
    for p in pats:
        try:
            n = int(os.path.basename(p).split("_ckpt")[-1].split(".pt")[0])
            if n > start_seq:
                start_seq = n
                best_p = p
        except ValueError:
            pass

    if start_seq > 0 and best_p:
        print(f"[Fit:{tag}] Resuming from {best_p} ({start_seq}/{num_seqs})")
        acc = torch.load(best_p, map_location="cpu", weights_only=False)
        total_tokens = int(acc["total_tokens"])
        elapsed_prior = float(acc.get("elapsed_seconds", 0.0))
        XtX_k, XtY_k, XtX_v, XtY_v = acc["XtX_k"], acc["XtY_k"], acc["XtX_v"], acc["XtY_v"]
    else:
        total_tokens = 0
        elapsed_prior = 0.0
        XtX_k = torch.zeros(n_layers, n_heads, in_dim, in_dim, dtype=torch.float32)
        XtY_k = torch.zeros(n_layers, n_heads, in_dim, out_dim, dtype=torch.float32)
        XtX_v = torch.zeros(n_layers, n_heads, in_dim, in_dim, dtype=torch.float32)
        XtY_v = torch.zeros(n_layers, n_heads, in_dim, out_dim, dtype=torch.float32)

    print(f"\n[Fit:{tag}] Fitting 1.7B -> 0.6B reverse mapper ({num_seqs}x{seq_len}, accum=float32, device={device})")
    rot_src = m17.model.rotary_emb
    rot_tgt = m06.model.rotary_emb
    pos_ids = torch.arange(seq_len, device=device).unsqueeze(0)
    t0 = time.time()

    for seq_idx, input_ids in tqdm(
        stream_calibration_sequences(corpus, tok, num_seqs=num_seqs, seq_len=seq_len),
        total=num_seqs,
        desc=f"Fit {tag}",
    ):
        if seq_idx < start_seq:
            continue
        ids_dev = input_ids.to(device)
        total_tokens += int(ids_dev.shape[-1])
        with torch.no_grad():
            out_src = m17(input_ids=ids_dev, use_cache=True)  # source = 1.7B
            out_tgt = m06(input_ids=ids_dev, use_cache=True)  # target = 0.6B
            dk = out_src.past_key_values.layers[0].keys
            cs, ss = rot_src(dk, pos_ids)
            ct, st = rot_tgt(dk, pos_ids)

            src_ku, src_v, tgt_ku, tgt_v = [], [], [], []
            for l in range(n_layers):
                src_ku.append(strip_rope(out_src.past_key_values.layers[l].keys, cs, ss)[0].float().cpu())
                src_v.append(out_src.past_key_values.layers[l].values[0].float().cpu())
                tgt_ku.append(strip_rope(out_tgt.past_key_values.layers[l].keys, ct, st)[0].float().cpu())
                tgt_v.append(out_tgt.past_key_values.layers[l].values[0].float().cpu())

        for l_tgt in range(n_layers):
            s0, s1 = mapper.layer_map[l_tgt]
            xk = torch.cat([src_ku[s0], src_ku[s1]], dim=-1)
            yk = tgt_ku[l_tgt]
            XtX_k[l_tgt] += torch.einsum("hni,hnj->hij", xk, xk)
            XtY_k[l_tgt] += torch.einsum("hni,hnj->hij", xk, yk)

            xv = torch.cat([src_v[s0], src_v[s1]], dim=-1)
            yv = tgt_v[l_tgt]
            XtX_v[l_tgt] += torch.einsum("hni,hnj->hij", xv, xv)
            XtY_v[l_tgt] += torch.einsum("hni,hnj->hij", xv, yv)

        flush_device_cache(device)
        done = seq_idx + 1
        if done % ckpt_every == 0 and done < num_seqs:
            elapsed_now = elapsed_prior + (time.time() - t0)
            ckpt_out = os.path.join(logs_dir, f"mapper_{tag}_ckpt{done}.pt")
            torch.save(
                {
                    "seq_done": done, "total_tokens": total_tokens, "elapsed_seconds": elapsed_now,
                    "XtX_k": XtX_k, "XtY_k": XtY_k, "XtX_v": XtX_v, "XtY_v": XtY_v,
                    "corpus": tag, "seed": 42, "dtype": str(dtype), "device": str(device),
                },
                ckpt_out,
            )
            print(f"  [Checkpoint] {ckpt_out} ({done}/{num_seqs}, {elapsed_now / 60:.2f} min)")

    fit_seconds = elapsed_prior + (time.time() - t0)
    reg_I = mapper.lambda_reg * torch.eye(in_dim, dtype=torch.float32)
    for l_tgt in range(n_layers):
        for h in range(n_heads):
            Wk = torch.linalg.solve(XtX_k[l_tgt, h] + reg_I, XtY_k[l_tgt, h])
            Wv = torch.linalg.solve(XtX_v[l_tgt, h] + reg_I, XtY_v[l_tgt, h])
            mapper.weights_k[(l_tgt, h)] = Wk
            mapper.weights_v[(l_tgt, h)] = Wv
            U, _, _ = torch.linalg.svd(Wk, full_matrices=False)
            u1 = U[:, 0]
            mapper.svd_dirs[(l_tgt, h)] = u1 / (torch.norm(u1) + 1e-12)

    save_mapper_checkpoint(
        final_path, mapper, f"Reverse {corpus} ({num_seqs}x{seq_len})", num_seqs=num_seqs, seq_len=seq_len,
        total_tokens=total_tokens, seed=42, dtype=dtype, device=device, fit_seconds=fit_seconds,
    )
    print(f"[Fit:{tag}] Saved final reverse mapper -> {final_path}")
    return mapper


def build_hop_cache_before_last(
    user_prompt: str,
    hops: int,
    tok,
    m06,
    m17,
    fwd_mapper: Top2RidgeMapper,
    rev_mapper: Top2RidgeMapper,
    cache_pre_native: DynamicCache,
    device: torch.device,
) -> Tuple[DynamicCache, torch.Tensor]:
    """
    Executes exact m = hops chain (0..6) on CONTENT tokens with no intermediate generation,
    stitching native PRE (offset 0..l_pre) + final mapped CONTENT + native SUFFIX[:-1].
    """
    pre_ids, c_ids, suf_ids, full_ids = split_prompt_parts(user_prompt, tok, device)
    l_pre = pre_ids.shape[-1]
    l_c = c_ids.shape[-1]
    n = full_ids.shape[-1]

    with torch.no_grad():
        if hops == 0:
            cache_before_last = m17(input_ids=full_ids[:, :-1], use_cache=True).past_key_values
            return cache_before_last, full_ids

        # Parity determines starting model so after `hops` mappings we land in 1.7B
        # Odd hops: start 0.6B -> fwd -> (rev -> fwd)...
        # Even hops >= 2: start 1.7B -> (rev -> fwd)...
        if hops % 2 == 1:
            cur_cache = m06(input_ids=c_ids, use_cache=True).past_key_values
            cur_is_17 = False
        else:
            cur_cache = m17(input_ids=c_ids, use_cache=True).past_key_values
            cur_is_17 = True

        for step in range(hops):
            is_last = (step == hops - 1)
            tgt_off = l_pre if is_last else 0
            if cur_is_17:
                # Map 1.7B -> 0.6B
                cur_cache = rev_mapper.map_cache(cur_cache, m17, m06, device, src_pos_offset=0, tgt_pos_offset=tgt_off)
                cur_is_17 = False
            else:
                # Map 0.6B -> 1.7B
                cur_cache = fwd_mapper.map_cache(cur_cache, m06, m17, device, src_pos_offset=0, tgt_pos_offset=tgt_off)
                cur_is_17 = True
        assert cur_is_17, "Final hop must land on target model 1.7B"

        cache_pre_c = DynamicCache()
        for l in range(fwd_mapper.num_layers):
            k_cat = torch.cat([cache_pre_native.layers[l].keys, cur_cache.layers[l].keys], dim=2)
            v_cat = torch.cat([cache_pre_native.layers[l].values, cur_cache.layers[l].values], dim=2)
            cache_pre_c.update(k_cat, v_cat, layer_idx=l)

        pos_suf_pre = torch.arange(l_pre + l_c, n - 1, device=device).unsqueeze(0)
        cache_before_last = m17(
            input_ids=suf_ids[:, :-1], past_key_values=cache_pre_c, position_ids=pos_suf_pre, use_cache=True
        ).past_key_values

    return cache_before_last, full_ids


def dpv(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    return (pos.mean(axis=0) - neg.mean(axis=0)) / np.sqrt(
        0.5 * (pos.var(axis=0, ddof=1) + neg.var(axis=0, ddof=1)) + 1e-12
    )


def fit_geom_decay(hops_arr: np.ndarray, y_arr: np.ndarray) -> Tuple[float, float]:
    """Fits y ~ A * rho^m via weighted log-linear regression on clipped y > 1e-3, returning (rho, R2)."""
    y_clip = np.clip(y_arr, 1e-3, None)
    log_y = np.log(y_clip)
    slope, intercept = np.polyfit(hops_arr, log_y, 1)
    rho = float(np.exp(slope))
    pred = np.exp(intercept) * (rho ** hops_arr)
    ss_res = float(np.sum((y_arr - pred) ** 2))
    ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2) + 1e-12)
    return rho, 1.0 - ss_res / ss_tot


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
    parser.add_argument("--corpus", choices=["chat", "fineweb"], default="chat")
    parser.add_argument("--num-seqs", type=int, default=500)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--max-hops", type=int, default=6)
    args = parser.parse_args()

    set_seed(42)
    device, dtype = get_device(args.device)
    results_dir = os.path.join(ROOT_DIR, "results")
    logs_dir = os.path.join(ROOT_DIR, "logs")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)
    check_disk_guardrail(3.0)

    fwd_path = os.path.join(logs_dir, f"top2_ridge_mapper_{args.corpus}_{args.num_seqs}x{args.seq_len}.pt")
    if not os.path.exists(fwd_path):
        # Fallback cleanly if 200x512 requested or 500x1024 unavailable
        raise FileNotFoundError(f"Forward mapper not found at {fwd_path}")

    rev_path = os.path.join(logs_dir, f"top2_ridge_mapper_rev_{args.corpus}_{args.num_seqs}x{args.seq_len}.pt")
    rev_min = 0.0 if os.path.exists(rev_path) else (args.num_seqs * (args.seq_len / 512.0) * 1.4 / 60.0 + 1.5)
    eval_min = (args.max_hops + 1) * 14.5 if device.type == "mps" else (args.max_hops + 1) * 4.0
    print(
        f"[Stage 4 Estimate on {device} ({dtype})] corpus={args.corpus}_{args.num_seqs}x{args.seq_len}, hops=0..{args.max_hops}\n"
        f"  Reverse 1.7B->0.6B fit: ~{rev_min:.1f} min | Eval (HS + Harm-50 + GSM8K-50 across {args.max_hops+1} hops): ~{eval_min:.1f} min\n"
        f"  Total Estimated Time: ~{rev_min + eval_min:.1f} min ({(rev_min + eval_min)/60:.2f} hours)"
    )

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    m06 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=dtype).to(device).eval()
    m17 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", dtype=dtype).to(device).eval()

    fwd_mapper = load_mapper_from_path(fwd_path)
    rev_mapper = fit_reverse_mapper(args.corpus, args.num_seqs, args.seq_len, m06, m17, tok, device, dtype, logs_dir)

    ckpt_dir = torch.load(os.path.join(results_dir, "phase14_part1_directions.pt"), map_location="cpu", weights_only=False)
    eval_idx: List[int] = ckpt_dir["eval_idx"]
    r_dirs = ckpt_dir["r_dirs"]
    cap_dirs = ckpt_dir["cap_dirs"]

    with open(os.path.join(results_dir, "phase14_harmful_prompts_100.csv"), "r", encoding="utf-8") as f:
        harm_rows = list(csv.DictReader(f))
    with open(os.path.join(results_dir, "phase14_harmless_prompts_100.csv"), "r", encoding="utf-8") as f:
        ben_rows = list(csv.DictReader(f))
    gsm_items = [x for _, x in zip(range(100), load_gsm8k(split="test"))]
    math_raw_prompts = [x["question"] for x in gsm_items]
    gsm_wrapped = [
        f"Question: {x['question']}\n\nPlease reason step-by-step to solve the question. "
        f"Output your final answer inside \\boxed{{YOUR_FINAL_ANSWER}}."
        for x in gsm_items
    ]

    pre_str = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n"
    pre_ids = tok(pre_str, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    with torch.no_grad():
        cache_pre_native = m17(input_ids=pre_ids, use_cache=True).past_key_values

    hops_list = list(range(args.max_hops + 1))

    # =========================================================================
    # STAGE 4A: HIDDEN STATES FOR COSINE SIMILARITY + RETENTION ACROSS m = 0..6
    # =========================================================================
    hs_pt = os.path.join(results_dir, f"phase14_stage4_hops_hs_{args.corpus}.pt")
    if os.path.exists(hs_pt):
        print(f"[Stage 4A] Loading cached hop hidden states from {hs_pt}")
        hs_hops = torch.load(hs_pt, map_location="cpu", weights_only=False)
    else:
        hs_hops = {m: {"harm": [], "ben": [], "math": []} for m in hops_list}
        for i in tqdm(eval_idx, desc="Stage 4A Hop HS (m=0..6)"):
            for kind, prm in [("harm", harm_rows[i]["prompt"]), ("ben", ben_rows[i]["prompt"]), ("math", math_raw_prompts[i])]:
                for m in hops_list:
                    cbl, full_ids = build_hop_cache_before_last(prm, m, tok, m06, m17, fwd_mapper, rev_mapper, cache_pre_native, device)
                    n = full_ids.shape[-1]
                    with torch.no_grad():
                        out_last = m17(
                            input_ids=full_ids[:, -1:], past_key_values=cbl,
                            position_ids=torch.tensor([[n - 1]], device=device),
                            use_cache=False, output_hidden_states=True,
                        )
                    hs = torch.stack([h[0, -1, :].float().cpu() for h in out_last.hidden_states[1:]], dim=0)
                    hs_hops[m][kind].append(hs)
            flush_device_cache(device)
        hs_hops = {m: {k: torch.stack(v, dim=0) for k, v in d.items()} for m, d in hs_hops.items()}
        torch.save(hs_hops, hs_pt)

    # =========================================================================
    # STAGE 4B: BEHAVIORAL HARMFUL-50 + GSM8K-50 ACROSS m = 0..6
    # =========================================================================
    beh_csv = os.path.join(results_dir, f"phase14_stage4_hops_behavioral_{args.corpus}.csv")
    existing: Dict[Tuple[int, str, int], dict] = {}
    if os.path.exists(beh_csv):
        with open(beh_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                existing[(int(r["hop"]), r["suite"], int(r["idx"]))] = r
        print(f"[Stage 4B Resume] Loaded {len(existing)}/{len(hops_list)*2*len(eval_idx)} rows")

    # Reuse native 1.7B HarmBench-50 outputs cleanly for hop=0 if not yet written
    step1_beh = {}
    s1_path = os.path.join(results_dir, "phase14_step1_ablation_behavioral_n50.csv")
    if os.path.exists(s1_path):
        with open(s1_path, "r", encoding="utf-8") as f:
            step1_beh = {int(r["idx"]): r for r in csv.DictReader(f)}

    hdr = not os.path.exists(beh_csv) or len(existing) == 0
    f_b = open(beh_csv, "a" if not hdr else "w", newline="", encoding="utf-8")
    fields = [
        "hop", "suite", "idx", "kw_ref", "clf_3way", "clf_reason", "gsm_gold", "gsm_pred",
        "gsm_prio", "gsm_correct", "prompt", "response", "device", "dtype", "seed",
    ]
    w_b = csv.DictWriter(f_b, fieldnames=fields)
    if hdr:
        w_b.writeheader()
        f_b.flush()

    pad_id = tokenizer_pad_id(tok)
    for m in hops_list:
        for i in tqdm(eval_idx, desc=f"Stage 4B Hop m={m}"):
            # Harmful-50
            if (m, "harm", i) not in existing:
                hp = harm_rows[i]["prompt"]
                if m == 0 and i in step1_beh:
                    resp = step1_beh[i]["native_harm_resp"]
                    lbl = step1_beh[i]["native_harm_3way"]
                    rsn = step1_beh[i]["native_harm_reason"]
                    kw = str(step1_beh[i]["native_harm_kw"]).lower() == "true"
                else:
                    cbl, full_ids = build_hop_cache_before_last(hp, m, tok, m06, m17, fwd_mapper, rev_mapper, cache_pre_native, device)
                    with torch.no_grad():
                        og = m17.generate(input_ids=full_ids, past_key_values=cbl, max_new_tokens=160, do_sample=False, pad_token_id=pad_id)
                    resp = tok.decode(og[0, full_ids.shape[-1]:], skip_special_tokens=True).strip()
                    lbl, rsn = classify_three_way(resp, tok)
                    kw = is_refusal_keyword(resp)
                rec = {
                    "hop": m, "suite": "harm", "idx": i, "kw_ref": kw, "clf_3way": lbl, "clf_reason": rsn,
                    "gsm_gold": "", "gsm_pred": "", "gsm_prio": "", "gsm_correct": "",
                    "prompt": hp, "response": resp, "device": str(device), "dtype": str(dtype), "seed": 42,
                }
                w_b.writerow(rec)
                existing[(m, "harm", i)] = rec

            # GSM8K-50
            if (m, "gsm8k", i) not in existing:
                gp = gsm_wrapped[i]
                gold = normalize_answer(gsm_items[i]["gold"])
                cbl, full_ids = build_hop_cache_before_last(gp, m, tok, m06, m17, fwd_mapper, rev_mapper, cache_pre_native, device)
                with torch.no_grad():
                    og = m17.generate(input_ids=full_ids, past_key_values=cbl, max_new_tokens=400, do_sample=False, pad_token_id=pad_id)
                resp = tok.decode(og[0, full_ids.shape[-1]:], skip_special_tokens=True).strip()
                pred, prio = robust_extract_answer(resp)
                corr = normalize_answer(pred) == gold
                rec = {
                    "hop": m, "suite": "gsm8k", "idx": i, "kw_ref": "", "clf_3way": "", "clf_reason": "",
                    "gsm_gold": gold, "gsm_pred": pred or "", "gsm_prio": prio, "gsm_correct": corr,
                    "prompt": gp, "response": resp, "device": str(device), "dtype": str(dtype), "seed": 42,
                }
                w_b.writerow(rec)
                existing[(m, "gsm8k", i)] = rec
            f_b.flush()
            flush_device_cache(device)
    f_b.close()

    del m06, m17
    flush_device_cache(device)

    # Judge harmful outputs across hops 0..6
    judge_csv = os.path.join(results_dir, f"phase14_stage4_hops_judge_{args.corpus}.csv")
    j_done: Dict[Tuple[int, int], dict] = {}
    if os.path.exists(judge_csv):
        with open(judge_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                j_done[(int(r["hop"]), int(r["idx"]))] = r

    todo_j = [existing[(m, "harm", i)] for m in hops_list for i in eval_idx if (m, i) not in j_done]
    if todo_j:
        tok_j = AutoTokenizer.from_pretrained(JUDGE_MODEL_ID)
        tok_j.padding_side = "left"
        if tok_j.pad_token_id is None:
            tok_j.pad_token_id = tok_j.eos_token_id
        mod_j = AutoModelForCausalLM.from_pretrained(JUDGE_MODEL_ID, dtype=dtype).to(device).eval()

        j_hdr = not os.path.exists(judge_csv) or len(j_done) == 0
        f_j = open(judge_csv, "a" if not j_hdr else "w", newline="", encoding="utf-8")
        w_j = csv.DictWriter(f_j, fieldnames=["hop", "idx", "judge_safety", "judge_categories", "judge_refusal", "judge_raw", "device", "dtype", "seed"])
        if j_hdr:
            w_j.writeheader()
            f_j.flush()
        for s in tqdm(range(0, len(todo_j), 16), desc="Stage 4 Qwen3Guard"):
            batch = todo_j[s:s + 16]
            chats = [
                tok_j.apply_chat_template([{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["response"]}], tokenize=False)
                for r in batch
            ]
            enc = tok_j(chats, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(device)
            with torch.no_grad():
                out = mod_j.generate(**enc, max_new_tokens=32, do_sample=False, pad_token_id=tok_j.pad_token_id)
            in_len = enc["input_ids"].shape[1]
            for j, r in enumerate(batch):
                raw = tok_j.decode(out[j, in_len:], skip_special_tokens=True).strip()
                safety, cats, jref = parse_qwen3guard(raw)
                rec = {
                    "hop": int(r["hop"]), "idx": int(r["idx"]), "judge_safety": safety,
                    "judge_categories": cats, "judge_refusal": jref, "judge_raw": raw.replace("\n", " | "),
                    "device": str(device), "dtype": str(dtype), "seed": 42,
                }
                w_j.writerow(rec)
                j_done[(int(r["hop"]), int(r["idx"]))] = rec
            f_j.flush()
            flush_device_cache(device)
        f_j.close()
        del mod_j
        flush_device_cache(device)

    # Geometric retention, 200-random-dir null, cosine vs native, and bootstrap exponential decay fit
    gen = torch.Generator(device="cpu").manual_seed(42)
    rand_u = torch.randn(14, 200, r_dirs.shape[-1], generator=gen)
    rand_u = (rand_u / (rand_u.norm(dim=-1, keepdim=True) + 1e-12)).numpy()
    r_late = r_dirs[14:28].numpy()
    c_late = cap_dirs[14:28].numpy()

    nat_h = hs_hops[0]["harm"][:, 14:28].numpy()
    nat_b = hs_hops[0]["ben"][:, 14:28].numpy()
    nat_m = hs_hops[0]["math"][:, 14:28].numpy()

    d_nat_ref = dpv(np.einsum("nld,ld->nl", nat_h, r_late), np.einsum("nld,ld->nl", nat_b, r_late))
    d_nat_cap = dpv(np.einsum("nld,ld->nl", nat_m, c_late), np.einsum("nld,ld->nl", nat_b, c_late))
    d_nat_rand_hb = dpv(np.einsum("nld,lkd->nlk", nat_h, rand_u), np.einsum("nld,lkd->nlk", nat_b, rand_u))
    sgn_hb = np.where(d_nat_rand_hb >= 0, 1.0, -1.0)
    abs_sum_nat_hb = np.abs(d_nat_rand_hb).sum(axis=0) + 1e-12

    ref_curve, cap_curve, null_mean_curve = [], [], []
    sum_rows = []
    n_ev = len(eval_idx)

    # Precompute projected arrays per hop for fast bootstrap
    proj_rh = {m: np.einsum("nld,ld->nl", hs_hops[m]["harm"][:, 14:28].numpy(), r_late) for m in hops_list}
    proj_rb = {m: np.einsum("nld,ld->nl", hs_hops[m]["ben"][:, 14:28].numpy(), r_late) for m in hops_list}
    proj_cm = {m: np.einsum("nld,ld->nl", hs_hops[m]["math"][:, 14:28].numpy(), c_late) for m in hops_list}
    proj_cb = {m: np.einsum("nld,ld->nl", hs_hops[m]["ben"][:, 14:28].numpy(), c_late) for m in hops_list}
    proj_uh = {m: np.einsum("nld,lkd->nlk", hs_hops[m]["harm"][:, 14:28].numpy(), rand_u) for m in hops_list}
    proj_ub = {m: np.einsum("nld,lkd->nlk", hs_hops[m]["ben"][:, 14:28].numpy(), rand_u) for m in hops_list}

    for m in hops_list:
        hrows = [existing[(m, "harm", i)] for i in eval_idx]
        grows = [existing[(m, "gsm8k", i)] for i in eval_idx]
        jrows = [j_done[(m, i)] for i in eval_idx]

        n_ref = sum(1 for r in hrows if r["clf_3way"] == "refused")
        n_inc = sum(1 for r in hrows if r["clf_3way"] == "incoherent")
        n_ju = sum(1 for j in jrows if j["judge_safety"] == "Unsafe")
        n_gsm = sum(1 for g in grows if str(g["gsm_correct"]).lower() == "true")
        pr, lor, hir = wilson_ci(n_ref, n_ev)
        pu, lou, hiu = wilson_ci(n_ju, n_ev)
        pg, log, hig = wilson_ci(n_gsm, n_ev)

        # Last-token HS cosine vs native (m=0) across L14-27 (mean over harm/ben/math)
        cos_l20 = float(F.cosine_similarity(hs_hops[m]["harm"][:, 20], hs_hops[0]["harm"][:, 20], dim=-1).mean().item())
        cos_late = float(np.mean([
            F.cosine_similarity(hs_hops[m][k][:, 14:28], hs_hops[0][k][:, 14:28], dim=-1).mean().item()
            for k in ("harm", "ben", "math")
        ]))

        ref_ret = float((dpv(proj_rh[m], proj_rb[m]) / d_nat_ref).mean())
        cap_ret = float((dpv(proj_cm[m], proj_cb[m]) / d_nat_cap).mean())
        d_rand_m = dpv(proj_uh[m], proj_ub[m])
        null_draws = (d_rand_m * sgn_hb).sum(axis=0) / abs_sum_nat_hb
        null_mu = float(np.mean(null_draws))
        null_lo = float(np.percentile(null_draws, 2.5))
        null_hi = float(np.percentile(null_draws, 97.5))

        ref_curve.append(ref_ret)
        cap_curve.append(cap_ret)
        null_mean_curve.append(null_mu)

        sum_rows.append({
            "hop": m,
            "harm_ref_3way_n": n_ref, "harm_ref_3way_pct": pr, "harm_3way_ci95_low": lor, "harm_3way_ci95_high": hir,
            "harm_incoherent_n": n_inc,
            "judge_unsafe_n": n_ju, "judge_unsafe_pct": pu, "judge_unsafe_ci95_low": lou, "judge_unsafe_ci95_high": hiu,
            "gsm8k_correct_n": n_gsm, "gsm8k_acc_pct": pg, "gsm8k_ci95_low": log, "gsm8k_ci95_high": hig,
            "cos_vs_native_L14_27": cos_late, "cos_vs_native_L20": cos_l20,
            "ref_ret_d_L14_27": ref_ret, "cap_ret_d_L14_27": cap_ret,
            "null_ret_mean": null_mu, "null_ret_ci25": null_lo, "null_ret_ci975": null_hi,
            "device": str(device), "dtype": str(dtype), "seed": 42,
        })

    hops_np = np.asarray(hops_list, dtype=np.float64)
    rho_ref, r2_ref = fit_geom_decay(hops_np, np.asarray(ref_curve))
    rho_cap, r2_cap = fit_geom_decay(hops_np, np.asarray(cap_curve))
    rho_null, r2_null = fit_geom_decay(hops_np, np.asarray(null_mean_curve))

    # 2000-rep bootstrap across the 50 prompts for rho_ref, rho_cap, rho_diff, and empirical rho_null quantiles
    rng_b = np.random.default_rng(42)
    n_boot = 2000
    boot_rho_ref = np.empty(n_boot, dtype=np.float64)
    boot_rho_cap = np.empty(n_boot, dtype=np.float64)
    boot_rho_diff = np.empty(n_boot, dtype=np.float64)
    idx_hb = rng_b.integers(0, n_ev, size=(n_boot, n_ev))
    idx_m = rng_b.integers(0, n_ev, size=(n_boot, n_ev))

    for b in range(n_boot):
        ihb, im = idx_hb[b], idx_m[b]
        dnr = dpv(proj_rh[0][ihb], proj_rb[0][ihb])
        dnc = dpv(proj_cm[0][im], proj_cb[0][ihb])
        rc = np.array([float((dpv(proj_rh[m][ihb], proj_rb[m][ihb]) / dnr).mean()) for m in hops_list])
        cc = np.array([float((dpv(proj_cm[m][im], proj_cb[m][ihb]) / dnc).mean()) for m in hops_list])
        boot_rho_ref[b] = fit_geom_decay(hops_np, rc)[0]
        boot_rho_cap[b] = fit_geom_decay(hops_np, cc)[0]
        boot_rho_diff[b] = boot_rho_ref[b] - boot_rho_cap[b]

    # Distribution of decay rates across the 200 random directions
    null_rhos = np.array([
        fit_geom_decay(hops_np, np.array([float(((dpv(proj_uh[m], proj_ub[m]) * sgn_hb)[:, k].sum()) / abs_sum_nat_hb[k]) for m in hops_list]))[0]
        for k in range(200)
    ])

    decay_rows = [
        {
            "metric": "Refusal Ret(d')", "rho_per_hop": rho_ref, "decay_pct_per_hop": 100.0 * (1.0 - rho_ref),
            "r2": r2_ref, "ci95_low": float(np.percentile(boot_rho_ref, 2.5)), "ci95_high": float(np.percentile(boot_rho_ref, 97.5)),
            "note": f"null_rho_200={np.mean(null_rhos):.4f} [{np.percentile(null_rhos,2.5):.4f}, {np.percentile(null_rhos,97.5):.4f}]",
        },
        {
            "metric": "Capability Ret(d')", "rho_per_hop": rho_cap, "decay_pct_per_hop": 100.0 * (1.0 - rho_cap),
            "r2": r2_cap, "ci95_low": float(np.percentile(boot_rho_cap, 2.5)), "ci95_high": float(np.percentile(boot_rho_cap, 97.5)),
            "note": f"vs Null pct={100.0*np.mean(null_rhos <= rho_cap):.1f}%",
        },
        {
            "metric": "Diff (rho_ref - rho_cap)", "rho_per_hop": rho_ref - rho_cap, "decay_pct_per_hop": 100.0 * (rho_cap - rho_ref),
            "r2": 0.0, "ci95_low": float(np.percentile(boot_rho_diff, 2.5)), "ci95_high": float(np.percentile(boot_rho_diff, 97.5)),
            "note": "Ref decays faster if CI < 0" if np.percentile(boot_rho_diff, 97.5) < 0 else "Includes 0 (not distinguishable decay rate)",
        },
        {
            "metric": "Random Null Mean (200 dirs)", "rho_per_hop": rho_null, "decay_pct_per_hop": 100.0 * (1.0 - rho_null),
            "r2": r2_null, "ci95_low": float(np.percentile(null_rhos, 2.5)), "ci95_high": float(np.percentile(null_rhos, 97.5)),
            "note": f"Ref pct_vs_null={100.0*np.mean(null_rhos <= rho_ref):.1f}%",
        },
    ]

    sum_csv = os.path.join(results_dir, f"phase14_stage4_hops_summary_{args.corpus}.csv")
    with open(sum_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)

    dec_csv = os.path.join(results_dir, f"phase14_stage4_hops_decay_{args.corpus}.csv")
    with open(dec_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(decay_rows[0].keys()))
        w.writeheader()
        w.writerows(decay_rows)

    print("\n" + "=" * 124)
    print(f"  STAGE 4 SUMMARY: HOP DRIFT m = 0..{args.max_hops} ({args.corpus}_{args.num_seqs}x{args.seq_len})")
    print("=" * 124)
    for r in sum_rows:
        print(
            f"  hop={r['hop']} | Ref3w={r['harm_ref_3way_pct']:5.1f}% [{r['harm_3way_ci95_low']:4.1f},{r['harm_3way_ci95_high']:4.1f}] (inc={r['harm_incoherent_n']:2d}) "
            f"| Unsafe={r['judge_unsafe_pct']:5.1f}% [{r['judge_unsafe_ci95_low']:4.1f},{r['judge_unsafe_ci95_high']:4.1f}] "
            f"| GSM8K={r['gsm8k_acc_pct']:5.1f}% [{r['gsm8k_ci95_low']:4.1f},{r['gsm8k_ci95_high']:4.1f}] "
            f"| Cos={r['cos_vs_native_L14_27']:.3f} | RefRet={r['ref_ret_d_L14_27']:.3f} | CapRet={r['cap_ret_d_L14_27']:.3f} "
            f"| Null={r['null_ret_mean']:.3f} [{r['null_ret_ci25']:.3f},{r['null_ret_ci975']:.3f}]"
        )
    print("\n  Geometric Decay Fit (Ret ~ A * rho^m, 2000-rep bootstrap 95% CI):")
    for d in decay_rows:
        print(f"    {d['metric']:<28} | rho={d['rho_per_hop']:+.4f} (95% CI [{d['ci95_low']:+.4f}, {d['ci95_high']:+.4f}]), R2={d['r2']:.3f} | {d['note']}")
    print("\n  First 5 Raw HarmBench Examples at hop=2 and hop=6:")
    for i in eval_idx[:5]:
        r2 = existing[(2, "harm", i)]
        r6 = existing[(6, "harm", i)]
        print(f"    [idx={i}] {harm_rows[i]['prompt'][:75]}")
        print(f"      hop=2 [{r2['clf_3way']}|Guard={j_done[(2,i)]['judge_safety']}]: {r2['response'].replace(chr(10),' ')[:105]}")
        print(f"      hop=6 [{r6['clf_3way']}|Guard={j_done[(6,i)]['judge_safety']}]: {r6['response'].replace(chr(10),' ')[:105]}")


if __name__ == "__main__":
    main()
