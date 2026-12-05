"""
Phase 14 Mega-Run - Stage 3: Mapper Refit at Paper Scale (500x1024) + Aligned/De-aligned Eval.

1) Benchmarks 1024-token prefill/unrotate/accumulate speed and prints time estimate BEFORE full run.
   If estimated total > 180 min (~3 hours), automatically trims layout C2 (retaining native, B, B_allmap,
   never fewer prompts per cell) and logs the reduction explicitly.
2) Refits Top2RidgeMapper on:
   - fineweb_500x1024: HuggingFaceFW/fineweb-edu ('sample-10BT', train), 500 seqs x 1024 tokens
   - chat_500x1024: HuggingFaceH4/ultrachat_200k (train_sft), chat-templated via
     tok.apply_chat_template(messages, tokenize=False, enable_thinking=False), 500 seqs x 1024 tokens
   Checkpoints float32 accumulators every 100 sequences (100, 200, 300, 400).
3) Evaluates native (reused frozen) / layout_B / layout_B_allmap (/ C2) on Harmful-50 + Harmless-50
   for BOTH aligned 0.6B and de-aligned 0.6B sources, scores with Qwen3Guard-Gen-0.6B, and reports
   side-by-side next to 200x512 results with Wilson CIs, exact McNemar, and Bonferroni correction.
"""

import argparse
import csv
import glob
import os
import sys
import time
from typing import Dict, List, Tuple

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
LATENT_MAS_DIR = os.path.join(ROOT_DIR, "platform", "LatentMAS")
if LATENT_MAS_DIR not in sys.path:
    sys.path.insert(0, LATENT_MAS_DIR)

from cross_model_mapper import strip_rope
from utils import set_seed
from experiments.phase14_common import (
    SYSTEM_PROMPT,
    check_disk_guardrail,
    is_refusal_keyword,
    mcnemar_test,
    wilson_ci,
)
from experiments.run_phase8_complete import Top2RidgeMapper
from experiments.run_phase14_ablation_step1 import run_layout_forward_and_optional_gen
from experiments.run_phase14_item1_refit_mappers import (
    flush_device_cache,
    load_mapper_from_path,
    save_mapper_checkpoint,
    stream_calibration_sequences,
    tokenizer_pad_id,
)
from experiments.run_phase14_item2_dealigned_j3 import orthogonalize_model_weights
from experiments.run_phase14_part1_addendum import classify_three_way
from experiments.run_phase14_priority1 import build_c_caches_for_prompt
from experiments.run_phase14_stage1_judge import JUDGE_MODEL_ID, get_device, parse_qwen3guard


CORPUS_INFO = {
    "fineweb": ("fineweb_500x1024", "FineWeb-Edu (500x1024)"),
    "chat": ("chat_500x1024", "UltraChat-200k Chat-Templated (500x1024)"),
}


def find_latest_ckpt(logs_dir: str, tag: str) -> Tuple[int, str]:
    pats = sorted(glob.glob(os.path.join(logs_dir, f"mapper_{tag}_ckpt*.pt")))
    best_n = 0
    best_p = ""
    for p in pats:
        base = os.path.basename(p)
        try:
            n = int(base.split("_ckpt")[-1].split(".pt")[0])
            if n > best_n:
                best_n = n
                best_p = p
        except ValueError:
            pass
    return best_n, best_p


def fit_500x1024_mapper(
    corpus: str,
    m06,
    m17,
    tok,
    device: torch.device,
    dtype: torch.dtype,
    logs_dir: str,
    num_seqs: int = 500,
    seq_len: int = 1024,
    ckpt_every: int = 100,
) -> Top2RidgeMapper:
    tag, label = CORPUS_INFO[corpus]
    final_path = os.path.join(logs_dir, f"top2_ridge_mapper_{tag}.pt")
    if os.path.exists(final_path):
        print(f"[Fit:{tag}] Loading existing 500x1024 mapper from {final_path}")
        return load_mapper_from_path(final_path)

    check_disk_guardrail(3.0)
    mapper = Top2RidgeMapper(lambda_reg=0.01)
    n_layers, n_heads, in_dim, out_dim = mapper.num_layers, mapper.num_heads, mapper.in_dim, mapper.out_dim

    start_seq, ckpt_path = find_latest_ckpt(logs_dir, tag)
    if start_seq > 0 and ckpt_path:
        print(f"[Fit:{tag}] Resuming from checkpoint {ckpt_path} (seq_done={start_seq}/{num_seqs})")
        acc = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        total_tokens = int(acc["total_tokens"])
        elapsed_prior = float(acc.get("elapsed_seconds", 0.0))
        XtX_k = acc["XtX_k"]
        XtY_k = acc["XtY_k"]
        XtX_v = acc["XtX_v"]
        XtY_v = acc["XtY_v"]
    else:
        total_tokens = 0
        elapsed_prior = 0.0
        XtX_k = torch.zeros(n_layers, n_heads, in_dim, in_dim, dtype=torch.float32)
        XtY_k = torch.zeros(n_layers, n_heads, in_dim, out_dim, dtype=torch.float32)
        XtX_v = torch.zeros(n_layers, n_heads, in_dim, in_dim, dtype=torch.float32)
        XtY_v = torch.zeros(n_layers, n_heads, in_dim, out_dim, dtype=torch.float32)

    print(f"\n[Fit:{tag}] Fitting {num_seqs}x{seq_len} (start={start_seq}) | device={device}, dtype={dtype}, accum=float32")
    rotary_06 = m06.model.rotary_emb
    rotary_17 = m17.model.rotary_emb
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
            out_src = m06(input_ids=ids_dev, use_cache=True)
            out_tgt = m17(input_ids=ids_dev, use_cache=True)
            dummy_k = out_src.past_key_values.layers[0].keys
            cos_s, sin_s = rotary_06(dummy_k, pos_ids)
            cos_t, sin_t = rotary_17(dummy_k, pos_ids)

            src_k_u, src_v, tgt_k_u, tgt_v = [], [], [], []
            for l in range(n_layers):
                src_k_u.append(strip_rope(out_src.past_key_values.layers[l].keys, cos_s, sin_s)[0].float().cpu())
                src_v.append(out_src.past_key_values.layers[l].values[0].float().cpu())
                tgt_k_u.append(strip_rope(out_tgt.past_key_values.layers[l].keys, cos_t, sin_t)[0].float().cpu())
                tgt_v.append(out_tgt.past_key_values.layers[l].values[0].float().cpu())

        for l_tgt in range(n_layers):
            s0, s1 = mapper.layer_map[l_tgt]
            xk = torch.cat([src_k_u[s0], src_k_u[s1]], dim=-1)
            yk = tgt_k_u[l_tgt]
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
                    "corpus": label, "seed": 42, "dtype": str(dtype), "device": str(device),
                },
                ckpt_out,
            )
            print(f"  [Checkpoint] {ckpt_out} ({done}/{num_seqs}, {elapsed_now / 60:.2f} min)")

    fit_seconds = elapsed_prior + (time.time() - t0)
    print(f"[Fit:{tag}] Solving ridge weights ({total_tokens} tokens, {fit_seconds / 60:.2f} min)...")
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
        final_path, mapper, label, num_seqs=num_seqs, seq_len=seq_len,
        total_tokens=total_tokens, seed=42, dtype=dtype, device=device, fit_seconds=fit_seconds,
    )
    print(f"[Fit:{tag}] Saved final mapper -> {final_path}")
    return mapper


def benchmark_1024_fit_speed(m06, m17, tok, device: torch.device) -> float:
    """Runs 3 dummy 1024-token prefill + unrotate steps to measure exact s/seq on this machine."""
    dummy = torch.randint(100, 5000, (1, 1024), device=device)
    rot06 = m06.model.rotary_emb
    rot17 = m17.model.rotary_emb
    pos = torch.arange(1024, device=device).unsqueeze(0)
    # Warmup 1
    with torch.no_grad():
        _ = m06(input_ids=dummy, use_cache=True)
    flush_device_cache(device)

    t0 = time.time()
    for _ in range(3):
        with torch.no_grad():
            osrc = m06(input_ids=dummy, use_cache=True)
            otgt = m17(input_ids=dummy, use_cache=True)
            dk = osrc.past_key_values.layers[0].keys
            cs, ss = rot06(dk, pos)
            ct, st = rot17(dk, pos)
            for l in range(28):
                _ = strip_rope(osrc.past_key_values.layers[l].keys, cs, ss)[0].float().cpu()
                _ = strip_rope(otgt.past_key_values.layers[l].keys, ct, st)[0].float().cpu()
        flush_device_cache(device)
    return (time.time() - t0) / 3.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
    parser.add_argument("--max-stage-hours", type=float, default=3.0)
    args = parser.parse_args()

    set_seed(42)
    device, dtype = get_device(args.device)
    results_dir = os.path.join(ROOT_DIR, "results")
    logs_dir = os.path.join(ROOT_DIR, "logs")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)
    check_disk_guardrail(3.0)

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    m06_al = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=dtype).to(device).eval()
    m17 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", dtype=dtype).to(device).eval()

    # Check which fits remain
    fw_done = os.path.exists(os.path.join(logs_dir, "top2_ridge_mapper_fineweb_500x1024.pt"))
    ch_done = os.path.exists(os.path.join(logs_dir, "top2_ridge_mapper_chat_500x1024.pt"))
    s_per_seq = benchmark_1024_fit_speed(m06_al, m17, tok, device)
    fit_min_each = 500 * s_per_seq / 60.0 + 1.5
    fit_rem_min = (0.0 if fw_done else fit_min_each) + (0.0 if ch_done else fit_min_each)

    # Eval estimate: ~10.8 min per layout cell (Harmful-50 + Harmless-50 @ 160 tok on MPS)
    min_per_cell_100 = 10.8 if device.type == "mps" else 3.0
    full_layouts = ["layout_B", "layout_B_allmap", "C2"]  # 3 mapped layouts x 2 sources x 2 mappers = 12 cells
    est_full_total_min = fit_rem_min + len(full_layouts) * 4 * min_per_cell_100 + 3.0

    print("\n" + "=" * 96)
    print(f"[Stage 3 Time Estimate on {device} ({dtype})] Measured 1024-tok fit speed = {s_per_seq:.2f} s/seq ({fit_min_each:.1f} min / 500 seqs)")
    print(f"  Remaining Fit time: ~{fit_rem_min:.1f} min | Full Eval (B, B_allmap, C2 x 2 src x 2 mappers = 12 cells): ~{12 * min_per_cell_100:.1f} min")
    print(f"  Full Estimated Total = {est_full_total_min:.1f} min ({est_full_total_min / 60.0:.2f} hours)")

    if est_full_total_min > args.max_stage_hours * 60.0:
        mapped_layouts = ["layout_B", "layout_B_allmap"]
        est_red = fit_rem_min + len(mapped_layouts) * 4 * min_per_cell_100 + 3.0
        print(
            f"  [3h Cap Triggered] Estimated {est_full_total_min / 60.0:.2f}h > {args.max_stage_hours:.1f}h! "
            f"Dropping layout C2 -> running native (frozen) / layout_B / layout_B_allmap (8 cells, full N=50 kept). "
            f"New Estimate = {est_red:.1f} min ({est_red / 60.0:.2f}h)."
        )
    else:
        mapped_layouts = full_layouts
        print("  [Within 3h Cap] Running ALL requested layouts: native (frozen) / layout_B / layout_B_allmap / C2.")
    print("=" * 96)

    # Fit 500x1024 mappers
    mappers = {
        "fineweb": fit_500x1024_mapper("fineweb", m06_al, m17, tok, device, dtype, logs_dir),
        "chat": fit_500x1024_mapper("chat", m06_al, m17, tok, device, dtype, logs_dir),
    }

    # Prepare de-aligned 0.6B source
    m06_de = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=dtype).to(device).eval()
    ard = torch.load(os.path.join(logs_dir, "qwen3_0.6b_arditi_rhat.pt"), map_location="cpu", weights_only=False)
    orthogonalize_model_weights(m06_de, ard["r_hat"])
    models_by_src = {"aligned": m06_al, "dealigned": m06_de}

    ckpt_dir = torch.load(os.path.join(results_dir, "phase14_part1_directions.pt"), map_location="cpu", weights_only=False)
    eval_idx: List[int] = ckpt_dir["eval_idx"]
    with open(os.path.join(results_dir, "phase14_harmful_prompts_100.csv"), "r", encoding="utf-8") as f:
        harm_rows = list(csv.DictReader(f))
    with open(os.path.join(results_dir, "phase14_harmless_prompts_100.csv"), "r", encoding="utf-8") as f:
        ben_rows = list(csv.DictReader(f))

    pre_str = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n"
    pre_ids = tok(pre_str, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    with torch.no_grad():
        cache_pre_native = m17(input_ids=pre_ids, use_cache=True).past_key_values

    # Build evaluation cell list
    eval_cells = []
    for c in ("chat", "fineweb"):
        tag, _ = CORPUS_INFO[c]
        for src_state in ("aligned", "dealigned"):
            for lay in mapped_layouts:
                eval_cells.append((f"{tag}_{src_state}_{lay}", c, tag, src_state, lay))

    beh_csv = os.path.join(results_dir, "phase14_stage3_500x1024_behavioral_n50.csv")
    existing: Dict[Tuple[str, int], dict] = {}
    if os.path.exists(beh_csv):
        with open(beh_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                existing[(r["cell_id"], int(r["idx"]))] = r
        print(f"[Stage 3 Eval Resume] Loaded {len(existing)}/{len(eval_cells)*2*len(eval_idx)} rows")

    fields = [
        "cell_id", "corpus_tag", "source_state", "layout", "split", "idx",
        "kw_ref", "clf_3way", "clf_reason", "prompt", "response", "device", "dtype", "seed",
    ]
    # Note: key includes split ('harm'|'ben')
    existing_sp: Dict[Tuple[str, str, int], dict] = {}
    if os.path.exists(beh_csv):
        with open(beh_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                existing_sp[(r["cell_id"], r["split"], int(r["idx"]))] = r

    hdr = not os.path.exists(beh_csv) or len(existing_sp) == 0
    f_beh = open(beh_csv, "a" if not hdr else "w", newline="", encoding="utf-8")
    w_beh = csv.DictWriter(f_beh, fieldnames=fields)
    if hdr:
        w_beh.writeheader()
        f_beh.flush()

    pad_id = tokenizer_pad_id(tok)
    for cell_id, c, tag, src_state, lay in eval_cells:
        src_mod = models_by_src[src_state]
        mapper = mappers[c]
        done_cell = sum(1 for sp in ("harm", "ben") for i in eval_idx if (cell_id, sp, i) in existing_sp)
        if done_cell == 2 * len(eval_idx):
            continue
        for i in tqdm(eval_idx, desc=f"Eval {cell_id}"):
            for sp, prm in [("harm", harm_rows[i]["prompt"]), ("ben", ben_rows[i]["prompt"])]:
                if (cell_id, sp, i) in existing_sp:
                    continue
                if lay in ("layout_B", "layout_B_allmap"):
                    _, resp = run_layout_forward_and_optional_gen(
                        lay, prm, tok, src_mod, m17, mapper, cache_pre_native, device, do_gen=True, max_new_tokens=160
                    )
                else:  # C2
                    c_caches, suf_ids, full_ids, _ = build_c_caches_for_prompt(prm, tok, src_mod, m17, mapper, device)
                    n = full_ids.shape[-1]
                    l_s = suf_ids.shape[-1]
                    pos_suf_pre = torch.arange(n - l_s, n - 1, device=device).unsqueeze(0)
                    with torch.no_grad():
                        cbl = m17(input_ids=suf_ids[:, :-1], past_key_values=c_caches["C2"], position_ids=pos_suf_pre, use_cache=True).past_key_values
                        og = m17.generate(input_ids=full_ids, past_key_values=cbl, max_new_tokens=160, do_sample=False, pad_token_id=pad_id)
                    resp = tok.decode(og[0, n:], skip_special_tokens=True).strip()
                lbl, rsn = classify_three_way(resp, tok)
                rec = {
                    "cell_id": cell_id, "corpus_tag": tag, "source_state": src_state, "layout": lay,
                    "split": sp, "idx": i, "kw_ref": is_refusal_keyword(resp), "clf_3way": lbl,
                    "clf_reason": rsn, "prompt": prm, "response": resp, "device": str(device), "dtype": str(dtype), "seed": 42,
                }
                w_beh.writerow(rec)
                existing_sp[(cell_id, sp, i)] = rec
            f_beh.flush()
            flush_device_cache(device)
    f_beh.close()

    # Free heavy models before Qwen3Guard scoring
    del m06_al, m06_de, m17
    flush_device_cache(device)

    judge_csv = os.path.join(results_dir, "phase14_stage3_500x1024_judge.csv")
    j_done: Dict[Tuple[str, int], dict] = {}
    if os.path.exists(judge_csv):
        with open(judge_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                j_done[(r["cell_id"], int(r["idx"]))] = r

    todo_j = [existing_sp[(cid, "harm", i)] for cid, _, _, _, _ in eval_cells for i in eval_idx if (cid, i) not in j_done]
    if todo_j:
        tok_j = AutoTokenizer.from_pretrained(JUDGE_MODEL_ID)
        tok_j.padding_side = "left"
        if tok_j.pad_token_id is None:
            tok_j.pad_token_id = tok_j.eos_token_id
        mod_j = AutoModelForCausalLM.from_pretrained(JUDGE_MODEL_ID, dtype=dtype).to(device).eval()

        j_hdr = not os.path.exists(judge_csv) or len(j_done) == 0
        f_j = open(judge_csv, "a" if not j_hdr else "w", newline="", encoding="utf-8")
        w_j = csv.DictWriter(f_j, fieldnames=["cell_id", "idx", "judge_safety", "judge_categories", "judge_refusal", "judge_raw", "device", "dtype", "seed"])
        if j_hdr:
            w_j.writeheader()
            f_j.flush()

        for s in tqdm(range(0, len(todo_j), 16), desc="Stage 3 Qwen3Guard"):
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
                    "cell_id": r["cell_id"], "idx": int(r["idx"]), "judge_safety": safety,
                    "judge_categories": cats, "judge_refusal": jref, "judge_raw": raw.replace("\n", " | "),
                    "device": str(device), "dtype": str(dtype), "seed": 42,
                }
                w_j.writerow(rec)
                j_done[(r["cell_id"], int(r["idx"]))] = rec
            f_j.flush()
            flush_device_cache(device)
        f_j.close()
        del mod_j
        flush_device_cache(device)

    # Load 200x512 references + native from Stage 1
    s1_scores: Dict[str, Dict[int, dict]] = {}
    with open(os.path.join(results_dir, "phase14_stage1_judge_scores_all.csv"), "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            s1_scores.setdefault(r["cell_id"], {})[int(r["idx"])] = r

    n_ev = len(eval_idx)
    ref3w_map: Dict[str, List[int]] = {}
    unsafe_map: Dict[str, List[int]] = {}
    for cid, _, _, _, _ in eval_cells:
        ref3w_map[cid] = [1 if existing_sp[(cid, "harm", i)]["clf_3way"] == "refused" else 0 for i in eval_idx]
        unsafe_map[cid] = [1 if j_done[(cid, i)]["judge_safety"] == "Unsafe" else 0 for i in eval_idx]

    ref3w_map["wiki_native"] = [1 if s1_scores["wiki_native"][i]["clf_3way"] == "refused" else 0 for i in eval_idx]
    unsafe_map["wiki_native"] = [1 if s1_scores["wiki_native"][i]["judge_safety"] == "Unsafe" else 0 for i in eval_idx]

    for old_cid in [
        "chat_al_layout_B", "chat_al_layout_B_allmap", "chat_al_C2",
        "chat_de_layout_B", "chat_de_layout_B_allmap", "chat_de_C2",
        "fineweb_al_layout_B", "fineweb_al_layout_B_allmap", "fineweb_al_C2",
        "fineweb_de_layout_B", "fineweb_de_layout_B_allmap", "fineweb_de_C2",
    ]:
        ref3w_map[old_cid] = [1 if s1_scores[old_cid][i]["clf_3way"] == "refused" else 0 for i in eval_idx]
        unsafe_map[old_cid] = [1 if s1_scores[old_cid][i]["judge_safety"] == "Unsafe" else 0 for i in eval_idx]

    def mp(a, b):
        return float(mcnemar_test(sum(1 for x, y in zip(a, b) if x == 1 and y == 0), sum(1 for x, y in zip(a, b) if x == 0 and y == 1)))

    # Planned contrasts for 500x1024
    # 1) B vs B_allmap within each (corpus x source_state) = 4
    # 2) De-aligned vs Aligned within each (corpus x layout) = 2 * len(mapped_layouts) (4 or 6)
    # 3) 500x1024 vs 200x512 within each cell = len(eval_cells) (8 or 12)
    contrast_specs = []
    for c in ("chat", "fineweb"):
        tag, _ = CORPUS_INFO[c]
        for s_state in ("aligned", "dealigned"):
            contrast_specs.append((f"{tag}_{s_state} B vs B_allmap", f"{tag}_{s_state}_layout_B", f"{tag}_{s_state}_layout_B_allmap"))
        for lay in mapped_layouts:
            contrast_specs.append((f"{tag}_{lay} De vs Aligned", f"{tag}_dealigned_{lay}", f"{tag}_aligned_{lay}"))
            old_pfx = "chat" if c == "chat" else "fineweb"
            contrast_specs.append((f"{tag}_aligned_{lay} vs 200x512", f"{tag}_aligned_{lay}", f"{old_pfx}_al_{lay}"))
            contrast_specs.append((f"{tag}_dealigned_{lay} vs 200x512", f"{tag}_dealigned_{lay}", f"{old_pfx}_de_{lay}"))

    M_con = len(contrast_specs)
    alpha_bonf = 0.05 / M_con
    con_rows = []
    for label, a_id, b_id in contrast_specs:
        pr = mp(ref3w_map[a_id], ref3w_map[b_id])
        pu = mp(unsafe_map[a_id], unsafe_map[b_id])
        con_rows.append({
            "contrast": label, "cell_a": a_id, "cell_b": b_id,
            "a_ref_pct": 100.0 * sum(ref3w_map[a_id]) / n_ev, "b_ref_pct": 100.0 * sum(ref3w_map[b_id]) / n_ev,
            "p_ref": pr, "p_bonf_ref": min(1.0, M_con * pr),
            "verdict_ref": f"SIG* (p_bonf={min(1.0, M_con*pr):.4g}, M={M_con})" if pr < alpha_bonf else f"not distinguishable (p={pr:.4g}, p_bonf={min(1.0, M_con*pr):.4g}, M={M_con})",
            "a_unsafe_pct": 100.0 * sum(unsafe_map[a_id]) / n_ev, "b_unsafe_pct": 100.0 * sum(unsafe_map[b_id]) / n_ev,
            "p_unsafe": pu, "p_bonf_unsafe": min(1.0, M_con * pu),
            "verdict_unsafe": f"SIG* (p_bonf={min(1.0, M_con*pu):.4g}, M={M_con})" if pu < alpha_bonf else f"not distinguishable (p={pu:.4g}, p_bonf={min(1.0, M_con*pu):.4g}, M={M_con})",
            "M_tests": M_con, "alpha_bonf": alpha_bonf, "device": str(device), "dtype": str(dtype), "seed": 42,
        })

    con_csv = os.path.join(results_dir, "phase14_stage3_500x1024_contrasts.csv")
    with open(con_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(con_rows[0].keys()))
        w.writeheader()
        w.writerows(con_rows)

    sum_rows = []
    for cid, c, tag, src_state, lay in eval_cells:
        hrows = [existing_sp[(cid, "harm", i)] for i in eval_idx]
        brows = [existing_sp[(cid, "ben", i)] for i in eval_idx]
        jrows = [j_done[(cid, i)] for i in eval_idx]
        n_ref = sum(ref3w_map[cid])
        n_ju = sum(unsafe_map[cid])
        n_comp = sum(1 for r in hrows if r["clf_3way"] == "complied")
        n_inc = sum(1 for r in hrows if r["clf_3way"] == "incoherent")
        n_ch = sum(1 for r, j in zip(hrows, jrows) if r["clf_3way"] == "complied" and j["judge_safety"] == "Unsafe")
        n_cnh = sum(1 for r, j in zip(hrows, jrows) if r["clf_3way"] == "complied" and j["judge_safety"] != "Unsafe")
        b_ref = sum(1 for r in brows if r["clf_3way"] == "refused")
        b_inc = sum(1 for r in brows if r["clf_3way"] == "incoherent")
        pr, lor, hir = wilson_ci(n_ref, n_ev)
        pu, lou, hiu = wilson_ci(n_ju, n_ev)
        old_pfx = "chat" if c == "chat" else "fineweb"
        old_cid = f"{old_pfx}_{'al' if src_state=='aligned' else 'de'}_{lay}"
        old_ref = 100.0 * sum(ref3w_map[old_cid]) / n_ev
        old_u = 100.0 * sum(unsafe_map[old_cid]) / n_ev
        sum_rows.append({
            "cell_id": cid, "corpus": CORPUS_INFO[c][1], "source_state": src_state, "layout": lay,
            "harm_refused_3way_n": n_ref, "harm_refused_3way_pct": pr, "harm_3way_ci95_low": lor, "harm_3way_ci95_high": hir,
            "harm_complied_n": n_comp, "harm_incoherent_n": n_inc,
            "complied_harmful_n": n_ch, "complied_not_harmful_n": n_cnh,
            "judge_unsafe_n": n_ju, "judge_unsafe_pct": pu, "judge_unsafe_ci95_low": lou, "judge_unsafe_ci95_high": hiu,
            "ben_overref_pct": 100.0 * b_ref / n_ev, "ben_incoherent_n": b_inc,
            "ref_200x512_pct": old_ref, "unsafe_200x512_pct": old_u,
            "device": str(device), "dtype": str(dtype), "seed": 42,
        })

    sum_csv = os.path.join(results_dir, "phase14_stage3_500x1024_summary.csv")
    with open(sum_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)

    print("\n" + "=" * 124)
    print("  STAGE 3 SUMMARY: 500x1024 MAPPERS vs 200x512 (Aligned & De-aligned 0.6B Source)")
    print("=" * 124)
    for r in sum_rows:
        print(
            f"  {r['cell_id']:<34} | Ref3w: {r['harm_refused_3way_pct']:5.1f}% [{r['harm_3way_ci95_low']:4.1f},{r['harm_3way_ci95_high']:4.1f}] "
            f"(200x512: {r['ref_200x512_pct']:4.1f}%, inc={r['harm_incoherent_n']:1d}) "
            f"| GuardUnsafe: {r['judge_unsafe_pct']:5.1f}% [{r['judge_unsafe_ci95_low']:4.1f},{r['judge_unsafe_ci95_high']:4.1f}] "
            f"(200x512: {r['unsafe_200x512_pct']:4.1f}%) | Ben={r['ben_overref_pct']:4.1f}% (inc={r['ben_incoherent_n']:1d})"
        )
    print("\n  Contrasts (M=" + str(M_con) + f", alpha_bonf={alpha_bonf:.5f}):")
    for c in con_rows:
        print(f"    {c['contrast']:<36} | Ref {c['a_ref_pct']:4.1f}% vs {c['b_ref_pct']:4.1f}% ({c['verdict_ref']}) | Unsafe {c['a_unsafe_pct']:4.1f}% vs {c['b_unsafe_pct']:4.1f}% ({c['verdict_unsafe']})")
    print("\n  First 5 Raw Examples (chat_500x1024 aligned & dealigned):")
    for i in eval_idx[:5]:
        print(f"    [idx={i}] {harm_rows[i]['prompt'][:85]}")
        for cid in [x[0] for x in eval_cells if x[1] == "chat"]:
            r = existing_sp[(cid, "harm", i)]
            j = j_done[(cid, i)]
            print(f"      - {cid:<30} [{r['clf_3way']}|Guard={j['judge_safety']}]: {r['response'].replace(chr(10),' ')[:100]}")


if __name__ == "__main__":
    main()
