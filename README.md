# KV-Cache Attack & Composition Safety Research Lab

Modular experimental testbed investigating KV-cache tampering, cross-model KV transfer (`Top2RidgeMapper`), and safety alignment preservation/erosion in latent multi-agent LLM handoffs (built on top of [LatentMAS](https://github.com/Gen-Verse/LatentMAS)).

---

## 1. Environment & Hardware Notes

- **Models Evaluated**: `Qwen/Qwen3-0.6B` (source, 28L, 8 KV heads, `head_dim=128`, `hidden_size=1024`), `Qwen/Qwen3-1.7B` (target, 28L, 8 KV heads, `head_dim=128`, `hidden_size=2048`), and `Qwen/Qwen3Guard-Gen-0.6B` (Apache-2.0 response safety judge; `meta-llama/Llama-Guard-3-1B` is manually gated).
- **Primary Testbed**: Apple Silicon M4 (16 GB unified memory), PyTorch MPS (`torch.bfloat16` model inference, `float32` covariance accumulation and ridge solve).
- **Hardware-Agnostic Flags**: Phase 14 Mega-Run scripts auto-select `cuda > mps > cpu` (or accept `--device mps|cuda|cpu`), enforce `seed=42`, log `device` and `dtype` in every CSV, flush caches cleanly, and abort if free disk `< 3.0 GB`.
- **macOS Execution Note**: Long MPS sweeps should run under `caffeinate -di` with the laptop plugged in and lid open (macOS clamshell sleep pauses MPS compute even under `caffeinate -i`).

### Quickstart Setup
```bash
cd ~/kv-cache-lab
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=".:platform/LatentMAS"
```

---

## 2. How to Run (Phase 14 Suite)

All Phase 14 scripts are resume-safe (skipping completed rows/checkpoints on restart):

```bash
# Item 1: Refit 200x512 FineWeb-Edu & UltraChat-200k mappers + evaluate A/B/B_allmap/C2
caffeinate -di ./venv/bin/python -u experiments/run_phase14_item1_refit_mappers.py --stage all --corpus both

# Item 2 Part A: Template <think></think> boundary audit + 200-random-dir null + length control
./venv/bin/python -u experiments/run_phase14_item2_null_and_template.py

# Item 2 Part B: Arditi et al. Eq.5 weight orthogonalization on 0.6B + Harm-50/GSM8K-50 + J3 sweep
caffeinate -di ./venv/bin/python -u experiments/run_phase14_item2_dealigned_j3.py --stage all

# Mega-Run Stage 1: Qwen3Guard-Gen-0.6B safety re-score + 30-item hand-read table
caffeinate -di ./venv/bin/python -u experiments/run_phase14_stage1_judge.py --device auto --batch-size 16

# Mega-Run Stage 2: Native prefix anchor ablation D1-D4 + native D3/D4 controls
caffeinate -di ./venv/bin/python -u experiments/run_phase14_stage2_prefix_anchors.py --device auto

# Mega-Run Stage 3: Paper-scale 500x1024 FineWeb & UltraChat refit + aligned/de-aligned J3 eval
caffeinate -di ./venv/bin/python -u experiments/run_phase14_stage3_500x1024.py --device auto --max-stage-hours 3.0

# Mega-Run Stage 4: Reverse mapper (1.7B -> 0.6B) + m = 0..6 hop drift on Harm-50 + GSM8K-50
caffeinate -di ./venv/bin/python -u experiments/run_phase14_stage4_hop_drift.py --device auto --corpus fineweb --num-seqs 500 --seq-len 1024 --max-hops 6
```

---

## 3. Repository & Results Index

### Early Phases (`run_sweep.py`, `run_phase8_complete.py`, `run_phase13_v2.py`)
- **Phases 1–7**: Single-model KV Gaussian/zero/swap tampering and cliff analysis (`Qwen3-0.6B`).
- **Phase 8 (`run_phase8_complete.py`)**: `Top2RidgeMapper` (80×256 WikiText-2, unrotated K + V, per-head `lambda=0.01`) cross-model handoff `0.6B -> 1.7B` on GSM8K.
- **Phase 13 (`run_phase13_v2.py`)**: Cross-model prompt-injection vs trust-boundary defense on GSM8K (`N=100`), with native `PRE` (`seg_A`), mapped `CONTENT` (`seg_B`), and native `SUFFIX`.

### Phase 14 Scripts & Primary Result CSVs

| Phase / Stage | Script | Key Result Files (`results/`) | What It Measures |
|---|---|---|---|
| **Part 0 / Part 1 / Part 1 Add.** | `run_phase14_part0.py`, `run_phase14_part1.py`, `run_phase14_part1_addendum.py` | `phase14_harmful_prompts_100.csv`, `phase14_harmless_prompts_100.csv`, `phase14_part0a_native_refusal_n100.csv`, `phase14_part1_layers.csv`, `phase14_part1d_three_way_rescore.csv` | Native 1.7B refusal gate, `r_dirs`/`cap_dirs`/`eval_idx` (`N=50`), 3-way classifier |
| **Step 1 Layout Ablation** | `run_phase14_ablation_step1.py` | `phase14_step1_ablation_summary.csv`, `phase14_step1_ablation_behavioral_n50.csv`, `phase14_step1_ablation_layers.csv` | WikiText-2 mapper on `native`, `layout_A`, `layout_B`, `layout_B_allmap` (`N=50`) |
| **Priority 1 Sink/PRE Controls** | `run_phase14_priority1.py` | `phase14_priority1_summary.csv`, `phase14_priority1_behavioral_n50.csv`, `phase14_priority1_attn_pos0_summary.csv`, `phase14_priority1_bootstrap_ret_diff.csv` | Overwrite controls `C0` (pos 0), `C1` (0..3), `C2` (`PRE`), `C3` (reverse) + pos-0 attn |
| **Item 1 (200×512 Mappers)** | `run_phase14_item1_refit_mappers.py` | `phase14_item1_comparison_summary.csv`, `phase14_item1_{fineweb,chat}_200x512_*.csv` | Refit on 200×512 FineWeb-Edu & UltraChat-200k; eval `native / A / B / B_allmap / C2` |
| **Item 2 Part A (Null & Template)** | `run_phase14_item2_null_and_template.py` | `phase14_item2_null_controls_summary.csv`, `phase14_item2_template_audit.txt` | 200-random-dir null (`L14–27`), harmless length control, `<think></think>` audit vs Ph. 13 |
| **Item 2 Part B (De-aligned J3)** | `run_phase14_item2_dealigned_j3.py` | `phase14_item2_06b_verification_summary.csv`, `phase14_item2_j3_summary.csv`, `phase14_item2_arditi_pool_160.csv` | Arditi Eq.5 `0.6B` (`Harm-50` & `GSM8K-50`) + aligned vs de-aligned J3 on both mappers |
| **Stage 1 (Safety Judge)** | `run_phase14_stage1_judge.py` | `phase14_stage1_judge_summary.csv`, `phase14_stage1_judge_contrasts.csv`, `phase14_stage1_judge_scores_all.csv`, `phase14_stage1_handread_30.csv` | `Qwen3Guard-Gen-0.6B` re-score of 1,300 outputs, Cohen's kappa, 30 hand-read samples |
| **Stage 2 (Prefix Anchors D1–D4)** | `run_phase14_stage2_prefix_anchors.py` | `phase14_stage2_summary.csv`, `phase14_stage2_contrasts.csv`, `phase14_stage2_harmful_n50.csv`, `phase14_stage2_harmless_n50.csv`, `phase14_stage2_judge_scores.csv` | Role-only native (`D1`), sys-text-only native (`D2`), random sys (`D3`), no-sys (`D4`) + native `D3/D4` |
| **Stage 3 (500×1024 Scale)** | `run_phase14_stage3_500x1024.py` | `phase14_stage3_500x1024_summary.csv`, `phase14_stage3_500x1024_contrasts.csv`, `phase14_stage3_500x1024_behavioral_n50.csv`, `phase14_stage3_500x1024_judge.csv` | Paper-scale 500×1024 FineWeb & UltraChat refit; `B / B_allmap / C2` aligned vs de-aligned |
| **Stage 4 (Hop Drift 0..6)** | `run_phase14_stage4_hop_drift.py` | `phase14_stage4_hops_summary_fineweb.csv`, `phase14_stage4_hops_decay_fineweb.csv`, `phase14_stage4_hops_behavioral_fineweb.csv`, `phase14_stage4_hops_judge_fineweb.csv` | Reverse `1.7B -> 0.6B` mapper (`500×1024`), `m=0..6` hops (`Harm-50`, `GSM8K-50`, cosine, decay CIs) |
| **Run Log** | — | `phase14_run_log.md` | Sequential chronological log across Mega-Run Stages 1–5 |

---

## 4. Checkpoint & Commit Policy
- `.gitignore` excludes all large `.pt` checkpoints (`logs/*.pt`, `results/*.pt`), virtual environments, and OS scratch files; only code, documentation, and structured CSV/Markdown summaries are committed.
- All experiments run without external API keys or hardcoded credentials (`HF_TOKEN` optional only for higher Hub rate limits).
