# QFSC-Safe: Scale–Shape Resting Alignment and Biophysical Signal-Quality-Gated Fast–Slow Coupling for Safe Closed-Loop Cognitive State Decoding

[![CVPR 2026 Format](https://img.shields.io/badge/Manuscript-CVPR%202026%20LaTeX-blue)](paper/main.pdf)
[![ARIS Workflow](https://img.shields.io/badge/Research%20Pipeline-ARIS%20Audited-0B6E4F)](NARRATIVE_REPORT.md)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-brightgreen)](requirements.txt)

Official implementation, reproducible benchmarks, compiled **CVPR 2026** manuscript ([`paper/main.pdf`](paper/main.pdf)), and complete **ARIS** (*Auto-Research-in-Sleep*) research audit trail for **QFSC-Safe** by **Fengxiang Zhang** (School of Artificial Intelligence, Beijing University of Posts and Telecommunications).

---

## Overview

**QFSC-Safe** addresses three coupled failure modes of calibration-free multimodal cognitive state decoding and neuroadaptive control in sustained spatial visual computing:

1. **Exact $SL^+(d)$ Scale–Shape Resting Alignment (`src/geometry_and_coupling.py`)**: Decomposes sub-band EEG spatial covariances on the orthogonal Riemannian product $\mathcal{S}_{++}^d = \mathbb{R}_{>0} \times SL^+(d)$, guaranteeing exact determinant-one closure ($|\log\det| \le 1.60\times 10^{-14}$ vs.\ $10.94$ unit-trace congruence drift) under task-free resting whitening.
2. **Biophysical SQI-Gated Fast–Slow Dirichlet Fusion (`src/preprocessing.py`, `src/models.py`)**: Combines causal stateful SOS filtering, physical bad-channel interpolation, fronto-temporal $24\text{--}40\text{ Hz}$ EMG/EOG quality indices, and Lipponen cardiac quality with source-cross-validated (`GroupKFold`) reliability priors inside a Dirichlet Subjective-Logic fusion head (automatically zeroing missing peripheral streams via $q_{\text{ecg}} \equiv 0$).
3. **Delay- & Uncertainty-Aware Safe Closed-Loop Control (`src/closed_loop.py`)**: Pairs Uncertainty-Penalized Offline Conservative Q-Learning (`CQL`) with a **3-Lock Deterministic Safety Shield** (2-trial cooldown, fatigue protection, low-SQI EMG escalation fuse).

---

## Headline Verified Results

All numbers below are generated directly from real public datasets and stored in [`results/`](results/):

| Milestone / Benchmark | Protocol & Scope | **QFSC-Safe (Ours)** | Best External Baseline | Paired Significance |
| :--- | :--- | :---: | :---: | :--- |
| **M1: PhysioNet EEGMAT** | Strictly unseen LOSO ($n{=}30$, 1:1 balanced 4 s) | **87.00% Acc** / **85.51% F1** / **0.9040 AUC** | `QMF` / `Trusted Dir.` (82.67% Acc) | $p_{\text{Holm}}=0.0072$, $d_z=0.68$ |
| **M1: Full Cohort** | Full LOSO ($N{=}36$, 1:1 balanced 4 s) | **85.28% Acc** / **0.9097 AUC** | `QMF` (81.67% Acc / 0.8744 AUC) | $p_{\text{Holm}}=0.019$ |
| **M2: BNCI2014-001** | Cross-Day ($\text{Day 1}\to\text{Day 2}$, $N{=}9$, zero Day-2 labels, $q_{\text{ecg}}\equiv 0$) | **70.49% Acc** / **0.9023 AUC** (30% Fault: **61.57%**) | `EA-ShallowConvNet` (67.71% / 60.65%) | $p_{\text{Holm}}\le 0.031$ vs. 5/7 baselines |
| **M4: 30% Broadband EMG** | Frozen clean-source models under 15–95 Hz EMG + real EOG | **86.00% Acc** / **0.902 AUC** | `QMF` / `Trusted Dir.` (80.67% Acc) | $+5.33\%$ Acc / $+0.045$ AUC |
| **M5: Trace-Driven Closed Loop** | Held-out trajectories ($n{=}18$, unknown $\tau\in\{1..5\}$) | **88.08% Flow**, **+23.9% NES**, **0.00% FalseEsc** | `v1 Rule + 3-Lock` (90.62% Flow, 0.234 NES) | $p_{\text{Holm}}\le 0.0276$ vs. Staircase / Instant / Yoked / DQN |
| **Streaming Latency & Closure** | 250 × 1 s-hop updates, 4-band full-upper $SL^+(11)$ (6-thread CPU) | **4.57 ms mean** / **5.90 ms P95** ($<0.6\%$ CPU) | $|\log\det|\le 1.60\times 10^{-14}$ | Zero scale-into-shape leakage |

---

## Repository Structure

```text
ARIS-EEG-SpatialDecoding/
├── paper/
│   ├── main.pdf                      # Compiled CVPR 2026 manuscript (10 pages, 5 vector figures)
│   ├── main.tex & sec/*.tex          # Full LaTeX source (CVPR 2026 author kit)
│   ├── main.bib                      # 50 DOI-verified BibTeX entries (0 hallucinated)
│   ├── figures/                      # Publication-grade vector PDF figures (Fig. 1–5)
│   └── *_AUDIT.{json,md}             # ARIS submission-gate audits (Experiment, Claim, Citation, Kill)
├── src/
│   ├── preprocessing.py              # Stateful causal SOS filtering, bad-ch interp, biophysical SQI
│   ├── geometry_and_coupling.py      # IAF, SL+(d) Scale-Shape Karcher alignment, CFA-regressed HEP/BHC
│   ├── models.py                     # QFSC-Safe, QMF, Trusted Dirichlet, EEGNet, ShallowConvNet, TCN
│   └── closed_loop.py                # Trace-driven M5 environment, Offline CQL/DQN, 3-Lock Shield
├── scripts/
│   ├── download_datasets.py          # Automatic downloader for PhysioNet EEGMAT & BNCI2014-001
│   ├── run_all_experiments.py        # Full M1–M5 benchmark & latency/geometry verification runner
│   └── generate_figures.py           # Vector PDF figure generator directly from results/*.json
├── results/                          # Raw verified JSON outputs for M1–M5 & latency/geometry check
├── idea-stage/                       # ARIS Stage 1 isolated 6-subject pilot & IDEA_REPORT.md
├── refine-logs/                      # ARIS FINAL_PROPOSAL.md & EXPERIMENT_PLAN.md
├── research-wiki/                    # 94 DOI-verified literature cards ingested during ARIS survey
├── PAPER_ACCEPTANCE_CONTRACT.md      # 14 verifiable submission assertions (A01–A14)
├── NARRATIVE_REPORT.md               # ARIS end-to-end research narrative
└── REVIEW_STATE.json                 # ARIS Round 1 -> Round 2 cold-context review state
```

---

## Quick Reproduction

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download public human benchmarks (~918 MB into data/)
python scripts/download_datasets.py

# 3. Reproduce all M1–M5 benchmarks, ablations, stress sweeps, and latency checks
python scripts/run_all_experiments.py

# 4. Regenerate all 5 vector PDF figures from results/*.json
python scripts/generate_figures.py

# 5. (Optional) Recompile CVPR 2026 PDF
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

---

## Citation & License

If you use this code or ARIS verification pipeline, please cite:

```bibtex
@misc{zhang2026qfscsafe,
  author = {Fengxiang Zhang},
  title  = {Scale--Shape Resting Alignment and Biophysical Signal-Quality-Gated Fast--Slow Coupling for Safe Closed-Loop Cognitive State Decoding},
  year   = {2026},
  howpublished = {\url{https://github.com/Bluetur1/QFSC-Safe-BCI}}
}
```
