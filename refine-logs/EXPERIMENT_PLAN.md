# Experiment Plan (`refine-logs/EXPERIMENT_PLAN.md`)

## Evaluation Integrity Declaration
- **Primary Decoding Benchmarks (M1–M4)**: `real_gt` on two public human electrophysiological datasets (`PhysioNet EEGMAT`, $N=36$; `BNCI2014-001` / BCI Competition IV-2a, $N=9 \times 2$ separate days = 18 sessions).
- **Closed-Loop Controller Benchmark (M5)**: Explicitly labeled `trace_driven_closed_loop_simulation` (driven by real held-out human decoded `(Load_Score, Fatigue_Drift, SQI)` trajectories and empirically calibrated delay/noise dynamics, never misrepresented as a multi-week clinical RCT).
- **Anti-Leakage Red Lines**:
  1. Zero overlapping-window random splits (`Li et al., IEEE TPAMI 2021`): non-overlapping `4 s` atomic windows partitioned strictly by **Subject (`LOSO-CV`)**, **Contiguous Temporal Block (`Within-Subject Block-CV`)**, or **Independent Recording Day (`Day 1 Session T -> Day 2 Session E`)**.
  2. Pilot-cohort isolation: `EEGMAT` Subjects `00–05` ($n=6$) were used for Stage 1 ideation; we report **both** the strictly unseen held-out cohort (`Subjects 06–35`, $n=30$) **and** full-cohort (`Subjects 00–35`, $N=36$) results side-by-side.
  3. Target calibration uses **exclusively pre-task resting-state segments** (`first 60 s` of `_1.edf` in `EEGMAT`; `Runs 0–1` Eyes-Open/Eyes-Closed pre-task resting baseline on Day 2 in `BNCI2014-001`), with **zero target task labels**.

## Milestones & Baselines

### Milestone 1 (M1): Multimodal Fast–Slow Cognitive Workload Decoding on `PhysioNet EEGMAT` ($n=30$ Unseen + $N=36$ Full)
- **Protocols**: (a) Cross-Subject `LOSO-CV`; (b) Within-Subject Contiguous `Block-CV`.
- **Compared Methods (8 models across 3 Tiers)**:
  - *Tier 1 (Single-Scale & Classical)*: `Single-Ch Fz` (no redundancy), `Fixed-Band CSP+LDA`, `Broadband EA + TSLR` (*He & Wu 2020*), `Riemannian MDM` (*Barachant 2012*).
  - *Tier 2 (Deep Learning Baselines)*: `EEGNet` (*Lawhern 2018*), `ShallowConvNet` (*Schirrmeister 2017*), `Multi-Scale TCN-Attention`.
  - *Tier 3 (Multimodal Fusion)*: `Naive Early Concat (EEG+ECG)`, `Static Equal-Weight Late Fusion`, and **`QFSC-Safe` (Ours: Scale–Shape Resting-Riemannian + Fast–Slow Brain–Heart Coupling + SQI-Evidential Gating)**.
- **Metrics**: Accuracy, Macro-F1, AUROC, Expected Calibration Error (ECE), paired Wilcoxon signed-rank $p$-values (Holm–Bonferroni corrected), and per-step causal latency (ms).

### Milestone 2 (M2): Cross-Day Spatial Decoding & Time-on-Task Drift Tracking on `BNCI2014-001` ($N=9 \times 2$ Days, 22-ch EEG + 3-ch Bipolar EOG)
- **Protocol**: Train & freeze strictly on **Day 1 (`Session T`, Runs 3–8)**; evaluate blind on **Day 2 (`Session E`, Runs 3–8, 288 4-class spatial trials across ~39 min continuous exposure)** using **only Day 2 Runs 0–1 pre-task Eyes-Open/Eyes-Closed resting baseline** for IAF + Scale–Shape Resting Alignment + dedicated 3-ch bipolar EOG/EMG SQI gating.
- **Compared Methods**: `Uncalibrated CSP`, `FBCSP` (*Ang 2008*), `Uncalibrated TSLR`, `Resting-EA TSLR`, `EEGNet`, `ShallowConvNet`, and **`QFSC-Safe` (Ours: Resting-IAF + Scale–Shape Multi-Band Alignment + EOG/EMG SQI Gating)**.
- **Time-on-Task Drift Audit**: Quantify occipital $(\theta+\alpha)/\beta$ slow fatigue drift across the 6 sequential ~6.5-min task runs (`Run 3 -> Run 8`) on both days and test orthogonality against trial-level spatial decoding logits.

### Milestone 3 (M3): Systematic Component Ablation Matrix
1. Broadband EA vs. **Scale–Shape Multi-Band SPD Decomposition**;
2. Fast-only EEG vs. Slow-only Cardiac vs. Uncoupled Fast+Slow vs. **Explicit Brain–Heart Coupling (`BHC` + `HEP`)**;
3. No Resting Calibration vs. Fixed-Band Z-Score vs. **IAF + Resting Scale–Shape Alignment**;
4. Single-Channel `Fz` vs. **Multi-Channel Dynamic Valid-CAR + 3 Functional ROIs**;
5. Early Concatenation vs. Static Late Fusion vs. Physical-SQI-Only vs. **SQI $\times$ Margin Dynamic Gating**.

### Milestone 4 (M4): Physical Sensor Degradation & Pseudo-Gamma EMG Stress Test ($0\%, 10\%, 20\%, 30\%, 40\%$ Fault Rates)
- Inject three realistic fault modes independently and jointly on held-out test streams: (a) `28–40 Hz` frontal jaw-clenching/frowning EMG bursts; (b) 1–3 channel dead flatlines / conductive bridges; (c) peripheral ECG/EOG packet dropouts. Track AUROC / Macro-F1 retention curves and pseudo-gamma false-overload rates.

### Milestone 5 (M5): Trace-Driven Safe Closed-Loop Adaptation Evaluation (Work III Handoff)
- Drive a `5×5` Spatial $\times$ Temporal cognitive training environment with real held-out human `(Load_Score, Fatigue_Drift, SQI)` trajectories + physiological lag ($\tau_{\text{slow}}$) and 20% EMG burst episodes across 5 controllers:
  1. `Behavioral-Only Staircase` (Work I baseline rule),
  2. `Unshielded Instant Neural Threshold` (*Chiossi-style* single-band adaptation),
  3. `Yoked Trajectory Replay` (Work III Condition C),
  4. `v1 Deterministic 2-Trial Debounced Neuro-Behavioral Rule` (Work III v1),
  5. **`v2 Uncertainty-Penalized Offline CQL + 3-Lock Deterministic Safety Shield` (Work III v2)**.
- **Metrics**: Optimal Challenge (Flow) Zone Residence (%), Neural Efficiency Score ($\text{NES}$), Ping-Pong Oscillation Rate (%), and **Artifact-Induced False Escalation Rate (%)**.
