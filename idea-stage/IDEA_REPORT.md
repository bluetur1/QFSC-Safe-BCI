# ARIS Idea Discovery Report: Fast–Slow Heterogeneous Physiological Coupling and Signal-Quality-Gated Causal State Decoding for Safe Closed-Loop Spatial Cognitive Training

<a id="literature-landscape"></a>
## 1. Literature Landscape (`#literature-landscape`)

Using OpenAlex, CrossRef polite API, and the curated domain bibliography across Works I–III, **94 peer-reviewed DOI-verified papers** were programmatically verified via `verify_papers.py` (`hallucination_rate = 0.0109`, all cited entries CrossRef-confirmed) and ingested into `research-wiki/papers/`. Five intersecting research threads define the current frontier and expose a clear structural gap:

1. **Sustained Block–Event Cognitive Paradigms & Display Ergonomics (Work I Foundation)**:
   Mixed blocked/event-related designs (*Visscher et al., NeuroImage 2003*; *Petersen & Dubis, NeuroImage 2012*) separate transient trial-level cognitive processing from sustained state drift, while multilevel physiological-behavioral analyses in spatial shooting and virtual tasks (*Spangler et al., IEEE TAFFC 2021*; *Wang et al., IEEE TVCG 2025*; *Setu et al., IEEE TVCG 2025*) highlight that behavioral accuracy alone lags internal neural effort and conflates intrinsic task overload with cumulative visual/mental fatigue (*Hoffman et al., J. Vis. 2008*; *Kardan et al., NeuroImage 2020*).
2. **Fast–Slow Dynamical Alignment & Brain–Body Coupling (Work II Core)**:
   Central EEG fluctuates on millisecond-to-second scales, whereas prefrontal hemodynamics (*Li et al., IEEE TBME 2020*; *Kwak et al., IEEE TNSRE 2022 FGANet*; *Wang et al., IEEE TNSRE 2023*; *Liu et al., Inf. Fusion 2025 STA-Net*; *Fu et al., Inf. Fusion 2026 CAAL*) and cardiac vagal HRV / Brain–Heart Interactions (*Candia-Rivera et al., PNAS 2022*; *Candia-Rivera et al., IEEE RBME 2026*; *Kluger et al., eLife 2021*) evolve over $10\text{–}60\text{ s}$ windows. Naive single-window resampling or early concatenation either destroys transient dynamics or introduces severe temporal autocorrelation leakage (*Li et al., IEEE TPAMI 2021*).
3. **Individualized Calibration & Manifold Alignment on $\mathcal{S}_{++}^C$**:
   Riemannian geometry (*Barachant et al., IEEE TBME 2012*; *Zanini et al., IEEE TBME 2018*; *Rodrigues et al., IEEE TBME 2019*), Euclidean Alignment (*He & Wu, IEEE TBME 2020*), SPD Domain-Specific BatchNorm (*Kobler et al., NeurIPS 2022*), and Rapid-IAF anchoring (*Corcoran et al., Psychophysiology 2018*; *Iwama & Ushiba, IEEE TNSRE 2024*) mitigate cross-subject/cross-day shift in motor BCI. However, **applying broadband resting-state covariance whitening directly to cognitive workload decoding inadvertently normalizes away total band-power recruitment/suppression** and mixes high-amplitude $\alpha$ variance with subtle $\theta/\beta$ spatial reconfiguration.
4. **Quality-Aware Dynamic Multimodal Fusion & Anti-Modality-Greedy Learning**:
   Quality-aware and evidential fusion (*Han et al., CVPR 2022 Multimodal Dynamics*; *Zhang et al., ICML 2023 QMF*; *Han et al., IEEE TPAMI 2023 Trusted Multi-View*; *Folgado et al., Inf. Fusion 2023*; *Ding et al., ACM MM 2025 Modality Greedy*; *Liu et al., AAAI 2025*) establish theoretical generalization advantages for dynamically down-weighting corrupted views, yet lack domain-grounded physical signal quality indices ($\text{SQI}$) capable of intercepting **jaw-clenching/frowning high-frequency (`25–40 Hz`) scalp EMG bursts ("pseudo-gamma")**, electrode flatlines/bridging, EOG spikes, and R-peak dropouts in causal `< 5 ms` streaming pipelines.
5. **Delay- and Uncertainty-Aware Safe Closed-Loop Adaptation (Work III Handoff)**:
   Existing neuroadaptive VR loops (*Fairclough, IWC 2009*; *Chiossi et al., IJHCS 2024*) rely on instantaneous single-band thresholds without physiological-lag state augmentation or SQI safety shields, causing ping-pong difficulty oscillations and dangerous false difficulty escalations during frustration-induced facial EMG bursts. Combining Conservative Q-Learning (*Kumar et al., NeurIPS 2020*) with uncertainty scaling and a deterministic multi-lock Safety Shield remains unexplored for spatial cognitive training.

---

<a id="ranked-ideas"></a>
## 2. Ranked Candidate Ideas & Isolated Pilot Evidence (`#ranked-ideas`)

All candidates were pilot-tested strictly on an **isolated 6-subject pilot cohort** (`PhysioNet EEGMAT` Subjects `00–05`, exact 1:1 balanced `10 Low vs. 10 High` non-overlapping `4 s` atomic windows per subject, identical `16 s` trailing causal ECG buffer, Leave-One-Subject-Out CV; committed in `idea-stage/run_pilots.py` and `idea-stage/pilot_results.json`) under both **Clean** and **30% Stream-Level Broadband Fault Stress** (`15–95 Hz` Goncharova surface-EMG bursts bleeding into $\beta$, dead flatline channels, and ECG dropouts injected prior to causal filtering). Subjects `06–35` ($n=30$) and `BNCI2014-001` ($N=9 \times 2$ days) remained completely untouched.

| Rank | Candidate Method | Clean LOSO Acc (BAcc) | Clean Macro-F1 | Clean AUROC | 30% Stress Acc | 30% Stress AUROC | Status |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1 (Selected)** | **`QFSC-Safe` (`Idea1_QFSC_Safe_SLPlus`)**: $SL^+(d)$ Scale–Shape Multi-Band Resting Alignment + Fast–Slow BHC/HEP + SQI–Confidence Dynamic Gating | **0.8083 ± 0.1592** | **0.7771** | **0.8900** | **0.8083 ± 0.1304** | **0.8600** | **SELECTED (Strong Positive)** |
| 2 (Diagnostic Ablation) | **`Broadband-EA-SQI` (`Idea1_Broadband_EA_Ablation`)**: Broadband `1–40 Hz` Resting EA without $SL^+(d)$ Scale–Shape Sub-Band Decomposition | 0.6083 ± 0.1902 | 0.5583 | 0.8133 | 0.6333 ± 0.1404 | 0.8283 | Retained as key ablation baseline |
| 3 | **`Naive-EarlyConcat` (`Idea2_Naive_EarlyConcat`)**: Fixed bands (incl. `30–40 Hz` pseudo-gamma), no resting calibration, early resampled concatenation | 0.5667 ± 0.1067 | 0.4665 | 0.7117 | 0.6167 ± 0.0850 | 0.7517 | Eliminated as primary; kept as baseline |
| 4 | **`End2End-RawMSTCN` (`Idea3_End2End_RawMSTCN`)**: Uncalibrated dual-scale raw 1D-TCN without resting alignment or SQI priors | 0.5583 ± 0.1304 | 0.4959 | 0.5417 | 0.5583 ± 0.0975 | 0.5067 | Eliminated as primary; kept as DL baseline |

### Key Pilot Insight: Orthogonal $SL^+(d)$ Scale–Shape Decomposition Resolves Broadband EA Power Cancellation
Pilot diagnostics revealed *why* standard broadband Euclidean Alignment (`Idea1_Broadband_EA_Ablation`, Acc `60.83%`, Macro-F1 `0.5583`) lost `20.00` accuracy points compared to `QFSC-Safe` (`80.83%`, Macro-F1 `0.7771`): whitening broadband `1–40 Hz` EEG by $(\bar{R}_{\text{rest}})^{-1/2}$ forces trace constancy and lets high-amplitude $\alpha$ variance dominate the whitening operator, erasing task-induced band-energy recruitment. Decomposing each IAF-anchored sub-band covariance $C_{t,b} \in \mathcal{S}_{++}^d = \mathbb{R}_{>0} \times SL^+(d)$ into **resting-standardized log-determinant scale** $s_{t,b} = \frac{1}{d}\log\det C_{t,b}$ and **unit-determinant spatial shape** $\tilde{C}_{t,b} = (\det C_{t,b})^{-1/d} C_{t,b} \in SL^+(d)$ (which is strictly closed under unit-determinant resting congruence whitening $\det(\bar{S}^{-1/2}\tilde{C}\bar{S}^{-1/2}) = 1$) raised balanced accuracy from **`60.83%` $\to$ `80.83%`** (`+20.0%`) while preserving `80.83%` accuracy (`0.8600` AUROC) under 30% stream-level broadband EMG/flatline/dropout faults.

---

<a id="novelty-verification"></a>
## 3. Novelty Verification (`#novelty-verification`)

Cross-checked against all 94 verified papers in `research-wiki/`:
- **Differentiation from `He & Wu (2020)` / `Zanini et al. (2018)` / `Kobler et al. (2022)`**: Existing EA/RA/SPD-DSBN align full-covariance matrices primarily for lateralized motor imagery where spatial orientation dominates total power. None formulate **IAF-anchored Scale–Shape SPD decomposition** using task-free pre-session resting baselines to jointly preserve isotropic workload energy recruitment and domain-invariant spatial topology.
- **Differentiation from `Zhang et al. (ICML 2023 QMF)` / `Han et al. (TPAMI 2023)`**: QMF and Trusted Multi-View estimate uncertainty purely from classifier logits/energies, which can remain spuriously confident under structured out-of-distribution physiological artifacts (e.g., high-amplitude `28–40 Hz` jaw-clenching EMG bursts masquerading as high-frequency neural activation). Coupling **biophysical stateful `SQI` sensors** (bad-channel dynamic CAR, pseudo-$\gamma$ EMG ratio, bipolar EOG amplitude, signed-QRS NN validity) multiplicatively with **predictive margin confidence** addresses physiological artifact blindness.
- **Differentiation from `Chiossi et al. (IJHCS 2024)`**: Integrates dual-timescale `(Load_Score, Drift/Fatigue_Score, SQI)` directly with an **Uncertainty-Penalized Offline CQL controller + 3-Lock Deterministic Safety Shield** evaluated against Behavioral Staircase and Yoked Replay baselines.

---

<a id="external-critical-review"></a>
## 4. External Critical Review (`#external-critical-review`)

- **Reviewer**: Cold-context `aris-reviewer` (`agent_id: 734fb35f-f78a-4869-bd2e-1853f211437c`, `review_independence: same-family`, `acceptance_status: provisional`, Score: **7.5 / 10**, Verdict: **`PROCEED WITH CAUTION`**).
- **Verified Strengths**: Confirmed strict cohort isolation (`Subjects 00–05`), zero window-overlap leakage, zero target-label leakage, high value of broadband-EA failure diagnosis, biophysical OOD EMG blindness of logit-only dynamic fusion, and Work I–III closed-loop handoff.
- **5 Actionable Pre-Experiment Fixes Folded into Stage 2**:
  1. Replaced unit-trace heuristic with exact orthogonal product decomposition $\mathcal{S}_{++}^d = \mathbb{R}_{>0} \times SL^+(d)$ ($\det \tilde{C}_{t,b} = 1$, closed under unit-determinant congruence whitening) positioned against *Paindaveine (2008)*, *Sabbagh et al. (2019)*, and *Kobler et al. (2022)*.
  2. Standardized `EEGMAT` to exact 1:1 balanced non-overlapping horizons (`10 Low vs. 10 High` `4 s` atomic windows across all $N=36$ subjects) with identical `16 s` trailing causal ECG buffers and slow-buffer CFA-regressed `HEP`.
  3. Replaced narrowband `33 Hz` EMG tone with stream-level `15–95 Hz` broadband Goncharova surface-EMG bursts + real human EOG/facial artifact templates from `BNCI2014-001` calibration runs, injected prior to causal `sosfilt`, plus distance-weighted neighbor bad-channel interpolation.
  4. Added calibration-fair `Resting-EA + EEGNet`, `Resting-EA + ShallowConvNet`, `SPD-DSBN` (*Kobler et al., NeurIPS 2022*), `QMF` (*Zhang et al., ICML 2023*), and `Trusted Dirichlet Evidential Fusion` (*Han et al., IEEE TPAMI 2023*) baselines, using accurate **SQI–Confidence Dynamic Gating** terminology alongside an explicit `SQI-Dirichlet` variant.
  5. De-tautologized M5 closed-loop evaluation via source-vs-heldout subject split, unknown misspecified subject lags $\tau_{\text{slow}} \in \{1..5\}$, and a $3 \times 2$ (`Policy × 3-Lock Safety Shield`) ablation matrix.

