# ARIS Paper Plan (`PAPER_PLAN.md`)

## Title
**Scale–Shape Resting Alignment and Biophysical Signal-Quality-Gated Fast–Slow Coupling for Safe Closed-Loop Cognitive State Decoding**

## Author & Target Venue
- **Author**: Fengxiang Zhang (`zhangfx21@126.com`), School of Artificial Intelligence, Beijing University of Posts and Telecommunications
- **Template**: Official CVPR 2026 (`\usepackage[pagenumbers]{cvpr}`, `ieeenat_fullname.bst`, 8-page main body + references + supplementary appendix)
- **Code Repository**: Public GitHub repository (`https://github.com/Bluetur1/QFSC-Safe-BCI`) linked directly below the abstract

## One-Sentence Contribution
We prove and empirically demonstrate that decomposing individualized sub-band EEG covariances onto the orthogonal Riemannian product $\mathcal{S}_{++}^d = \mathbb{R}_{>0} \times SL^+(d)$ prevents broadband resting-alignment power cancellation, while gating fast–slow brain–heart coupling via `< 5 ms` biophysical Signal Quality Indices (`SQI`) defeats broadband facial-EMG overconfidence in dynamic multimodal fusion and drives a 3-lock deterministic safety shield with `0.0%` artifact-induced false difficulty escalations.

## Claims–Evidence Matrix

| Claim ID | Manuscript Claim | Primary Evidence Artifact | Figure / Table |
| :---: | :--- | :--- | :--- |
| **C1** | Orthogonal product decomposition $\mathcal{S}_{++}^d = \mathbb{R}_{>0} \times SL^+(d)$ preserves determinant-one closure under unit-determinant resting congruence whitening ($|\log\det| \le 1.6\times 10^{-14}$), eliminating the scale-into-shape leakage (`10.94` trace drift) and power cancellation of broadband Euclidean Alignment. | `results/latency_and_geometry_check.json`, `results/m1_eegmat_results.json`, `results/m3_ablations.json` | Proposition 1, Fig. 2b, Table 1, Table 3 |
| **C2** | Combining task-free resting-IAF $SL^+(d)$ Scale–Shape alignment with fast (`4 s`) central + slow (`16 s`) cardiac vagal/HEP Brain–Heart Coupling outperforms classical, SPD manifold (`Resting-EA`, `SPD-DSBN`), and calibration-fair deep learning (`Resting-EA + EEGNet / ShallowConvNet / MSTCN-Attn`) baselines on strictly unseen subjects ($n=30$) and full cohort ($N=36$). | `results/m1_eegmat_results.json` | Fig. 2a, Table 1 |
| **C3** | On multi-day 4-class spatial decoding (`BNCI2014-001`, Day 1 Session T $\to$ Day 2 Session E, $N=9$, 2,592 Day-2 trials), task-free Day-2 resting calibration (`Runs 0–1`, zero Day-2 labels) with missing-modality auto-zeroing ($q_{\text{ecg}} \equiv 0$) and 3-ch bipolar EOG gating significantly boosts cross-day spatial accuracy while isolating an approximately orthogonal posterior time-on-task spectral drift across ~39-min sessions. | `results/m2_bnci_crossday_results.json` | Fig. 3a–b, Table 2 |
| **C4** | Logit/evidence-only dynamic multimodal fusion (`QMF`, `Trusted Dirichlet Evidential`) suffers severe out-of-distribution overconfidence under stream-level `15–95 Hz` broadband surface-EMG and channel-fault bursts, whereas biophysical `SQI × Confidence` (and `SQI-Dirichlet`) dynamic gating degrades gracefully across `0%–40%` test-time fault rates. | `results/m4_stress_curves.json`, `results/m3_ablations.json` | Fig. 4a–b, Table 3 |
| **C5** | In trace-driven closed-loop demand adaptation driven by held-out human trajectories across unknown misspecified physiological lags $\tau_{\text{slow}} \in \{1..5\}$, Uncertainty-Penalized Offline CQL improves Flow-Zone Residence and Neural Efficiency over Behavioral Staircases, Yoked Replay, and Standard Offline DQN, while the 3-Lock Deterministic Safety Shield reduces artifact-induced false escalations to `0.0%`. | `results/m5_closed_loop.json` | Fig. 5a–b, Table 4 |
| **C6** | The complete stateful `1 s`-hop streaming causal pipeline runs in `< 5 ms` per update (`3.09 ms` mean, `3.76 ms` P95, `4.21 ms` P99 on CPU). | `results/latency_and_geometry_check.json` | Fig. 1, Sec. 4.5 |

## Section Plan (8 Pages Main Body + References + Appendix)
1. **Abstract & Sec. 1 Introduction** (~1.3 pages): Human-centric spatial visual computing on non-wearable wide-FOV virtual-image displays (VID); three structural failure modes (broadband EA power cancellation, OOD facial-EMG blindness in dynamic multimodal fusion, lag/artifact instability in closed-loop adaptation); Hero Figure 1; 4 falsifiable contribution bullets.
2. **Sec. 2 Related Work** (~0.9 pages): Mixed block–event spatial paradigms & fast–slow brain–body coupling; Riemannian/Euclidean alignment on $\mathcal{S}_{++}^d$; quality-aware & evidential multimodal fusion (`QMF`, `Trusted Multi-View`, anti-modality-greedy); neuroadaptive closed-loop regulation & offline safe RL.
3. **Sec. 3 Methodology (`QFSC-Safe`)** (~2.3 pages):
   - *3.1 Stateful Causal Stream & Biophysical Signal Quality Index (`SQI`)* (bad-channel neighbor interpolation, valid-CAR, `24–40 Hz` fronto-temporal EMG & bipolar EOG gate, skewness-aligned QRS & Lipponen NN gate);
   - *3.2 Resting-IAF Orthogonal Scale–Shape Alignment on $\mathbb{R}_{>0} \times SL^+(d)$* (Proposition 1 & exact closure proof);
   - *3.3 Fast–Slow Brain–Heart Coupling (`BHC` + CFA-Regressed `HEP`) & Biophysical `SQI × Margin` / `SQI-Dirichlet` Fusion*;
   - *3.4 Lag- & Uncertainty-Augmented Offline CQL with 3-Lock Deterministic Safety Shield*.
4. **Sec. 4 Experiments** (~2.9 pages):
   - *4.1 Benchmarks, Anti-Leakage Protocol & Calibration Parity* (`EEGMAT` isolated pilot $n=6$, unseen $n=30$, full $N=36$; `BNCI2014-001` Day 1 $\to$ Day 2; zero window overlap; frozen clean-source models);
   - *4.2 Multimodal Workload Decoding (M1: Table 1, Fig. 2)*;
   - *4.3 Cross-Day 4-Class Spatial Transfer & 39-Min Drift Audit (M2: Table 2, Fig. 3)*;
   - *4.4 Component Ablations & Test-Time 0–40% Physical Fault Stress (M3–M4: Table 3, Fig. 4)*;
   - *4.5 Trace-Driven Safe Closed-Loop Adaptation & Streaming Latency (M5: Table 4, Fig. 5)*.
5. **Sec. 5 Limitations & Conclusion** (~0.6 pages): Honest scope boundaries (public electrophysiological benchmarks + trace-driven closed-loop plant rather than multi-week longitudinal clinical VID trial; respiration RSA covariate boundary when respiration is absent; computational footprint).
