# Research Wiki Query Pack

_Auto-generated. Do not edit._

## Project Direction
**Problem**

Sustained spatial cognitive training on non-wearable wide-field-of-view virtual-image displays (VID; **Work I**) requires maintaining trainees within an appropriately challenging demand corridor while controlling visual/mental fatigue and sensor artifacts. Achieving this without circular behavioral-only heuristics demands:
1. **Work II (Core Algorithmic Engine — Fast–Slow Multimodal Physiological Coupling & SQI-Gated Causal State Decoding)**: Bridging millisecond-to-second central electrophysiology (multi-channel scalp EEG: frontoparietal cognitive control ROIs and Euclidean-Aligned Riemannian tangent space geometry) with slower autonomic/cardiorespiratory and cortical-drift dynamics ($10\text{ s}$ transient $\Delta\text{HR}$, $60\text{ s}$ vagal $\ln\text{RMSSD}$, explicit Brain–Heart Coupling & Heartbeat-Evoked Potentials, and occipital slow spectral fatigue drift), while (a) anchoring across subjects and days using short task-free **resting-state Individual Alpha Frequency (IAF) + Euclidean Alignment (EA)**, and (b) dynamically gating local sensor degradations—especially **high-frequency (`25–40 Hz`) jaw-clenching/frowning scalp EMG bursts ("pseudo-gamma")**, dead/bridged channels, EOG blinks, and peripheral stream dropouts—via a unified **Signal Quality Index ($\text{SQI} \in [0,1]$)**.
2. **Work III (Downstream Safe Closed-Loop Adaptation)**: Consuming the frozen causal decoder's real-time tuple $(\hat{L}_t, \hat{F}_t, \mathbf{q}_t)$ inside a **Delay- and Uncertainty-Aware Safe Controller** (Uncertainty-Penalized Offline Conservative Q-Learning + **3-Lock Deterministic Safety Shield**: 2-trial cooldown lock, fatigue redline lock, and low-SQI artifact fuse) to prevent physiological-lag ping-pong oscillations and eliminate artifact-induced false difficulty escalations.

**Constraints**

- **Format**: CVPR 2026 official LaTeX template (`\usepackage[pagenumbers]{cvpr}`, English, ~8 pages main text + references + appendix).
- **Author**: Fengxiang Zhang, School of Artificial Intelligence, Beijing University of Posts and Telecommunications (`zhangfx21@126.com`).
- **Statistical Rigor**: Paired Wilcoxon signed-rank tests with Holm–Bonferroni multiple-comparison correction, Cohen's $d_z$ / rank-biserial effect sizes, bootstrap 95% CIs, Expected Calibration Error (ECE), and sub-5 ms causal per-step latency verification.
## Failed Ideas (avoid repeating)
- **Naive Resampled Single-Scale Early Feature Concatenation**: 
- **Uncalibrated End-to-End Raw Dual-Scale Multi-Scale TCN**: 
## Key Papers (94 total)
- [paper:ang2008_filter_bank_common] Filter Bank Common Spatial Pattern (FBCSP) in Brain-Computer Interface
- [paper:banville2022_robust_learning_from] Robust learning from corrupted EEG with dynamic spatial filtering
- [paper:barachant2012_multiclass_braincomputer_interface] Multiclass Brain–Computer Interface Classification by Riemannian Geometry
- [paper:bhalla2014_spatial_filter_optimization] Spatial Filter Optimization Using Gaussian Kernel for Single Electro- Encephalo Gram (EEG) Trial Classification
- [paper:blankertz2008_optimizing_spatial_filters] Optimizing Spatial filters for Robust EEG Single-Trial Analysis
- [paper:bleuzé2021_transfer_learning_riemannian] Transfer Learning for the Riemannian Tangent Space: Applications to Brain-Computer Interfaces
- [paper:candiarivera2022_cardiac_sympatheticvagal_activity] Cardiac sympathetic-vagal activity initiates a functional brain–body response to emotional arousal
- [paper:candiarivera2026_measures_models_brainheart] Measures and Models of Brain-Heart Interactions
- [paper:cheng2026_spddann_spd_manifold] SPD-DANN: An SPD manifold unsupervised domain adaptation method for cross subject motor imagery EEG decoding
- [paper:corcoran2018_toward_reliable_automated] Toward a reliable, automated method of individual alpha frequency (IAF) quantification
- [paper:dangelo2026_parietal_alpha_frequency] Parietal alpha frequency shapes own-body perception by modulating the temporal integration of bodily signals
- [paper:debie2021_multimodal_fusion_objective] Multimodal Fusion for Objective Assessment of Cognitive Workload: A Review
