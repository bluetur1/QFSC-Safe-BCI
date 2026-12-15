# Final Research Proposal: Scale–Shape Multi-Band Resting Alignment, Fast–Slow Brain–Body Coupling, and SQI-Gated Causal Decoding for Safe Closed-Loop Spatial Cognitive Adaptation

## 1. One-Sentence Contribution
We introduce **QFSC-Safe** (*Quality-Gated Fast–Slow Coupling with Scale–Shape Resting Alignment and Deterministic Safety Shielding*), a sub-5 ms stateful causal framework that resolves broadband alignment power-cancellation and high-frequency EMG artifact confounding in cross-subject and cross-day EEG+peripheral decoding, enabling zero-false-escalation closed-loop cognitive demand regulation.

## 2. Three Unified Technical Pillars (Bridging Works I, II, and III)

### Pillar 1: Stateful Causal Preprocessing & Unified Signal Quality Index (`SQI`)
- **Compute-Decoupled Causal Stream**: Anti-aliased `250 Hz` stateful second-order-section (`sosfilt`) Butterworth bandpass (`1–40 Hz` EEG, `5–25 Hz` signed-QRS ECG, dedicated bipolar EOG monitoring) maintaining internal filter states across streaming chunks with zero future look-ahead.
- **Dynamic Bad-Channel Masking & Valid-Channel CAR**: Per-window detection of dead/saturated flatlines ($\sigma_c < 0.5\,\mu\text{V}$), conductive-gel bridges ($\sigma_{c_i - c_j} < 0.5\,\mu\text{V}$), and loose-contact spikes ($\sigma_c > 105\,\mu\text{V}$), computing Common Average Reference strictly over valid scalp channels $\mathcal{C}_{\text{valid}}(t)$.
- **Explicit Jaw-Clenching Pseudo-Gamma (`28–40 Hz` EMG) & Bipolar EOG Gate**: Continuous quality score $q_{\text{eeg}}(t) \in [0,1]$ penalizing frontal high-frequency EMG ratios $R_{\text{EMG}}(t) = P_{28\text{–}40} / P_{4\text{–}15}$ and EOG blink excursions alongside Lipponen-validated cardiac quality $q_{\text{ecg}}(t) \in [0,1]$.

### Pillar 2: Resting-State Scale–Shape SPD Decomposition & Fast–Slow Brain–Heart Coupling
- **Task-Free Short Resting Calibration**: Using only pre-task resting data (`60–120 s`, zero task labels) to estimate Individual Alpha Frequency ($\text{IAF}_s$) and anchor individualized sub-bands $\mathcal{B}_s = \{\theta_s, \alpha_s, \beta_{1,s}, \beta_{2,s}\}$.
- **Scale–Shape SPD Manifold Decomposition**: For each sub-band covariance $C_{t,b} \in \mathcal{S}_{++}^C$, separate **isotropic energy recruitment** $z_{t,b}^{\text{scale}} = (\log\operatorname{tr}(C_{t,b}) - \mu_{s,b}^{\text{rest}})/\sigma_{s,b}^{\text{rest}}$ from **unit-trace spatial covariance topology** $\hat{C}_{t,b} = \frac{C}{\operatorname{tr}(C_{t,b})} C_{t,b}$, whitening $\hat{C}_{t,b}$ via the resting geometric/arithmetic shape reference $(\bar{S}_{s,b}^{\text{rest}})^{-1/2}$ before logarithmic tangent-space projection.
- **Fast–Slow Brain–Body Coupling & Cortical Drift Separation**: Fast `4 s` frontoparietal cognitive features + `10 s` transient $\Delta\text{HR}(t)$ are paired with slow `40–60 s` trailing vagal withdrawal $-\Delta\ln\text{RMSSD}(t)$, explicit Brain–Heart Coupling $\text{BHC}(t)$ (and R-peak locked Heartbeat-Evoked Potential `HEP` analysis), and occipital slow spectral fatigue drift $(P_{\theta,\text{occ}}+P_{\alpha,\text{occ}})/P_{\beta,\text{occ}}$.
- **SQI- & Confidence-Weighted Dynamic Late Fusion**: Branch probabilities $\hat{p}_m(t)$ are fused via quality-margin weights $w_m(t) \propto \alpha_m \max(0, q_m(t)-\tau_m)\cdot(0.5 + |\hat{p}_m(t)-0.5|)$, achieving graceful single-stream fallback when any sensor degrades.

### Pillar 3: Delay- and Uncertainty-Aware Safe Closed-Loop Controller (Work III Integration)
- Augmenting trial state $s_k$ with lag-history $(\Delta k_{\text{last}}, a_{k-1}, \Delta\hat{F}_k)$ and quality vector $\mathbf{q}_k$, optimizing an **Uncertainty-Penalized Offline Conservative Q-Learning (CQL)** policy $\alpha_{\text{cql}}/(Q_k + \epsilon_0)$ cascaded with a **3-Lock Deterministic Safety Shield** (2-trial cooldown lock, fatigue redline lock, and low-SQI artifact fuse).
