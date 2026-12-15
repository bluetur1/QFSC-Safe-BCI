"""
Riemannian Orthogonal Scale-Shape Product Decomposition on S++^d = R+ x SL+(d),
Resting-State IAF Sub-Band Anchoring, and Fast-Slow Brain-Heart / Drift Coupling.
"""
import numpy as np
from scipy import signal
from scipy.linalg import fractional_matrix_power, eigh


def spd_cov(X, shrink=0.12):
    """Ledoit-Wolf / OAS-style trace-regularized SPD spatial covariance estimator."""
    C = (X @ X.T) / max(X.shape[1] - 1, 1)
    C = 0.5 * (C + C.T)
    tr = float(np.trace(C)) / C.shape[0]
    return (1.0 - shrink) * C + shrink * max(tr, 1e-8) * np.eye(C.shape[0])


def sl_plus_decompose(C):
    """
    Exact Riemannian orthogonal product decomposition on S++^d = R_{>0} x SL+(d):
      - Isotropic log-volume scale: s = (1/d) log det(C) in R
      - Unit-determinant spatial shape: S = det(C)^(-1/d) * C in SL+(d), det(S) == 1.
    Under congruence whitening S_tilde = S_ref^(-1/2) S S_ref^(-1/2) with det(S_ref) == 1,
    det(S_tilde) == 1 is strictly preserved (tr(log(S_tilde)) == 0).
    """
    vals, vecs = eigh(0.5 * (C + C.T))
    vals = np.clip(vals, 1e-8, None)
    log_scale = float(np.mean(np.log(vals)))
    shape_vals = vals * np.exp(-log_scale)
    S = (vecs * shape_vals) @ vecs.T
    return log_scale, 0.5 * (S + S.T)


def sl_plus_karcher_mean(shapes, max_iter=12, tol=1e-6):
    """Riemannian Karcher geometric mean projected strictly onto SL+(d) (det == 1)."""
    _, G = sl_plus_decompose(np.mean(shapes, axis=0))
    for _ in range(max_iter):
        vals_g, vecs_g = eigh(G)
        vals_g = np.clip(vals_g, 1e-8, None)
        G_inv_sqrt = (vecs_g * (vals_g ** -0.5)) @ vecs_g.T
        G_sqrt = (vecs_g * (vals_g ** 0.5)) @ vecs_g.T

        tangent_sum = np.zeros_like(G)
        for S in shapes:
            M = G_inv_sqrt @ S @ G_inv_sqrt
            vm, um = eigh(0.5 * (M + M.T))
            log_M = (um * np.log(np.clip(vm, 1e-8, None))) @ um.T
            # Enforce traceless tangent vector in sl_sym(d)
            log_M -= (np.trace(log_M) / G.shape[0]) * np.eye(G.shape[0])
            tangent_sum += log_M
        delta = tangent_sum / len(shapes)
        norm_d = np.linalg.norm(delta, ord="fro")
        vd, ud = eigh(0.5 * (delta + delta.T))
        exp_d = (ud * np.exp(vd)) @ ud.T
        _, G = sl_plus_decompose(G_sqrt @ exp_d @ G_sqrt)
        if norm_d < tol:
            break
    vals_g, vecs_g = eigh(G)
    G_inv_sqrt = (vecs_g * (np.clip(vals_g, 1e-8, None) ** -0.5)) @ vecs_g.T
    return G, G_inv_sqrt


def spd_log_vech(S_aligned, full_upper=True):
    """Logarithmic map at Identity I_d -> symmetric tangent vector."""
    vals, vecs = eigh(0.5 * (S_aligned + S_aligned.T))
    log_vals = np.log(np.clip(vals, 1e-7, None))
    L = (vecs * log_vals) @ vecs.T
    if not full_upper:
        return np.diag(L).copy()
    idx = np.triu_indices(L.shape[0])
    v = L[idx].copy()
    off = idx[0] != idx[1]
    v[off] *= np.sqrt(2.0)
    return v


def estimate_resting_iaf(eeg_cal, occ_par_idx, fs=250.0):
    """Estimate Individual Alpha Frequency (IAF) from resting occipito-parietal Welch PSD in [7.5, 13.5] Hz."""
    f, psd = signal.welch(eeg_cal[occ_par_idx], fs=fs, nperseg=min(int(2 * fs), eeg_cal.shape[1]), axis=1)
    mean_psd = psd.mean(axis=0)
    mask = (f >= 7.5) & (f <= 13.5)
    iaf = float(f[mask][np.argmax(mean_psd[mask])])
    return float(np.clip(iaf, 8.5, 12.5))


def get_iaf_subbands(iaf):
    """Individualized 4-band filter bank strictly below >28 Hz jaw-EMG contamination zone."""
    return [
        (max(3.5, iaf - 6.0), iaf - 2.0),   # Individualized Theta
        (iaf - 2.0, iaf + 2.0),              # Individualized Alpha
        (iaf + 2.0, 20.0),                   # Low-Beta (Beta-1)
        (20.0, 27.5),                        # High-Beta (Beta-2)
    ]


def compute_slow_hep_and_bhc(eeg_slow_fz_cz, ecg_slow_500, r_peaks_500, z_frontal_theta,
                             z_hr, d_rmssd, q_ecg, fs_eeg=250.0):
    """
    Compute slow-buffer Heartbeat-Evoked Potential (HEP, [+200ms, +500ms] post-R-peak with
    linear cardiac-field-artifact regression) and Brain-Heart Coupling (BHC) index.
    """
    if q_ecg < 0.45 or len(r_peaks_500) < 5:
        return 0.0, 0.0
    ecg_250 = ecg_slow_500[::2]
    n_min = min(eeg_slow_fz_cz.shape[1], len(ecg_250))
    eeg_seg = eeg_slow_fz_cz[:, -n_min:]
    ecg_seg = ecg_250[-n_min:]
    # Regress out direct volume-conducted Cardiac Field Artifact (CFA)
    beta_cfa = (eeg_seg @ ecg_seg) / (float(np.dot(ecg_seg, ecg_seg)) + 1e-8)
    eeg_cfa_clean = eeg_seg - beta_cfa[:, None] * ecg_seg[None, :]

    off_200 = int(0.20 * fs_eeg)
    off_500 = int(0.50 * fs_eeg)
    epochs = []
    for pk in r_peaks_500:
        pk250 = pk // 2
        if 0 <= pk250 and (pk250 + off_500) <= n_min:
            epochs.append(float(eeg_cfa_clean[:, pk250 + off_200:pk250 + off_500].mean()))
    hep_amp = float(np.clip(np.mean(epochs) / 5.0, -3.0, 3.0)) if len(epochs) >= 5 else 0.0
    bhc = float(np.clip(z_frontal_theta * (0.5 * z_hr + 0.5 * d_rmssd), -4.0, 4.0))
    return bhc, hep_amp
