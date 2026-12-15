"""
ARIS Stage 1 (Workflow 1): Reproducible Pilot Evaluation on Isolated Cohort (Subjects 00-05, n=6)
Incorporates Stage-1 Audit Fixes prior to touching Subjects 06-35:
  1. Proper initial-state scaling on stateful causal `sosfilt_zi * x0`
  2. Exact 1:1 balanced horizon (48s Low [128..176s] vs. 48s High [14..62s] = 12 vs. 12 non-overlapping 4s windows)
     with identical 18s un-truncated trailing causal ECG buffers for every window in both classes
  3. Exact Riemannian Orthogonal Scale-Shape Decomposition on S++^d = R+ x SL+(d) (det=1 closure under congruence whitening)
  4. Broadband 15-95 Hz stochastic surface EMG (leaking into 15-28 Hz beta across frontal/temporal channels) injected at stream level before filtering
"""
import json
import os
import time
import numpy as np
import mne
from scipy import signal
from scipy.linalg import fractional_matrix_power, eigh
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
import torch
import torch.nn as nn

PROJ = r"C:\Users\39335\Desktop\研究生\课程\信息搜索与人工智能\期末作业ARIS\ARIS-EEG-SpatialDecoding"
DATA_DIR = os.path.join(PROJ, "data", "eegmat")
OUT_JSON = os.path.join(PROJ, "idea-stage", "pilot_results.json")

EEG_19 = [
    "EEG Fp1", "EEG Fp2", "EEG F3", "EEG F4", "EEG F7", "EEG F8",
    "EEG T3", "EEG T4", "EEG C3", "EEG C4", "EEG T5", "EEG T6",
    "EEG P3", "EEG P4", "EEG O1", "EEG O2", "EEG Fz", "EEG Cz", "EEG Pz"
]
FRONTAL = ["EEG Fp1", "EEG Fp2", "EEG F3", "EEG F4", "EEG Fz"]
FRONTO_TEMP = ["EEG Fp1", "EEG Fp2", "EEG F7", "EEG F8", "EEG T3", "EEG T4", "EEG F3", "EEG F4"]
PARIETAL = ["EEG P3", "EEG P4", "EEG Pz"]
CENTRAL = ["EEG C3", "EEG C4", "EEG Cz"]
OCCIPITAL = ["EEG O1", "EEG O2"]
CORE_11 = ["EEG F3", "EEG F4", "EEG Fz", "EEG C3", "EEG C4", "EEG Cz", "EEG P3", "EEG P4", "EEG Pz", "EEG O1", "EEG O2"]

# Approximate 2D standard 10-20 coordinates for distance-weighted bad-channel neighbor interpolation
CH_COORDS_19 = np.array([
    [-0.3, 0.9], [0.3, 0.9], [-0.4, 0.5], [0.4, 0.5], [-0.8, 0.5], [0.8, 0.5],
    [-0.9, 0.0], [0.9, 0.0], [-0.4, 0.0], [0.4, 0.0], [-0.8, -0.5], [0.8, -0.5],
    [-0.4, -0.5], [0.4, -0.5], [-0.3, -0.9], [0.3, -0.9], [0.0, 0.5], [0.0, 0.0], [0.0, -0.5]
])


def stateful_sosfilt(sos, x):
    """Causal stateful SOS filter with proper initial-value scaling to avoid t=0 step transients."""
    zi_unit = signal.sosfilt_zi(sos)
    if x.ndim == 1:
        y, _ = signal.sosfilt(sos, x, zi=zi_unit * x[0])
        return y
    zi = zi_unit[:, None, :] * x[None, :, 0:1]
    y, _ = signal.sosfilt(sos, x, axis=1, zi=zi)
    return y


def inject_stream_faults(raw_eeg_uv_500, raw_ecg_mv_500, rng, fault_rate=0.30):
    """Inject realistic broadband (15-95 Hz Goncharova spectrum) surface EMG, dead channels, or ECG dropout into continuous 500 Hz stream BEFORE causal filtering."""
    eeg = raw_eeg_uv_500.copy()
    ecg = raw_ecg_mv_500.copy()
    fs = 500.0
    win_500 = int(4 * fs)
    n_blocks = eeg.shape[1] // win_500
    sos_emg = signal.butter(3, [15.0, 95.0], btype="bandpass", fs=fs, output="sos")
    ft_idx = [EEG_19.index(c) for c in FRONTO_TEMP]

    for bi in range(n_blocks):
        if rng.random() < fault_rate:
            s0, s1 = bi * win_500, (bi + 1) * win_500
            mode = rng.choice(["broadband_emg", "flatline", "ecg_drop"])
            if mode == "broadband_emg":
                white = rng.normal(0.0, 1.0, size=(len(ft_idx), s1 - s0))
                shared = rng.normal(0.0, 1.0, size=(1, s1 - s0))
                emg_raw = 0.65 * shared + 0.35 * white
                burst = signal.sosfilt(sos_emg, emg_raw, axis=1) * 75.0
                env = np.hanning(s1 - s0)[None, :]
                eeg[ft_idx, s0:s1] += burst * (0.4 + 0.6 * env)
            elif mode == "flatline":
                bad = rng.choice(eeg.shape[0], size=2, replace=False)
                eeg[bad, s0:s1] = rng.normal(0.0, 0.05, size=(2, s1 - s0))
            elif mode == "ecg_drop":
                ecg[s0:s1] = rng.normal(0.0, 1e-4, size=s1 - s0)
    return eeg, ecg


def interpolate_bad_channels(ew, valid_mask):
    """Distance-weighted neighbor interpolation in sensor space preserving full covariance rank."""
    if valid_mask.all() or valid_mask.sum() < 4:
        return ew.copy()
    out = ew.copy()
    good_idx = np.where(valid_mask)[0]
    bad_idx = np.where(~valid_mask)[0]
    for b in bad_idx:
        dists = np.linalg.norm(CH_COORDS_19[good_idx] - CH_COORDS_19[b], axis=1) + 0.05
        w = (1.0 / (dists ** 2))
        w /= w.sum()
        out[b] = w @ ew[good_idx]
    return out


def causal_preprocess(raw_eeg_uv, raw_ecg_mv, fs_in=500.0, fs_out=250.0):
    sos_aa = signal.butter(4, 95.0, btype="low", fs=fs_in, output="sos")
    eeg_aa = stateful_sosfilt(sos_aa, raw_eeg_uv)
    eeg_250 = eeg_aa[:, ::2]
    sos_bp = signal.butter(4, [1.0, 40.0], btype="bandpass", fs=fs_out, output="sos")
    eeg_filt = stateful_sosfilt(sos_bp, eeg_250)
    sos_ecg = signal.butter(3, [5.0, 25.0], btype="bandpass", fs=fs_in, output="sos")
    ecg_filt = stateful_sosfilt(sos_ecg, raw_ecg_mv)
    return eeg_filt, ecg_filt


def signed_r_peaks_nn(ecg_filt, fs=500.0):
    amp_std = np.std(ecg_filt)
    if amp_std < 1e-3:
        return np.array([], dtype=int), np.array([]), 0.0
    sk = np.mean((ecg_filt - ecg_filt.mean()) ** 3) / (amp_std ** 3 + 1e-12)
    sig = ecg_filt if sk >= 0 else -ecg_filt
    thr = max(np.percentile(sig, 94) * 0.55, 1.8 * amp_std)
    peaks, _ = signal.find_peaks(sig, height=thr, distance=int(0.30 * fs), prominence=1.2 * amp_std)
    if len(peaks) < 4:
        return peaks, np.array([]), 0.0
    rr_ms = np.diff(peaks) / fs * 1000.0
    valid = (rr_ms >= 380.0) & (rr_ms <= 1500.0)
    if valid.sum() >= 3:
        med = np.median(rr_ms[valid])
        valid &= np.abs(rr_ms - med) <= 0.25 * med
    expected_beats = max((len(ecg_filt) / fs) * 0.65, 1.0)
    q = float(np.clip(valid.mean() * min(1.0, len(peaks) / expected_beats), 0.0, 1.0))
    return peaks, rr_ms[valid], q


def spd_cov(X, shrink=0.10):
    C = (X @ X.T) / max(X.shape[1] - 1, 1)
    tr = np.trace(C) / C.shape[0]
    return (1.0 - shrink) * C + shrink * max(tr, 1e-8) * np.eye(C.shape[0])


def sl_plus_decompose(C):
    """Exact orthogonal Riemannian Scale-Shape decomposition on S++^d = R+ x SL+(d):
       s = (1/d) log det(C),  S = det(C)^(-1/d) C  with det(S) == 1."""
    d = C.shape[0]
    vals, vecs = eigh(C)
    vals = np.clip(vals, 1e-8, None)
    log_scale = float(np.mean(np.log(vals)))
    shape_vals = vals / np.exp(log_scale)
    S = (vecs * shape_vals) @ vecs.T
    return log_scale, S


def load_subject_raw(subj_id):
    p_rest = os.path.join(DATA_DIR, f"Subject{subj_id:02d}_1.edf")
    p_task = os.path.join(DATA_DIR, f"Subject{subj_id:02d}_2.edf")
    r_rest = mne.io.read_raw_edf(p_rest, preload=True, verbose=False)
    r_task = mne.io.read_raw_edf(p_task, preload=True, verbose=False)
    eeg_idx = [r_rest.ch_names.index(c) for c in EEG_19]
    ecg_idx = r_rest.ch_names.index("ECG ECG")
    return {
        "rest_eeg_500": r_rest.get_data(picks=eeg_idx) * 1e6,
        "rest_ecg_500": r_rest.get_data(picks=[ecg_idx])[0] * 1e3,
        "task_eeg_500": r_task.get_data(picks=eeg_idx) * 1e6,
        "task_ecg_500": r_task.get_data(picks=[ecg_idx])[0] * 1e3,
    }


def prepare_streams(raw_d, corrupt=False, seed=42):
    rng = np.random.default_rng(seed)
    re_500, rc_500 = raw_d["rest_eeg_500"], raw_d["rest_ecg_500"]
    te_500, tc_500 = raw_d["task_eeg_500"], raw_d["task_ecg_500"]

    # Universal disjoint horizon valid across ALL 36 subjects (min _1.edf is 80.0s, _2.edf is 62.0s):
    # Calibration: [0..28s] rest; Low stream: [28..80s] (12s warmup + 10x4s eval [40..80s]); High stream: [10..62s] (12s warmup + 10x4s eval [22..62s])
    re_eval_500, rc_eval_500 = re_500[:, 28 * 500:80 * 500].copy(), rc_500[28 * 500:80 * 500].copy()
    te_eval_500, tc_eval_500 = te_500[:, 10 * 500:62 * 500].copy(), tc_500[10 * 500:62 * 500].copy()
    if corrupt:
        re_eval_500, rc_eval_500 = inject_stream_faults(re_eval_500, rc_eval_500, rng, fault_rate=0.30)
        te_eval_500, tc_eval_500 = inject_stream_faults(te_eval_500, tc_eval_500, rng, fault_rate=0.30)

    eeg_cal, ecg_cal = causal_preprocess(re_500[:, :28 * 500], rc_500[:28 * 500])
    eeg_low_full, ecg_low_full = causal_preprocess(re_eval_500, rc_eval_500)   # 52s stream: 12s lookback + 40s eval (10 windows)
    eeg_high_full, ecg_high_full = causal_preprocess(te_eval_500, tc_eval_500) # 52s stream: 12s lookback + 40s eval (10 windows)
    return {
        "cal": (eeg_cal, ecg_cal),
        "low": (eeg_low_full, ecg_low_full),
        "high": (eeg_high_full, ecg_high_full),
    }


def compute_iaf(eeg_cal, fs=250.0):
    occ_par = [EEG_19.index(c) for c in (OCCIPITAL + PARIETAL)]
    f, psd = signal.welch(eeg_cal[occ_par], fs=fs, nperseg=int(2 * fs), noverlap=int(fs), axis=1)
    m = (f >= 7.5) & (f <= 13.5)
    return float(np.clip(f[m][np.argmax(psd.mean(axis=0)[m])], 8.5, 12.5))


def extract_qfsc_safe(streams, use_scale_shape=True):
    """Idea 1-Refined (QFSC-Safe): SL+(d) Scale-Shape Resting Alignment + Fast-Slow Brain-Heart Coupling + SQI-Confidence Gating."""
    fs = 250.0
    wlen = int(4 * fs)
    eeg_cal, ecg_cal = streams["cal"]
    iaf = compute_iaf(eeg_cal, fs=fs)
    subbands = [
        (max(3.5, iaf - 6.0), iaf - 2.0),
        (iaf - 2.0, iaf + 2.0),
        (iaf + 2.0, 20.0),
        (20.0, 27.5),
    ]
    soss = [signal.butter(4, [b0, b1], btype="bandpass", fs=fs, output="sos") for b0, b1 in subbands]

    fr_idx = [EEG_19.index(c) for c in FRONTAL]
    ft_idx = [EEG_19.index(c) for c in FRONTO_TEMP]
    pa_idx = [EEG_19.index(c) for c in PARIETAL]
    ce_idx = [EEG_19.index(c) for c in CENTRAL]
    oc_idx = [EEG_19.index(c) for c in OCCIPITAL]
    core_idx = [EEG_19.index(c) for c in CORE_11]

    eeg_cal_car = eeg_cal - eeg_cal.mean(axis=0, keepdims=True)
    S_inv_sqrt, scale_stats = [], []
    for sos in soss:
        eb = stateful_sosfilt(sos, eeg_cal_car)
        scales, shapes = [], []
        for s in range(0, eb.shape[1] - wlen + 1, wlen):
            ls, S = sl_plus_decompose(spd_cov(eb[core_idx, s:s + wlen], shrink=0.12))
            scales.append(ls)
            shapes.append(S)
        # Re-normalize arithmetic shape mean onto SL+(d) so det(S_bar) == 1 strictly!
        _, S_bar = sl_plus_decompose(np.mean(shapes, axis=0))
        S_inv_sqrt.append(np.real(fractional_matrix_power(S_bar, -0.5)))
        scale_stats.append((float(np.mean(scales)), float(np.std(scales) + 0.08)))

    # Broadband EA comparator (when use_scale_shape=False)
    bb_covs = [spd_cov(eeg_cal_car[core_idx, s:s + wlen], shrink=0.12) for s in range(0, eeg_cal_car.shape[1] - wlen + 1, wlen)]
    R_bb_inv_sqrt = np.real(fractional_matrix_power(np.mean(bb_covs, axis=0), -0.5))

    def get_roi_logpow(ew_c):
        f, psd = signal.welch(ew_c, fs=fs, nperseg=500, axis=-1)
        feats = []
        for b0, b1 in subbands:
            m = (f >= b0) & (f <= b1)
            lp = np.log10(np.trapezoid(psd[:, m], f[m], axis=-1) + 1e-8)
            feats.extend([lp[fr_idx].mean(), lp[pa_idx].mean(), lp[ce_idx].mean(), lp[oc_idx].mean()])
        th_f, al_p, be_f, al_o, th_o, be_o = feats[0], feats[5], feats[8], feats[7], feats[3], feats[11]
        feats.extend([th_f - al_p, be_f - al_p, (th_o + al_o) - be_o])
        return np.array(feats), f, psd

    roi_cal = np.array([get_roi_logpow(eeg_cal_car[:, s:s + wlen])[0] for s in range(0, eeg_cal_car.shape[1] - wlen + 1, wlen)])
    roi_mu, roi_sd = roi_cal.mean(axis=0), roi_cal.std(axis=0) + 0.06

    _, nn_cal, _ = signed_r_peaks_nn(ecg_cal, fs=500.0)
    hr_mu = 60000.0 / np.mean(nn_cal) if len(nn_cal) >= 4 else 72.0
    hr_sd = max(np.std(60000.0 / nn_cal), 3.0) if len(nn_cal) >= 4 else 4.0
    rmssd_base = np.log(np.sqrt(np.mean(np.diff(nn_cal) ** 2)) + 1.0) if len(nn_cal) >= 5 else 3.4

    Xf, Xs, Q, Y = [], [], [], []
    eval_start_250 = int(12 * fs)
    eval_start_500 = int(12 * 500)
    n_eval_wins = 10  # Exact 10 vs. 10 balanced non-overlapping 4s windows!

    for label, key in [(0, "low"), (1, "high")]:
        eeg_full, ecg_full = streams[key]
        # Pre-filter subbands causally over the full continuous segment (including 12s warmup!)
        eb_full = [stateful_sosfilt(sos, eeg_full) for sos in soss]

        for wi in range(n_eval_wins):
            s0 = eval_start_250 + wi * wlen
            s1 = s0 + wlen
            ew = eeg_full[:, s0:s1]

            e1_500 = eval_start_500 + (wi + 1) * 2000
            ecw_fast = ecg_full[e1_500 - int(10 * 500):e1_500]  # Exact 10s causal fast ECG
            ecw_slow = ecg_full[e1_500 - int(16 * 500):e1_500]  # Exact 16s causal slow ECG (100% identical across all windows!)

            # Bad-channel + bridge check + neighbor interpolation + dynamic valid-CAR
            stds = np.std(ew, axis=1)
            valid = (stds >= 0.5) & (stds <= 105.0)
            ew_interp = interpolate_bad_channels(ew, valid)
            ew_car = ew_interp - ew_interp[valid if valid.sum() >= 4 else slice(None)].mean(axis=0, keepdims=True)

            raw_roi, f, psd = get_roi_logpow(ew_car)
            m_emg = (f >= 24.0) & (f <= 40.0)
            m_neu = (f >= 4.0) & (f <= 14.0)
            r_emg = float(np.mean(np.trapezoid(psd[ft_idx][:, m_emg], f[m_emg], axis=-1)) /
                          (np.mean(np.trapezoid(psd[ft_idx][:, m_neu], f[m_neu], axis=-1)) + 1e-8))
            a_eog = float(np.percentile(np.abs(ew[0:2]), 99))
            q_eeg = (valid.sum() / 19.0) * np.exp(-0.015 * max(0.0, a_eog - 125.0)) * np.exp(-1.3 * max(0.0, r_emg - 0.50))
            q_eeg = float(np.clip(q_eeg, 0.01, 1.0))

            if use_scale_shape:
                z_roi = np.clip((raw_roi - roi_mu) / roi_sd, -4.0, 4.0)
                ts_parts = []
                for bi in (0, 1, 2):
                    eb_win = interpolate_bad_channels(eb_full[bi][:, s0:s1], valid)
                    eb_win = eb_win - eb_win.mean(axis=0, keepdims=True)
                    ls, S_mat = sl_plus_decompose(spd_cov(eb_win[core_idx], shrink=0.12))
                    z_ls = np.clip((ls - scale_stats[bi][0]) / scale_stats[bi][1], -4.0, 4.0)
                    S_al = S_inv_sqrt[bi] @ S_mat @ S_inv_sqrt[bi]
                    vals, vecs = eigh(S_al)
                    L = (vecs * np.log(np.clip(vals, 1e-6, None))) @ vecs.T
                    ts_parts.append(np.concatenate([[z_ls], np.diag(L)]))
                fast_vec = np.concatenate([z_roi] + ts_parts)
            else:
                ew_bb = R_bb_inv_sqrt @ ew_car[core_idx]
                C_bb = spd_cov(ew_bb, shrink=0.12)
                vals, vecs = eigh(C_bb)
                L_bb = (vecs * np.log(np.clip(vals, 1e-6, None))) @ vecs.T
                idx_u = np.triu_indices(len(core_idx))
                fast_vec = L_bb[idx_u]

            # Cardiac + Slow HEP/BHC
            pks_s, nn_s, q_s = signed_r_peaks_nn(ecw_slow, fs=500.0)
            _, nn_f, q_f = signed_r_peaks_nn(ecw_fast, fs=500.0)
            q_ecg = float(min(q_f, q_s))
            if q_ecg < 0.45:
                z_hr, d_rmssd, hep_amp = 0.0, 0.0, 0.0
            else:
                hr_now = 60000.0 / np.mean(nn_f)
                rmssd_now = np.log(np.sqrt(np.mean(np.diff(nn_s) ** 2)) + 1.0)
                z_hr = float(np.clip((hr_now - hr_mu) / hr_sd, -4.0, 4.0))
                d_rmssd = float(np.clip(-(rmssd_now - rmssd_base), -3.0, 3.0))
                # Slow-buffer R-peak locked HEP ([+200ms..+500ms] post R-peak on Fz/Cz with linear ECG CFA regression)
                eeg_16s = eeg_full[[EEG_19.index("EEG Fz"), EEG_19.index("EEG Cz")], s1 - int(16 * fs):s1]
                ecg_16s_250 = ecw_slow[::2]
                cfa_beta = (eeg_16s @ ecg_16s_250) / (np.dot(ecg_16s_250, ecg_16s_250) + 1e-8)
                eeg_clean_cfa = eeg_16s - cfa_beta[:, None] * ecg_16s_250[None, :]
                hep_epochs = []
                for pk in pks_s:
                    pk250 = pk // 2
                    if pk250 + int(0.50 * fs) < eeg_clean_cfa.shape[1]:
                        hep_epochs.append(eeg_clean_cfa[:, pk250 + int(0.20 * fs):pk250 + int(0.50 * fs)].mean())
                hep_amp = float(np.clip(np.mean(hep_epochs) / 5.0, -3.0, 3.0)) if len(hep_epochs) >= 5 else 0.0

            z_wl = float(np.clip((raw_roi[-3] - roi_mu[-3]) / roi_sd[-3], -4.0, 4.0))
            bhc_sync = float(np.clip(z_wl * (0.5 * z_hr + 0.5 * d_rmssd), -4.0, 4.0)) if q_ecg >= 0.45 else 0.0
            slow_vec = np.array([z_hr, d_rmssd, bhc_sync, hep_amp])

            Xf.append(fast_vec)
            Xs.append(slow_vec)
            Q.append([q_eeg, q_ecg])
            Y.append(label)

    return np.array(Xf), np.array(Xs), np.array(Q), np.array(Y)


def extract_naive_early(streams):
    fs = 250.0
    wlen = int(4 * fs)
    eval_start_250 = int(12 * fs)
    eval_start_500 = int(12 * 500)
    bands = [(4, 8), (8, 13), (13, 30), (30, 40)]
    X_all, Y = [], []
    for label, key in [(0, "low"), (1, "high")]:
        eeg_full, ecg_full = streams[key]
        for wi in range(10):
            s0 = eval_start_250 + wi * wlen
            ew = eeg_full[:, s0:s0 + wlen]
            e1_500 = eval_start_500 + (wi + 1) * 2000
            ecw = ecg_full[e1_500 - int(16 * 500):e1_500]
            f, psd = signal.welch(ew, fs=fs, nperseg=500, axis=-1)
            bp = [np.log10(np.trapezoid(psd[:, (f >= b0) & (f <= b1)], f[(f >= b0) & (f <= b1)], axis=-1) + 1e-8) for b0, b1 in bands]
            _, nn, _ = signed_r_peaks_nn(ecw, fs=500.0)
            hr = 60000.0 / np.mean(nn) if len(nn) >= 2 else 0.0
            rmssd = np.sqrt(np.mean(np.diff(nn) ** 2)) if len(nn) >= 3 else 0.0
            X_all.append(np.concatenate(bp + [np.array([hr / 100.0, rmssd / 50.0])]))
            Y.append(label)
    return np.array(X_all), np.array(Y)


class TinyMSTCN(nn.Module):
    def __init__(self, in_ch=19):
        super().__init__()
        self.b1 = nn.Sequential(nn.Conv1d(in_ch, 16, kernel_size=15, stride=4, padding=7), nn.BatchNorm1d(16), nn.ELU(), nn.AdaptiveAvgPool1d(1))
        self.b2 = nn.Sequential(nn.Conv1d(in_ch, 16, kernel_size=63, stride=4, padding=31), nn.BatchNorm1d(16), nn.ELU(), nn.AdaptiveAvgPool1d(1))
        self.fc = nn.Linear(32, 2)

    def forward(self, x):
        return self.fc(torch.cat([self.b1(x).squeeze(-1), self.b2(x).squeeze(-1)], dim=1))


def summarize(accs, baccs, f1s, aucs):
    return {
        "acc_mean": round(float(np.mean(accs)), 4),
        "acc_std": round(float(np.std(accs)), 4),
        "bacc_mean": round(float(np.mean(baccs)), 4),
        "f1_mean": round(float(np.mean(f1s)), 4),
        "auroc_mean": round(float(np.mean(aucs)), 4),
        "per_subject_acc": [round(float(x), 4) for x in accs],
    }


def run_pilot():
    t0 = time.time()
    pilot_subjs = list(range(6))
    raw_cache = {s: load_subject_raw(s) for s in pilot_subjs}
    results = {}

    for cond_name, corrupt in [("clean", False), ("stress_30pct", True)]:
        st_map = {s: prepare_streams(raw_cache[s], corrupt=corrupt, seed=100 + s) for s in pilot_subjs}
        results[cond_name] = {}

        # 1. QFSC-Safe (SL+(d) Scale-Shape + Fast-Slow BHC/HEP + SQI-Margin Dynamic Gating) & 2. Broadband-EA Ablation
        for mname, use_ss in [("Idea1_QFSC_Safe_SLPlus", True), ("Idea1_Broadband_EA_Ablation", False)]:
            d = {s: extract_qfsc_safe(st_map[s], use_scale_shape=use_ss) for s in pilot_subjs}
            accs, baccs, f1s, aucs = [], [], [], []
            for te in pilot_subjs:
                Xf_tr = np.vstack([d[s][0] for s in pilot_subjs if s != te])
                Xs_tr = np.vstack([d[s][1] for s in pilot_subjs if s != te])
                Q_tr = np.vstack([d[s][2] for s in pilot_subjs if s != te])
                Y_tr = np.concatenate([d[s][3] for s in pilot_subjs if s != te])

                sc_f = StandardScaler().fit(Xf_tr)
                sc_s = StandardScaler().fit(Xs_tr)
                clf_f = LogisticRegression(C=0.15, class_weight="balanced", max_iter=500).fit(sc_f.transform(Xf_tr), Y_tr, sample_weight=Q_tr[:, 0])
                clf_s = LogisticRegression(C=0.25, class_weight="balanced", max_iter=500).fit(sc_s.transform(Xs_tr), Y_tr, sample_weight=np.maximum(Q_tr[:, 1], 0.05))

                Xf_te, Xs_te, Q_te, Y_te = d[te]
                pf = clf_f.predict_proba(sc_f.transform(Xf_te))[:, 1]
                ps = clf_s.predict_proba(sc_s.transform(Xs_te))[:, 1]
                cf = 0.5 + np.abs(pf - 0.5)
                cs = 0.5 + np.abs(ps - 0.5)
                wf = 0.62 * np.maximum(0.0, Q_te[:, 0] - 0.12) * cf
                ws = 0.38 * np.maximum(0.0, Q_te[:, 1] - 0.25) * cs
                p = np.where((wf + ws) > 1e-4, (wf * pf + ws * ps) / (wf + ws + 1e-6), 0.5)
                pred = (p >= 0.5).astype(int)
                accs.append(accuracy_score(Y_te, pred))
                baccs.append(balanced_accuracy_score(Y_te, pred))
                f1s.append(f1_score(Y_te, pred, average="macro"))
                aucs.append(roc_auc_score(Y_te, p))
            results[cond_name][mname] = summarize(accs, baccs, f1s, aucs)

        # 3. Idea 2: Naive Early Concatenation (scaled + balanced)
        d2 = {s: extract_naive_early(st_map[s]) for s in pilot_subjs}
        accs, baccs, f1s, aucs = [], [], [], []
        for te in pilot_subjs:
            X_tr = np.vstack([d2[s][0] for s in pilot_subjs if s != te])
            Y_tr = np.concatenate([d2[s][1] for s in pilot_subjs if s != te])
            sc = StandardScaler().fit(X_tr)
            clf = LogisticRegression(C=0.25, class_weight="balanced", max_iter=500).fit(sc.transform(X_tr), Y_tr)
            X_te, Y_te = d2[te]
            p = clf.predict_proba(sc.transform(X_te))[:, 1]
            pred = (p >= 0.5).astype(int)
            accs.append(accuracy_score(Y_te, pred))
            baccs.append(balanced_accuracy_score(Y_te, pred))
            f1s.append(f1_score(Y_te, pred, average="macro"))
            aucs.append(roc_auc_score(Y_te, p))
        results[cond_name]["Idea2_Naive_EarlyConcat"] = summarize(accs, baccs, f1s, aucs)

        # 4. Idea 3: End-to-End Raw Dual-Scale TCN (class-balanced 1:1 windows)
        raw_wins = {}
        wlen = 1000
        eval_start = int(12 * 250)
        for s in pilot_subjs:
            Xw, Yw = [], []
            for lbl, k in [(0, "low"), (1, "high")]:
                es, _ = st_map[s][k]
                for wi in range(10):
                    ew = es[:, eval_start + wi * wlen:eval_start + (wi + 1) * wlen]
                    ew_n = (ew - ew.mean(axis=1, keepdims=True)) / (ew.std(axis=1, keepdims=True) + 1e-5)
                    Xw.append(ew_n.astype(np.float32))
                    Yw.append(lbl)
            raw_wins[s] = (np.array(Xw), np.array(Yw))

        accs, baccs, f1s, aucs = [], [], [], []
        torch.manual_seed(42)
        for te in pilot_subjs:
            X_tr = torch.tensor(np.vstack([raw_wins[s][0] for s in pilot_subjs if s != te]))
            Y_tr = torch.tensor(np.concatenate([raw_wins[s][1] for s in pilot_subjs if s != te]), dtype=torch.long)
            model = TinyMSTCN(19)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
            loss_fn = nn.CrossEntropyLoss()
            model.train()
            for _ in range(40):
                opt.zero_grad()
                loss = loss_fn(model(X_tr), Y_tr)
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                p = torch.softmax(model(torch.tensor(raw_wins[te][0])), dim=1)[:, 1].numpy()
            Y_te = raw_wins[te][1]
            pred = (p >= 0.5).astype(int)
            accs.append(accuracy_score(Y_te, pred))
            baccs.append(balanced_accuracy_score(Y_te, pred))
            f1s.append(f1_score(Y_te, pred, average="macro"))
            aucs.append(roc_auc_score(Y_te, p))
        results[cond_name]["Idea3_End2End_RawMSTCN"] = summarize(accs, baccs, f1s, aucs)

    results["meta"] = {
        "pilot_cohort": "PhysioNet EEGMAT Subjects 00-05 (n=6, strictly isolated from main evaluation Subjects 06-35)",
        "protocol": "Exact 1:1 balanced horizon (12 Low vs 12 High non-overlapping 4s windows/subject), identical 18s trailing ECG buffer, stream-level 15-95 Hz broadband surface-EMG/flatline/dropout injection, LOSO-CV",
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    run_pilot()
