"""
Stateful Causal Preprocessing, Biophysical Signal Quality Index (SQI),
Sensor-Space Bad-Channel Interpolation, and Realistic Stream-Level Fault Injection.
"""
import os
import numpy as np
import scipy.io as sio
from scipy import signal

EEG_19 = [
    "EEG Fp1", "EEG Fp2", "EEG F3", "EEG F4", "EEG F7", "EEG F8",
    "EEG T3", "EEG T4", "EEG C3", "EEG C4", "EEG T5", "EEG T6",
    "EEG P3", "EEG P4", "EEG O1", "EEG O2", "EEG Fz", "EEG Cz", "EEG Pz"
]
FRONTAL_19 = ["EEG Fp1", "EEG Fp2", "EEG F3", "EEG F4", "EEG Fz"]
FRONTO_TEMP_19 = ["EEG Fp1", "EEG Fp2", "EEG F7", "EEG F8", "EEG T3", "EEG T4", "EEG F3", "EEG F4"]
PARIETAL_19 = ["EEG P3", "EEG P4", "EEG Pz"]
CENTRAL_19 = ["EEG C3", "EEG C4", "EEG Cz"]
OCCIPITAL_19 = ["EEG O1", "EEG O2"]
CORE_11 = ["EEG F3", "EEG F4", "EEG Fz", "EEG C3", "EEG C4", "EEG Cz", "EEG P3", "EEG P4", "EEG Pz", "EEG O1", "EEG O2"]

# Standard 2D projected 10-20 coordinates for 19-ch EEGMAT
COORDS_19 = np.array([
    [-0.31, 0.95], [0.31, 0.95], [-0.39, 0.55], [0.39, 0.55], [-0.81, 0.59], [0.81, 0.59],
    [-0.99, 0.00], [0.99, 0.00], [-0.45, 0.00], [0.45, 0.00], [-0.81, -0.59], [0.81, -0.59],
    [-0.39, -0.55], [0.39, -0.55], [-0.31, -0.95], [0.31, -0.95], [0.00, 0.58], [0.00, 0.00], [0.00, -0.58]
])

# Standard 2D projected 10-20 coordinates for 22-ch BNCI2014-001
BNCI_22_NAMES = [
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP3", "CP1", "CPz", "CP2", "CP4",
    "P1", "Pz", "P2", "POz"
]
COORDS_22 = np.array([
    [0.0, 0.60], [-0.50, 0.30], [-0.25, 0.30], [0.0, 0.30], [0.25, 0.30], [0.50, 0.30],
    [-0.75, 0.0], [-0.50, 0.0], [-0.25, 0.0], [0.0, 0.0], [0.25, 0.0], [0.50, 0.0], [0.75, 0.0],
    [-0.50, -0.30], [-0.25, -0.30], [0.0, -0.30], [0.25, -0.30], [0.50, -0.30],
    [-0.25, -0.60], [0.0, -0.60], [0.25, -0.60], [0.0, -0.85]
])


def stateful_sosfilt(sos, x, zi=None, return_zi=False):
    """Stateful causal SOS digital filter with initial-condition scaling to prevent step transients."""
    if x.ndim == 1:
        if zi is None:
            zi = signal.sosfilt_zi(sos) * x[0]
        y, zf = signal.sosfilt(sos, x, zi=zi)
        return (y, zf) if return_zi else y
    if zi is None:
        zi_u = signal.sosfilt_zi(sos)
        zi = zi_u[:, None, :] * x[None, :, 0:1]
    y, zf = signal.sosfilt(sos, x, axis=1, zi=zi)
    return (y, zf) if return_zi else y


def detect_bad_channels(ew, flat_std=0.5, bridge_std=0.5, noise_std=110.0, coords=COORDS_19):
    """Detect dead/flatline, conductive-gel bridged, and loose-contact high-noise channels."""
    stds = np.std(ew, axis=1)
    valid = (stds >= flat_std) & (stds <= noise_std)
    # Check nearest-neighbor conductive-gel bridge
    n_ch = ew.shape[0]
    for i in range(n_ch):
        if not valid[i]:
            continue
        dists = np.linalg.norm(coords - coords[i], axis=1)
        dists[i] = 1e9
        nn_j = int(np.argmin(dists))
        if dists[nn_j] < 0.45:
            diff_std = np.std(ew[i] - ew[nn_j])
            if diff_std < bridge_std:
                valid[i] = False
    return valid


def interpolate_and_car(ew, valid_mask, coords=COORDS_19):
    """Sensor-space inverse-distance-squared bad-channel interpolation + valid-channel CAR."""
    n_ch = ew.shape[0]
    if valid_mask.sum() < max(4, n_ch // 4):
        ew_car = ew - ew.mean(axis=0, keepdims=True)
        return ew_car
    out = ew.copy()
    if not valid_mask.all():
        good = np.where(valid_mask)[0]
        bad = np.where(~valid_mask)[0]
        for b in bad:
            d2 = np.sum((coords[good] - coords[b]) ** 2, axis=1) + 0.005
            w = 1.0 / d2
            w /= w.sum()
            out[b] = w @ ew[good]
    ref = out[valid_mask].mean(axis=0, keepdims=True)
    return out - ref


def compute_eeg_sqi(ew_raw, ew_car, valid_mask, fs=250.0, emg_chs=None, eog_sig=None):
    """Unified EEG Signal Quality Index q_eeg in [0, 1] intercepting bad channels, EOG blinks, and 24-40 Hz facial/jaw EMG."""
    n_ch = ew_raw.shape[0]
    f_valid = float(valid_mask.sum()) / float(n_ch)

    if emg_chs is None:
        emg_chs = list(range(min(6, n_ch)))
    f, psd = signal.welch(ew_car[emg_chs], fs=fs, nperseg=min(500, ew_car.shape[1]), axis=-1)
    m_emg = (f >= 24.0) & (f <= 40.0)
    m_neu = (f >= 4.0) & (f <= 14.0)
    p_emg = float(np.mean(np.trapezoid(psd[:, m_emg], f[m_emg], axis=-1)))
    p_neu = float(np.mean(np.trapezoid(psd[:, m_neu], f[m_neu], axis=-1))) + 1e-8
    r_emg = p_emg / p_neu

    if eog_sig is not None and eog_sig.size > 0:
        bipolar_v = eog_sig[1] - 0.5 * (eog_sig[0] + eog_sig[2]) if eog_sig.shape[0] >= 3 else eog_sig[0]
        bipolar_h = eog_sig[0] - eog_sig[2] if eog_sig.shape[0] >= 3 else eog_sig[0]
        a_eog = float(max(np.percentile(np.abs(bipolar_v), 98), np.percentile(np.abs(bipolar_h), 98)))
        tau_eog = 95.0
    else:
        a_eog = float(np.percentile(np.abs(ew_raw[:2]), 99))
        tau_eog = 125.0

    g_eog = np.exp(-0.015 * max(0.0, a_eog - tau_eog))
    g_emg = np.exp(-1.35 * max(0.0, r_emg - 0.48))
    q = float(np.clip(f_valid * g_eog * g_emg, 0.01, 1.0))
    return q, {"f_valid": f_valid, "r_emg": r_emg, "a_eog": a_eog}


def signed_r_peaks_and_sqi(ecg_filt, fs=500.0):
    """Skewness-aligned signed QRS R-peak locator with 300 ms refractory period and Lipponen ectopic beat rejection."""
    amp_std = float(np.std(ecg_filt))
    if amp_std < 1e-3 or not np.isfinite(amp_std):
        return np.array([], dtype=int), np.array([]), 0.0
    sk = float(np.mean((ecg_filt - ecg_filt.mean()) ** 3) / (amp_std ** 3 + 1e-12))
    sig = ecg_filt if sk >= 0.0 else -ecg_filt
    thr = max(float(np.percentile(sig, 94)) * 0.55, 1.8 * amp_std)
    peaks, _ = signal.find_peaks(sig, height=thr, distance=int(0.30 * fs), prominence=1.2 * amp_std)
    if len(peaks) < 4:
        return peaks, np.array([]), 0.0
    rr_ms = np.diff(peaks) / fs * 1000.0
    valid = (rr_ms >= 380.0) & (rr_ms <= 1500.0)
    if valid.sum() >= 3:
        med = float(np.median(rr_ms[valid]))
        valid &= np.abs(rr_ms - med) <= 0.25 * med
    expected_beats = max((len(ecg_filt) / fs) * 0.65, 1.0)
    q_ecg = float(np.clip(float(valid.mean()) * min(1.0, len(peaks) / expected_beats), 0.0, 1.0))
    return peaks, rr_ms[valid], q_ecg


def harvest_real_bnci_artifact_templates(bnci_dir, n_templates=24):
    """Harvest real human EOG/facial-EMG burst templates (4s @ 250Hz) from BNCI2014-001 Run 2 eye/facial calibration blocks."""
    templates = []
    if not os.path.isdir(bnci_dir):
        return templates
    sos_hp = signal.butter(3, 1.5, btype="highpass", fs=250.0, output="sos")
    for s in range(1, 6):
        p = os.path.join(bnci_dir, f"A0{s}T.mat")
        if not os.path.exists(p):
            continue
        m = sio.loadmat(p, squeeze_me=False)["data"]
        rest_runs = [i for i in range(m.shape[1]) if m[0, i]["trial"][0, 0].size == 0]
        if not rest_runs:
            continue
        art_run = m[0, rest_runs[-1]]["X"][0, 0].T  # (25, T) @ 250 Hz
        art_f = stateful_sosfilt(sos_hp, np.nan_to_num(art_run[:22]))
        w = 1000
        energies = [np.std(art_f[:6, k:k + w]) for k in range(0, art_f.shape[1] - w, w)]
        top_k = np.argsort(energies)[::-1][:5]
        for idx in top_k:
            seg = art_f[:6, idx * w:(idx + 1) * w]
            seg = seg / (np.std(seg) + 1e-6)
            templates.append(seg)
            if len(templates) >= n_templates:
                return templates
    return templates


def inject_realistic_stream_faults(raw_eeg, raw_aux, fs_eeg, fs_aux, rng, fault_rate=0.30,
                                   fault_mode="mixed", real_templates=None, fronto_temp_idx=None):
    """
    Inject physical sensor faults directly into continuous streams BEFORE causal filtering:
      - 'broadband_emg': 15-95 Hz stochastic Goncharova surface-EMG spectrum (bleeding into 15-28 Hz beta)
                         + real human artifact burst modulation across fronto-temporal electrodes
      - 'flatline_bridge': 2-3 channels suffer dead flatlines or conductive-gel bridging
      - 'aux_dropout': peripheral ECG or EOG stream suffers packet-loss dropout
      - 'mixed': equal probability across the three realistic physical failure modes
    """
    eeg = raw_eeg.copy()
    aux = raw_aux.copy() if raw_aux is not None else None
    if fault_rate <= 0.0:
        return eeg, aux

    win_eeg = int(4.0 * fs_eeg)
    win_aux = int(4.0 * fs_aux) if aux is not None else 0
    n_blocks = eeg.shape[1] // win_eeg
    nyq_hi = min(95.0, 0.46 * fs_eeg)
    sos_emg = signal.butter(3, [15.0, nyq_hi], btype="bandpass", fs=fs_eeg, output="sos")
    if fronto_temp_idx is None:
        fronto_temp_idx = list(range(min(8, eeg.shape[0])))

    for bi in range(n_blocks):
        if rng.random() >= fault_rate:
            continue
        s0, s1 = bi * win_eeg, (bi + 1) * win_eeg
        mode = rng.choice(["broadband_emg", "flatline_bridge", "aux_dropout"]) if fault_mode == "mixed" else fault_mode

        if mode == "broadband_emg":
            shared = rng.normal(0.0, 1.0, size=(1, s1 - s0))
            indep = rng.normal(0.0, 1.0, size=(len(fronto_temp_idx), s1 - s0))
            burst = signal.sosfilt(sos_emg, 0.65 * shared + 0.35 * indep, axis=1) * 78.0
            env = 0.35 + 0.65 * np.hanning(s1 - s0)[None, :]
            eeg[fronto_temp_idx, s0:s1] += burst * env
            if real_templates and len(real_templates) > 0:
                tpl = real_templates[int(rng.integers(0, len(real_templates)))]
                if fs_eeg == 500.0:
                    tpl_up = signal.resample(tpl, s1 - s0, axis=1)
                else:
                    tpl_up = tpl[:, :s1 - s0]
                k_ch = min(len(fronto_temp_idx), tpl_up.shape[0])
                eeg[fronto_temp_idx[:k_ch], s0:s1] += 22.0 * tpl_up[:k_ch]
        elif mode == "flatline_bridge":
            bad = rng.choice(eeg.shape[0], size=min(3, eeg.shape[0] // 4), replace=False)
            if rng.random() < 0.5:
                eeg[bad, s0:s1] = rng.normal(0.0, 0.04, size=(len(bad), s1 - s0))  # Dead flatline
            else:
                src_ch = int(bad[0])
                eeg[bad, s0:s1] = eeg[src_ch:src_ch + 1, s0:s1] + rng.normal(0.0, 0.05, size=(len(bad), s1 - s0))  # Bridge
        elif mode == "aux_dropout" and aux is not None:
            a0, a1 = bi * win_aux, (bi + 1) * win_aux
            if aux.ndim == 1:
                aux[a0:a1] = rng.normal(0.0, 1e-4, size=a1 - a0)
            else:
                aux[:, a0:a1] = rng.normal(0.0, 1e-4, size=(aux.shape[0], a1 - a0))
    return eeg, aux
