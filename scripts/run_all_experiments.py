"""
Master Reproducible Experiment Suite for ARIS Stage 2/3 (Milestones M1-M5 + Geometry/Latency Verification).
Incorporates ARIS Auto-Review Loop Round 2 Upgrades:
  1. Full 4-band IAF SL+(11) upper-triangular tangent-space shape geometry (restoring all 55 off-diagonal couplings)
  2. Source-fold cross-validated reliability priors alpha_m + Biophysical SQI-Gated Dirichlet Subjective-Logic Fusion (QFSC_Safe_Ours)
  3. Fair un-gated raw-ECG path (`qfsc_slow_raw`) for SQI-blind fusion baselines (QMF_Dynamic, Trusted_Dirichlet_Evidential)
  4. True AIRM Karcher mean in RiemannianMDM & 12s temporal guard gap in Within-Subject Block-CV
  5. Symmetric-state M5 environment with full lag support tau in {1..5} and paired Wilcoxon Holm-Bonferroni stats
Usage:
  python scripts/run_all_experiments.py                   # full end-to-end reproduction incl. PyTorch deep baselines
  python scripts/run_all_experiments.py --reuse-deep-cache # re-run all non-DL models/M1/M3/M4/M5 reusing saved DL JSONs
"""
import argparse
import json
import os
import sys
import time
import numpy as np
import mne
import scipy.io as sio
from scipy import signal
from scipy.linalg import fractional_matrix_power
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
import torch

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)

from src.preprocessing import (
    EEG_19, FRONTAL_19, FRONTO_TEMP_19, PARIETAL_19, CENTRAL_19, OCCIPITAL_19, CORE_11,
    COORDS_19, COORDS_22, stateful_sosfilt, detect_bad_channels, interpolate_and_car,
    compute_eeg_sqi, signed_r_peaks_and_sqi, harvest_real_bnci_artifact_templates,
    inject_realistic_stream_faults,
)
from src.geometry_and_coupling import (
    spd_cov, sl_plus_decompose, sl_plus_karcher_mean, spd_log_vech,
    estimate_resting_iaf, get_iaf_subbands, compute_slow_hep_and_bhc,
)
from src.models import (
    FBCSPLDA, RiemannianMDM, CompactEEGNet, ShallowConvNet, MultiScaleTCNAttn,
    fuse_qmf_energy, fuse_dirichlet_evidential, fit_source_evidential_priors,
    fuse_qfsc_sqi_confidence, evaluate_predictions, bootstrap_ci, paired_stats_with_holm,
)
from src.closed_loop import evaluate_controller_suite

torch.set_num_threads(6)

DATA_ROOT = os.path.join(PROJ, "data")
EEGMAT_DIR = os.path.join(DATA_ROOT, "eegmat")
BNCI_DIR = os.path.join(DATA_ROOT, "bnci2014_001")
RESULTS_DIR = os.path.join(PROJ, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def fit_deep_classifier(model_cls, X_train, y_train, n_classes=2, epochs=22, lr=3e-3, batch_size=128, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_ch, n_samp = X_train.shape[1], X_train.shape[2]
    model = CompactEEGNet(n_ch=n_ch, n_samples=n_samp, n_classes=n_classes) if model_cls == CompactEEGNet else model_cls(n_ch=n_ch, n_classes=n_classes)
    classes, counts = np.unique(y_train, return_counts=True)
    weights = np.zeros(n_classes, dtype=np.float32)
    for c, cnt in zip(classes, counts):
        weights[int(c)] = len(y_train) / (n_classes * max(cnt, 1))
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    ds = torch.utils.data.TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True)
    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            opt.zero_grad()
            loss = loss_fn(model(bx), by)
            loss.backward()
            opt.step()
    model.eval()
    return model


def predict_deep_classifier(model, X_test):
    with torch.no_grad():
        return torch.softmax(model(torch.tensor(X_test, dtype=torch.float32)), dim=1).numpy()


def load_all_eegmat_raw():
    raw_map = {}
    for s in range(36):
        r1 = mne.io.read_raw_edf(os.path.join(EEGMAT_DIR, f"Subject{s:02d}_1.edf"), preload=True, verbose=False)
        r2 = mne.io.read_raw_edf(os.path.join(EEGMAT_DIR, f"Subject{s:02d}_2.edf"), preload=True, verbose=False)
        eeg_idx = [r1.ch_names.index(c) for c in EEG_19]
        ecg_idx = r1.ch_names.index("ECG ECG")
        raw_map[s] = {
            "rest_eeg_500": r1.get_data(picks=eeg_idx) * 1e6,
            "rest_ecg_500": r1.get_data(picks=[ecg_idx])[0] * 1e3,
            "task_eeg_500": r2.get_data(picks=eeg_idx) * 1e6,
            "task_ecg_500": r2.get_data(picks=[ecg_idx])[0] * 1e3,
        }
    return raw_map


def prepare_eegmat_subject(raw_d, fault_rate=0.0, fault_mode="mixed", real_templates=None, seed=42):
    rng = np.random.default_rng(seed)
    re_500, rc_500 = raw_d["rest_eeg_500"], raw_d["rest_ecg_500"]
    te_500, tc_500 = raw_d["task_eeg_500"], raw_d["task_ecg_500"]
    ft_idx = [EEG_19.index(c) for c in FRONTO_TEMP_19]

    re_eval = re_500[:, 28 * 500:80 * 500].copy()
    rc_eval = rc_500[28 * 500:80 * 500].copy()
    te_eval = te_500[:, 10 * 500:62 * 500].copy()
    tc_eval = tc_500[10 * 500:62 * 500].copy()

    if fault_rate > 0.0:
        re_eval, rc_eval = inject_realistic_stream_faults(
            re_eval, rc_eval, 500.0, 500.0, rng, fault_rate, fault_mode, real_templates, ft_idx
        )
        te_eval, tc_eval = inject_realistic_stream_faults(
            te_eval, tc_eval, 500.0, 500.0, rng, fault_rate, fault_mode, real_templates, ft_idx
        )

    sos_aa = signal.butter(4, 95.0, btype="low", fs=500.0, output="sos")
    sos_bp = signal.butter(4, [1.0, 40.0], btype="bandpass", fs=250.0, output="sos")
    sos_ecg = signal.butter(3, [5.0, 25.0], btype="bandpass", fs=500.0, output="sos")

    def proc(e500, c500):
        e250 = stateful_sosfilt(sos_aa, e500)[:, ::2]
        return stateful_sosfilt(sos_bp, e250), stateful_sosfilt(sos_ecg, c500)

    return {
        "cal": proc(re_500[:, :28 * 500], rc_500[:28 * 500]),
        "low": proc(re_eval, rc_eval),
        "high": proc(te_eval, tc_eval),
    }


def build_eegmat_representations(streams):
    fs = 250.0
    wlen = 1000
    eeg_cal, ecg_cal = streams["cal"]

    fr_idx = [EEG_19.index(c) for c in FRONTAL_19]
    ft_idx = [EEG_19.index(c) for c in FRONTO_TEMP_19]
    pa_idx = [EEG_19.index(c) for c in PARIETAL_19]
    ce_idx = [EEG_19.index(c) for c in CENTRAL_19]
    oc_idx = [EEG_19.index(c) for c in OCCIPITAL_19]
    core_idx = [EEG_19.index(c) for c in CORE_11]
    fz_idx = EEG_19.index("EEG Fz")
    cz_idx = EEG_19.index("EEG Cz")

    iaf = estimate_resting_iaf(eeg_cal, oc_idx + pa_idx, fs=fs)
    subbands = get_iaf_subbands(iaf)
    fixed_bands = [(4.0, 8.0), (8.0, 13.0), (13.0, 20.0), (20.0, 27.5)]
    soss_iaf = [signal.butter(4, [b0, b1], btype="bandpass", fs=fs, output="sos") for b0, b1 in subbands]
    soss_fix = [signal.butter(4, [b0, b1], btype="bandpass", fs=fs, output="sos") for b0, b1 in fixed_bands]

    eeg_cal_car = eeg_cal - eeg_cal.mean(axis=0, keepdims=True)
    n_cal_w = eeg_cal_car.shape[1] // wlen

    cal_covs_19 = [spd_cov(eeg_cal_car[:, i * wlen:(i + 1) * wlen], shrink=0.10) for i in range(n_cal_w)]
    R19_inv_sqrt = np.real(fractional_matrix_power(np.mean(cal_covs_19, axis=0), -0.5))
    cal_covs_11 = [spd_cov(eeg_cal_car[core_idx, i * wlen:(i + 1) * wlen], shrink=0.12) for i in range(n_cal_w)]
    R11_inv_sqrt = np.real(fractional_matrix_power(np.mean(cal_covs_11, axis=0), -0.5))

    dsbn_vecs = [spd_log_vech(R11_inv_sqrt @ c @ R11_inv_sqrt, full_upper=True) for c in cal_covs_11]
    dsbn_disp = float(np.sqrt(np.mean(np.sum(np.array(dsbn_vecs) ** 2, axis=1))) + 1e-4)

    def fit_sl_bank(soss_bank):
        S_inv_list, sc_stats = [], []
        for sos in soss_bank:
            eb = stateful_sosfilt(sos, eeg_cal_car)
            scs, shs = [], []
            for i in range(n_cal_w):
                ls, S = sl_plus_decompose(spd_cov(eb[core_idx, i * wlen:(i + 1) * wlen], shrink=0.12))
                scs.append(ls); shs.append(S)
            _, S_inv = sl_plus_karcher_mean(shs)
            S_inv_list.append(S_inv)
            sc_stats.append((float(np.mean(scs)), float(np.std(scs) + 0.08)))
        return S_inv_list, sc_stats

    S_inv_iaf, sc_iaf = fit_sl_bank(soss_iaf)
    S_inv_fix, sc_fix = fit_sl_bank(soss_fix)

    def roi_logpow(ew_c, bands_use):
        f, psd = signal.welch(ew_c, fs=fs, nperseg=500, axis=-1)
        feats = []
        for b0, b1 in bands_use:
            m = (f >= b0) & (f <= b1)
            lp = np.log10(np.trapezoid(psd[:, m], f[m], axis=-1) + 1e-8)
            feats.extend([lp[fr_idx].mean(), lp[pa_idx].mean(), lp[ce_idx].mean(), lp[oc_idx].mean()])
        th_f, al_p, be_f, al_o, th_o, be_o = feats[0], feats[5], feats[8], feats[7], feats[3], feats[11]
        feats.extend([th_f - al_p, be_f - al_p, (th_o + al_o) - be_o])
        return np.array(feats)

    roi_cal_iaf = np.array([roi_logpow(eeg_cal_car[:, i * wlen:(i + 1) * wlen], subbands) for i in range(n_cal_w)])
    roi_mu_iaf, roi_sd_iaf = roi_cal_iaf.mean(axis=0), roi_cal_iaf.std(axis=0) + 0.06
    roi_cal_fix = np.array([roi_logpow(eeg_cal_car[:, i * wlen:(i + 1) * wlen], fixed_bands) for i in range(n_cal_w)])
    roi_mu_fix, roi_sd_fix = roi_cal_fix.mean(axis=0), roi_cal_fix.std(axis=0) + 0.06

    _, nn_cal, _ = signed_r_peaks_and_sqi(ecg_cal, fs=500.0)
    hr_mu = 60000.0 / np.mean(nn_cal) if len(nn_cal) >= 4 else 72.0
    hr_sd = max(float(np.std(60000.0 / nn_cal)), 3.0) if len(nn_cal) >= 4 else 4.0
    rmssd_base = float(np.log(np.sqrt(np.mean(np.diff(nn_cal) ** 2)) + 1.0)) if len(nn_cal) >= 5 else 3.4

    out = {
        "qfsc_fast": [], "qfsc_slow": [], "qfsc_slow_raw": [],
        "qfsc_fixband_fast": [], "qfsc_no_calib_fast": [],
        "sqi": [], "y": [],
        "single_fz": [], "fbcsp_covs": [], "mdm_covs": [],
        "ea_tslr": [], "spd_dsbn": [], "naive_early": [],
        "raw_dl": [], "ea_dl": [], "det_check_errors": [],
    }

    eval_s250 = int(12 * fs)
    eval_s500 = int(12 * 500)

    for label, key in [(0, "low"), (1, "high")]:
        eeg_full, ecg_full = streams[key]
        eb_iaf_full = [stateful_sosfilt(sos, eeg_full) for sos in soss_iaf]
        eb_fix_full = [stateful_sosfilt(sos, eeg_full) for sos in soss_fix]

        for wi in range(10):
            s0, s1 = eval_s250 + wi * wlen, eval_s250 + (wi + 1) * wlen
            ew_raw = eeg_full[:, s0:s1]
            e1_500 = eval_s500 + (wi + 1) * 2000
            ecw_fast = ecg_full[e1_500 - int(10 * 500):e1_500]
            ecw_slow = ecg_full[e1_500 - int(16 * 500):e1_500]

            valid = detect_bad_channels(ew_raw, coords=COORDS_19)
            ew_car = interpolate_and_car(ew_raw, valid, coords=COORDS_19)
            q_eeg, _ = compute_eeg_sqi(ew_raw, ew_car, valid, fs=fs, emg_chs=ft_idx)

            f_fz, psd_fz = signal.welch(ew_raw[fz_idx], fs=fs, nperseg=500)
            fz_bp = [np.log10(np.trapezoid(psd_fz[(f_fz >= b0) & (f_fz <= b1)], f_fz[(f_fz >= b0) & (f_fz <= b1)]) + 1e-8)
                     for b0, b1 in [(4, 8), (8, 13), (13, 20), (20, 30)]]
            out["single_fz"].append(np.array(fz_bp + [np.log10(np.var(ew_raw[fz_idx]) + 1e-8)]))

            out["fbcsp_covs"].append([spd_cov(eb_fix_full[bi][core_idx, s0:s1], shrink=0.12) for bi in range(4)])
            C_bb_raw = spd_cov(ew_raw[core_idx] - ew_raw[core_idx].mean(axis=0, keepdims=True), shrink=0.12)
            out["mdm_covs"].append(R11_inv_sqrt @ C_bb_raw @ R11_inv_sqrt)

            C_bb_car = spd_cov(ew_car[core_idx], shrink=0.12)
            v_ea = spd_log_vech(R11_inv_sqrt @ C_bb_car @ R11_inv_sqrt, full_upper=True)
            out["ea_tslr"].append(v_ea)
            out["spd_dsbn"].append(v_ea / dsbn_disp)

            ew_zn = (ew_raw - ew_raw.mean(axis=1, keepdims=True)) / (ew_raw.std(axis=1, keepdims=True) + 1e-5)
            ew_ea19 = R19_inv_sqrt @ (ew_raw - ew_raw.mean(axis=0, keepdims=True))
            ew_ea19 = ew_ea19 / (np.std(ew_ea19, axis=1, keepdims=True) + 1e-5)
            out["raw_dl"].append(ew_zn.astype(np.float32))
            out["ea_dl"].append(ew_ea19.astype(np.float32))

            f_n, psd_n = signal.welch(ew_raw, fs=fs, nperseg=500, axis=-1)
            bp_n = [np.log10(np.trapezoid(psd_n[:, (f_n >= b0) & (f_n <= b1)], f_n[(f_n >= b0) & (f_n <= b1)], axis=-1) + 1e-8)
                    for b0, b1 in [(4, 8), (8, 13), (13, 30), (30, 40)]]
            _, nn_n, _ = signed_r_peaks_and_sqi(ecw_slow, fs=500.0)
            hr_n = 60000.0 / np.mean(nn_n) if len(nn_n) >= 2 else 0.0
            rm_n = np.sqrt(np.mean(np.diff(nn_n) ** 2)) if len(nn_n) >= 3 else 0.0
            out["naive_early"].append(np.concatenate(bp_n + [np.array([hr_n / 100.0, rm_n / 50.0])]))

            # Upgrade 1: Full 4-band SL+(11) upper-triangular tangent shape + scale!
            raw_roi_iaf = roi_logpow(ew_car, subbands)
            z_roi_iaf = np.clip((raw_roi_iaf - roi_mu_iaf) / roi_sd_iaf, -4.0, 4.0)
            raw_roi_fix = roi_logpow(ew_car, fixed_bands)
            z_roi_fix = np.clip((raw_roi_fix - roi_mu_fix) / roi_sd_fix, -4.0, 4.0)

            ts_iaf, ts_fix, ts_nocal = [], [], []
            for bi in range(4):
                eb_w = interpolate_and_car(eb_iaf_full[bi][:, s0:s1], valid, coords=COORDS_19)
                ls, S_mat = sl_plus_decompose(spd_cov(eb_w[core_idx], shrink=0.12))
                z_ls = np.clip((ls - sc_iaf[bi][0]) / sc_iaf[bi][1], -4.0, 4.0)
                S_al = S_inv_iaf[bi] @ S_mat @ S_inv_iaf[bi]
                out["det_check_errors"].append(abs(float(np.linalg.slogdet(S_al)[1])))
                ts_iaf.append(np.concatenate([[z_ls], spd_log_vech(S_al, full_upper=True)]))
                ts_nocal.append(np.concatenate([[ls], spd_log_vech(S_mat, full_upper=True)]))

                eb_wf = interpolate_and_car(eb_fix_full[bi][:, s0:s1], valid, coords=COORDS_19)
                ls_f, S_f = sl_plus_decompose(spd_cov(eb_wf[core_idx], shrink=0.12))
                z_ls_f = np.clip((ls_f - sc_fix[bi][0]) / sc_fix[bi][1], -4.0, 4.0)
                S_alf = S_inv_fix[bi] @ S_f @ S_inv_fix[bi]
                ts_fix.append(np.concatenate([[z_ls_f], spd_log_vech(S_alf, full_upper=True)]))

            out["qfsc_fast"].append(np.concatenate([z_roi_iaf] + ts_iaf))
            out["qfsc_fixband_fast"].append(np.concatenate([z_roi_fix] + ts_fix))
            out["qfsc_no_calib_fast"].append(np.concatenate([raw_roi_fix] + ts_nocal))

            # Upgrade 2: Separate SQI-guarded slow vector (for QFSC_Safe) vs un-guarded raw slow vector (for SQI-blind QMF/TrustedDirichlet)
            pks_s, nn_s, q_s = signed_r_peaks_and_sqi(ecw_slow, fs=500.0)
            _, nn_f, q_f = signed_r_peaks_and_sqi(ecw_fast, fs=500.0)
            q_ecg = float(min(q_f, q_s))

            # Raw un-guarded cardiac features (what SQI-blind fusion sees when ECG drops out!)
            hr_raw = (60000.0 / np.mean(nn_f)) if len(nn_f) >= 2 else 0.0
            rm_raw = float(np.log(np.sqrt(np.mean(np.diff(nn_s) ** 2)) + 1.0)) if len(nn_s) >= 3 else 0.0
            z_hr_raw = float(np.clip((hr_raw - hr_mu) / hr_sd, -6.0, 6.0))
            d_rm_raw = float(np.clip(-(rm_raw - rmssd_base), -5.0, 5.0))
            bhc_raw = float(np.clip(float(z_roi_iaf[-3]) * (0.5 * z_hr_raw + 0.5 * d_rm_raw), -6.0, 6.0))
            eeg_16s_fzcz = eeg_full[[fz_idx, cz_idx], s1 - int(16 * fs):s1]
            _, hep_raw = compute_slow_hep_and_bhc(eeg_16s_fzcz, ecw_slow, pks_s, float(z_roi_iaf[-3]), z_hr_raw, d_rm_raw, 1.0 if len(pks_s) >= 5 else 0.0, fs_eeg=fs)
            out["qfsc_slow_raw"].append(np.array([z_hr_raw, d_rm_raw, bhc_raw, hep_raw]))

            if q_ecg < 0.45:
                out["qfsc_slow"].append(np.array([0.0, 0.0, 0.0, 0.0]))
            else:
                z_hr = float(np.clip((hr_raw - hr_mu) / hr_sd, -4.0, 4.0))
                d_rmssd = float(np.clip(-(rm_raw - rmssd_base), -3.0, 3.0))
                bhc, hep_amp = compute_slow_hep_and_bhc(eeg_16s_fzcz, ecw_slow, pks_s, float(z_roi_iaf[-3]), z_hr, d_rmssd, q_ecg, fs_eeg=fs)
                out["qfsc_slow"].append(np.array([z_hr, d_rmssd, bhc, hep_amp]))

            out["sqi"].append(np.array([q_eeg, q_ecg]))
            out["y"].append(label)

    for k in out:
        if k not in ("fbcsp_covs", "det_check_errors"):
            out[k] = np.array(out[k])
    return out


def fit_loso_clean_models(clean_bundles, subject_ids, include_deep=True):
    """Train all LOSO source models + source-CV Dirichlet priors strictly on CLEAN source subjects."""
    fitted = {}
    for te in subject_ids:
        tr_ids = [s for s in subject_ids if s != te]
        y_tr = np.concatenate([clean_bundles[s]["y"] for s in tr_ids])
        groups_tr = np.concatenate([np.full(len(clean_bundles[s]["y"]), s) for s in tr_ids])
        Q_tr = np.vstack([clean_bundles[s]["sqi"] for s in tr_ids])

        def fit_lr(fk, C=0.05, wcol=None):
            Xtr = np.vstack([clean_bundles[s][fk] for s in tr_ids])
            sc = StandardScaler().fit(Xtr)
            sw = np.maximum(Q_tr[:, wcol], 0.05) if wcol is not None else None
            clf = LogisticRegression(C=C, class_weight="balanced", max_iter=800).fit(sc.transform(Xtr), y_tr, sample_weight=sw)
            return (sc, clf)

        # Learn prior_alphas strictly via 5-fold GroupKFold on source subjects (zero target leakage!)
        Xf_all = np.vstack([clean_bundles[s]["qfsc_fast"] for s in tr_ids])
        Xs_all = np.vstack([clean_bundles[s]["qfsc_slow"] for s in tr_ids])
        oof_pf = np.zeros((len(y_tr), 2))
        oof_ps = np.zeros((len(y_tr), 2))
        gkf = GroupKFold(n_splits=min(5, len(tr_ids)))
        for gi_tr, gi_va in gkf.split(Xf_all, y_tr, groups_tr):
            scf_g = StandardScaler().fit(Xf_all[gi_tr])
            scs_g = StandardScaler().fit(Xs_all[gi_tr])
            cf_g = LogisticRegression(C=0.05, class_weight="balanced", max_iter=500).fit(scf_g.transform(Xf_all[gi_tr]), y_tr[gi_tr])
            cs_g = LogisticRegression(C=0.25, class_weight="balanced", max_iter=500).fit(scs_g.transform(Xs_all[gi_tr]), y_tr[gi_tr])
            oof_pf[gi_va] = cf_g.predict_proba(scf_g.transform(Xf_all[gi_va]))
            oof_ps[gi_va] = cs_g.predict_proba(scs_g.transform(Xs_all[gi_va]))
        source_priors = fit_source_evidential_priors([oof_pf, oof_ps], y_tr)

        fold_m = {
            "single_fz": fit_lr("single_fz", 0.50),
            "ea_tslr": fit_lr("ea_tslr", 0.10),
            "spd_dsbn": fit_lr("spd_dsbn", 0.10),
            "naive_early": fit_lr("naive_early", 0.20),
            "qfsc_fast": fit_lr("qfsc_fast", 0.05, 0),
            "qfsc_slow": fit_lr("qfsc_slow", 0.25, 1),
            "qfsc_slow_raw": fit_lr("qfsc_slow_raw", 0.25, None),
            "qfsc_fixband_fast": fit_lr("qfsc_fixband_fast", 0.05, 0),
            "qfsc_no_calib_fast": fit_lr("qfsc_no_calib_fast", 0.05, None),
            "fbcsp": FBCSPLDA(n_components=4).fit([c for s in tr_ids for c in clean_bundles[s]["fbcsp_covs"]], y_tr),
            "mdm": RiemannianMDM().fit(np.vstack([clean_bundles[s]["mdm_covs"] for s in tr_ids]), y_tr),
            "source_priors": source_priors,
        }
        if include_deep:
            Xdl_raw = np.vstack([clean_bundles[s]["raw_dl"] for s in tr_ids])
            Xdl_ea = np.vstack([clean_bundles[s]["ea_dl"] for s in tr_ids])
            fold_m["eegnet_uncal"] = fit_deep_classifier(CompactEEGNet, Xdl_raw, y_tr, n_classes=2, epochs=22, seed=42 + te)
            fold_m["ea_eegnet"] = fit_deep_classifier(CompactEEGNet, Xdl_ea, y_tr, n_classes=2, epochs=22, seed=42 + te)
            fold_m["ea_shallow"] = fit_deep_classifier(ShallowConvNet, Xdl_ea, y_tr, n_classes=2, epochs=22, seed=42 + te)
            fold_m["ea_mstcn"] = fit_deep_classifier(MultiScaleTCNAttn, Xdl_ea, y_tr, n_classes=2, epochs=22, seed=42 + te)
        fitted[te] = fold_m
    return fitted


def eval_frozen_loso(fitted_models, test_bundles, subject_ids, include_deep=True, cached_deep_models=None):
    model_names = [
        "SingleCh_Fz", "FBCSP_LDA", "Riemannian_MDM", "Resting_EA_TSLR", "SPD_DSBN_TSLR",
        "Naive_EarlyConcat", "QMF_Dynamic", "Trusted_Dirichlet_Evidential",
        "QFSC_LinearMargin_SQI", "QFSC_Safe_Ours"
    ]
    deep_names = ["EEGNet_Uncalib", "Resting_EA_EEGNet", "Resting_EA_ShallowConvNet", "MultiScale_TCN_Attn"]
    if include_deep:
        model_names += deep_names

    per_subj = {m: [] for m in model_names}
    decoded_trajs = {}

    for te in subject_ids:
        fm = fitted_models[te]
        tb = test_bundles[te]
        y_te = tb["y"]
        Q_te = tb["sqi"]

        def pred_lr(mkey, fk, logits=False):
            sc, clf = fm[mkey]
            Xs = sc.transform(tb[fk])
            p = clf.predict_proba(Xs)
            if logits:
                d = clf.decision_function(Xs)
                return p, np.column_stack([-0.5 * d, 0.5 * d])
            return p

        per_subj["SingleCh_Fz"].append(evaluate_predictions(y_te, pred_lr("single_fz", "single_fz")))
        per_subj["Resting_EA_TSLR"].append(evaluate_predictions(y_te, pred_lr("ea_tslr", "ea_tslr")))
        per_subj["SPD_DSBN_TSLR"].append(evaluate_predictions(y_te, pred_lr("spd_dsbn", "spd_dsbn")))
        per_subj["Naive_EarlyConcat"].append(evaluate_predictions(y_te, pred_lr("naive_early", "naive_early")))
        per_subj["FBCSP_LDA"].append(evaluate_predictions(y_te, fm["fbcsp"].predict_proba(tb["fbcsp_covs"])))
        per_subj["Riemannian_MDM"].append(evaluate_predictions(y_te, fm["mdm"].predict_proba(tb["mdm_covs"])))

        pf, lg_f = pred_lr("qfsc_fast", "qfsc_fast", logits=True)
        ps_sqi, lg_s_sqi = pred_lr("qfsc_slow", "qfsc_slow", logits=True)
        _, lg_s_raw = pred_lr("qfsc_slow_raw", "qfsc_slow_raw", logits=True)

        # SQI-blind fusion baselines consume raw un-gated slow cardiac logits!
        p_qmf = fuse_qmf_energy([lg_f, lg_s_raw])
        p_dir = fuse_dirichlet_evidential([lg_f, lg_s_raw], sqi_matrix=None)

        # QFSC-Safe (Ours): Source-CV Reliability Priors + Biophysical SQI-Gated Dirichlet Subjective-Logic Fusion!
        priors = fm["source_priors"]
        p_lin = fuse_qfsc_sqi_confidence([pf, ps_sqi], Q_te, prior_alphas=tuple(priors), tau_list=(0.12, 0.25))
        p_ours = fuse_dirichlet_evidential([lg_f, lg_s_sqi], sqi_matrix=Q_te, tau_list=(0.12, 0.25), prior_alphas=priors, temp=0.85)

        per_subj["QMF_Dynamic"].append(evaluate_predictions(y_te, p_qmf))
        per_subj["Trusted_Dirichlet_Evidential"].append(evaluate_predictions(y_te, p_dir))
        per_subj["QFSC_LinearMargin_SQI"].append(evaluate_predictions(y_te, p_lin))
        per_subj["QFSC_Safe_Ours"].append(evaluate_predictions(y_te, p_ours))

        decoded_trajs[te] = {"res_load": (p_ours[:, 1] - y_te.astype(float)).tolist(), "sqi": Q_te.tolist()}

        if include_deep:
            per_subj["EEGNet_Uncalib"].append(evaluate_predictions(y_te, predict_deep_classifier(fm["eegnet_uncal"], tb["raw_dl"])))
            per_subj["Resting_EA_EEGNet"].append(evaluate_predictions(y_te, predict_deep_classifier(fm["ea_eegnet"], tb["ea_dl"])))
            per_subj["Resting_EA_ShallowConvNet"].append(evaluate_predictions(y_te, predict_deep_classifier(fm["ea_shallow"], tb["ea_dl"])))
            per_subj["MultiScale_TCN_Attn"].append(evaluate_predictions(y_te, predict_deep_classifier(fm["ea_mstcn"], tb["ea_dl"])))

    agg = {}
    ours_aucs = [x["auroc"] for x in per_subj["QFSC_Safe_Ours"]]
    ours_accs = [x["acc"] for x in per_subj["QFSC_Safe_Ours"]]
    comp_auroc, comp_acc = {}, {}

    for m, mlist in per_subj.items():
        accs = [x["acc"] for x in mlist]
        f1s = [x["macro_f1"] for x in mlist]
        aucs = [x["auroc"] for x in mlist]
        eces = [x["ece"] for x in mlist]
        agg[m] = {
            "acc_mean": round(float(np.mean(accs)), 4),
            "acc_std": round(float(np.std(accs)), 4),
            "acc_ci95": bootstrap_ci(accs),
            "macro_f1_mean": round(float(np.mean(f1s)), 4),
            "macro_f1_std": round(float(np.std(f1s)), 4),
            "auroc_mean": round(float(np.mean(aucs)), 4),
            "auroc_std": round(float(np.std(aucs)), 4),
            "auroc_ci95": bootstrap_ci(aucs),
            "ece_mean": round(float(np.mean(eces)), 4),
            "per_subject_acc": [round(x, 4) for x in accs],
            "per_subject_auroc": [round(x, 4) for x in aucs],
        }
        if m != "QFSC_Safe_Ours":
            comp_auroc[m] = aucs
            comp_acc[m] = accs

    if cached_deep_models is not None and not include_deep:
        for dm in deep_names:
            if dm in cached_deep_models:
                agg[dm] = cached_deep_models[dm]
                if "per_subject_auroc" in cached_deep_models[dm]:
                    comp_auroc[dm] = cached_deep_models[dm]["per_subject_auroc"]
                    comp_acc[dm] = cached_deep_models[dm]["per_subject_acc"]

    return {
        "models": agg,
        "wilcoxon_holm_vs_ours_auroc": paired_stats_with_holm(ours_aucs, comp_auroc),
        "wilcoxon_holm_vs_ours_acc": paired_stats_with_holm(ours_accs, comp_acc),
        "decoded_trajs": decoded_trajs,
    }


def eval_m3_ablations_frozen(fitted_models, test_bundles, subject_ids):
    variants = [
        "1_Full_QFSC_Safe_Ours",
        "2_wo_SLPlus_ScaleShape_BroadbandEA",
        "3_wo_RestingCalibration_Uncalibrated",
        "4_wo_IAF_FixedBands",
        "5_FastEEG_Only_wo_SlowCardiacBHC",
        "6_SlowCardiac_Only_wo_FastEEG",
        "7_StaticEqualLateFusion_wo_SQIGate",
        "8_SingleElectrode_Fz_wo_MultiChROI",
    ]
    scores = {v: [] for v in variants}
    for te in subject_ids:
        fm = fitted_models[te]
        tb = test_bundles[te]
        y_te = tb["y"]
        Q_te = tb["sqi"]
        priors = fm["source_priors"]

        def plg(mk, fk):
            sc, clf = fm[mk]
            Xs = sc.transform(tb[fk])
            d = clf.decision_function(Xs)
            return clf.predict_proba(Xs), np.column_stack([-0.5 * d, 0.5 * d])

        pf, lg_f = plg("qfsc_fast", "qfsc_fast")
        ps, lg_s = plg("qfsc_slow", "qfsc_slow")
        ps_raw, _ = plg("qfsc_slow_raw", "qfsc_slow_raw")
        _, lg_bb = plg("ea_tslr", "ea_tslr")
        _, lg_nc = plg("qfsc_no_calib_fast", "qfsc_no_calib_fast")
        _, lg_fx = plg("qfsc_fixband_fast", "qfsc_fixband_fast")
        pf_fz, _ = plg("single_fz", "single_fz")

        scores["1_Full_QFSC_Safe_Ours"].append(evaluate_predictions(y_te, fuse_dirichlet_evidential([lg_f, lg_s], Q_te, (0.12, 0.25), priors, temp=0.85)))
        scores["2_wo_SLPlus_ScaleShape_BroadbandEA"].append(evaluate_predictions(y_te, fuse_dirichlet_evidential([lg_bb, lg_s], Q_te, (0.12, 0.25), priors, temp=0.85)))
        scores["3_wo_RestingCalibration_Uncalibrated"].append(evaluate_predictions(y_te, fuse_dirichlet_evidential([lg_nc, lg_s], Q_te, (0.12, 0.25), priors, temp=0.85)))
        scores["4_wo_IAF_FixedBands"].append(evaluate_predictions(y_te, fuse_dirichlet_evidential([lg_fx, lg_s], Q_te, (0.12, 0.25), priors, temp=0.85)))
        scores["5_FastEEG_Only_wo_SlowCardiacBHC"].append(evaluate_predictions(y_te, pf))
        scores["6_SlowCardiac_Only_wo_FastEEG"].append(evaluate_predictions(y_te, ps))
        scores["7_StaticEqualLateFusion_wo_SQIGate"].append(evaluate_predictions(y_te, 0.5 * pf + 0.5 * ps_raw))
        scores["8_SingleElectrode_Fz_wo_MultiChROI"].append(evaluate_predictions(y_te, pf_fz))

    return {
        v: {
            "acc_mean": round(float(np.mean([x["acc"] for x in ml])), 4),
            "macro_f1_mean": round(float(np.mean([x["macro_f1"] for x in ml])), 4),
            "auroc_mean": round(float(np.mean([x["auroc"] for x in ml])), 4),
            "ece_mean": round(float(np.mean([x["ece"] for x in ml])), 4),
        }
        for v, ml in scores.items()
    }


def run_within_subject_block_cv(bundles, subject_ids):
    """Guarded Contiguous Temporal Block-CV with 12s (3-window) guard gap preventing ANY slow-ECG buffer overlap!"""
    res = {k: [] for k in ["SingleCh_Fz", "Resting_EA_TSLR", "Naive_EarlyConcat", "QMF_Dynamic", "QFSC_Safe_Ours"]}
    for s in subject_ids:
        b = bundles[s]
        # Block A: windows [0..2] (Low) & [10..12] (High); 12s guard gap [3..5] & [13..15]; Block B: [6..9] (Low) & [16..19] (High)
        blk_a = np.array([0, 1, 2, 10, 11, 12])
        blk_b = np.array([6, 7, 8, 9, 16, 17, 18, 19])
        eval_idx = np.concatenate([blk_a, blk_b])
        fold_probs = {k: np.zeros((20, 2)) for k in res}
        for tr_idx, te_idx in [(blk_a, blk_b), (blk_b, blk_a)]:
            y_tr = b["y"][tr_idx]
            for k_f, fk in [("SingleCh_Fz", "single_fz"), ("Resting_EA_TSLR", "ea_tslr"), ("Naive_EarlyConcat", "naive_early")]:
                sc = StandardScaler().fit(b[fk][tr_idx])
                clf = LogisticRegression(C=0.25, class_weight="balanced", max_iter=500).fit(sc.transform(b[fk][tr_idx]), y_tr)
                fold_probs[k_f][te_idx] = clf.predict_proba(sc.transform(b[fk][te_idx]))

            scf = StandardScaler().fit(b["qfsc_fast"][tr_idx])
            scs = StandardScaler().fit(b["qfsc_slow"][tr_idx])
            cf = LogisticRegression(C=0.10, class_weight="balanced", max_iter=500).fit(scf.transform(b["qfsc_fast"][tr_idx]), y_tr)
            cs = LogisticRegression(C=0.30, class_weight="balanced", max_iter=500).fit(scs.transform(b["qfsc_slow"][tr_idx]), y_tr)
            df = cf.decision_function(scf.transform(b["qfsc_fast"][te_idx]))
            ds = cs.decision_function(scs.transform(b["qfsc_slow"][te_idx]))
            lg_f = np.column_stack([-0.5 * df, 0.5 * df])
            lg_s = np.column_stack([-0.5 * ds, 0.5 * ds])
            fold_probs["QMF_Dynamic"][te_idx] = fuse_qmf_energy([lg_f, lg_s])
            fold_probs["QFSC_Safe_Ours"][te_idx] = fuse_dirichlet_evidential([lg_f, lg_s], b["sqi"][te_idx], (0.12, 0.25), (1.0, 1.0), temp=0.85)
        for k in res:
            res[k].append(evaluate_predictions(b["y"][eval_idx], fold_probs[k][eval_idx]))

    return {
        k: {
            "acc_mean": round(float(np.mean([x["acc"] for x in v])), 4),
            "macro_f1_mean": round(float(np.mean([x["macro_f1"] for x in v])), 4),
            "auroc_mean": round(float(np.mean([x["auroc"] for x in v])), 4),
            "ece_mean": round(float(np.mean([x["ece"] for x in v])), 4),
        }
        for k, v in res.items()
    }


def profile_single_step_latency_and_geometry(sample_raw, sample_bundle):
    """Profile true 1s-hop streaming latency with ALL 4 IAF sub-bands + full_upper=True SL+(11) tangent geometry."""
    fs = 250.0
    sos_aa = signal.butter(4, 95.0, btype="low", fs=500.0, output="sos")
    sos_bp = signal.butter(4, [1.0, 40.0], btype="bandpass", fs=250.0, output="sos")
    soss_iaf = [signal.butter(4, [b0, b1], btype="bandpass", fs=fs, output="sos") for b0, b1 in get_iaf_subbands(10.0)]
    S_inv = np.eye(11)
    core_idx = [EEG_19.index(c) for c in CORE_11]
    ft_idx = [EEG_19.index(c) for c in FRONTO_TEMP_19]

    hop_eeg_500 = sample_raw["task_eeg_500"][:, :500]
    ring_eeg_250 = np.zeros((19, 1000), dtype=np.float64)
    ring_bands_250 = [np.zeros((19, 1000), dtype=np.float64) for _ in range(4)]
    chunk_ecg_500 = sample_raw["task_ecg_500"][:8000]

    zi_aa = signal.sosfilt_zi(sos_aa)[:, None, :] * hop_eeg_500[None, :, 0:1]
    zi_bp = signal.sosfilt_zi(sos_bp)[:, None, :] * hop_eeg_500[None, :, 0:1]
    zi_b = [signal.sosfilt_zi(soss_iaf[b])[:, None, :] * hop_eeg_500[None, :, 0:1] for b in range(4)]

    times_ms = []
    for _ in range(250):
        t0 = time.perf_counter()
        e_aa, zi_aa = signal.sosfilt(sos_aa, hop_eeg_500, axis=1, zi=zi_aa)
        e_250 = e_aa[:, ::2]
        e_bp, zi_bp = signal.sosfilt(sos_bp, e_250, axis=1, zi=zi_bp)
        ring_eeg_250[:, :-250] = ring_eeg_250[:, 250:]
        ring_eeg_250[:, -250:] = e_bp

        valid = detect_bad_channels(ring_eeg_250, coords=COORDS_19)
        ew_car = interpolate_and_car(ring_eeg_250, valid, coords=COORDS_19)
        q_eeg, _ = compute_eeg_sqi(ring_eeg_250, ew_car, valid, fs=fs, emg_chs=ft_idx)
        for bi in range(4):
            eb_hop, zi_b[bi] = signal.sosfilt(soss_iaf[bi], e_bp, axis=1, zi=zi_b[bi])
            ring_bands_250[bi][:, :-250] = ring_bands_250[bi][:, 250:]
            ring_bands_250[bi][:, -250:] = eb_hop
            _, Sm = sl_plus_decompose(spd_cov(ring_bands_250[bi][core_idx], shrink=0.12))
            _ = spd_log_vech(S_inv @ Sm @ S_inv, full_upper=True)
        _, _, q_ecg = signed_r_peaks_and_sqi(chunk_ecg_500, fs=500.0)
        _ = fuse_dirichlet_evidential([np.array([[-0.5, 0.5]]), np.array([[-0.3, 0.3]])], np.array([[q_eeg, q_ecg]]))
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    C_test = spd_cov(ew_car[core_idx], shrink=0.12)
    C_ref = spd_cov(sample_raw["rest_eeg_500"][core_idx, :1000], shrink=0.12)
    _, S_t = sl_plus_decompose(C_test)
    _, S_r = sl_plus_decompose(C_ref)
    Sr_inv = np.real(fractional_matrix_power(S_r, -0.5))
    sl_closure_err = abs(float(np.linalg.slogdet(Sr_inv @ S_t @ Sr_inv)[1]))

    U_t = (11.0 / np.trace(C_test)) * C_test
    U_r = (11.0 / np.trace(C_ref)) * C_ref
    Ur_inv = np.real(fractional_matrix_power(U_r, -0.5))
    unit_trace_leak_err = abs(float(np.trace(Ur_inv @ U_t @ Ur_inv)) - 11.0)

    return {
        "n_calls": 250,
        "n_subbands": 4,
        "full_upper_tangent": True,
        "streaming_hop_sec": 1.0,
        "window_sec": 4.0,
        "latency_mean_ms": round(float(np.mean(times_ms)), 3),
        "latency_median_ms": round(float(np.median(times_ms)), 3),
        "latency_p95_ms": round(float(np.percentile(times_ms, 95)), 3),
        "latency_p99_ms": round(float(np.percentile(times_ms, 99)), 3),
        "meets_sub_5ms_budget": bool(np.percentile(times_ms, 95) < 5.0),
        "sl_plus_max_logdet_error": float(max(sample_bundle["det_check_errors"] + [sl_closure_err])),
        "unit_trace_congruence_trace_drift": round(unit_trace_leak_err, 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-deep-cache", action="store_true", help="Reuse frozen PyTorch deep baseline JSON entries from prior run")
    args = ap.parse_args()
    t_global = time.time()

    cached_m1_unseen, cached_m1_full, cached_m4 = None, None, None
    if args.reuse_deep_cache:
        with open(os.path.join(RESULTS_DIR, "m1_eegmat_results.json"), "r", encoding="utf-8") as f:
            old_m1 = json.load(f)
            cached_m1_unseen = old_m1["unseen_cohort_n30_loso"]["models"]
            cached_m1_full = old_m1["full_cohort_N36_loso"]["models"]
        with open(os.path.join(RESULTS_DIR, "m4_stress_curves.json"), "r", encoding="utf-8") as f:
            cached_m4 = json.load(f)

    print("[1/5] Loading EEGMAT (N=36) & harvesting real BNCI artifact templates...", flush=True)
    real_templates = harvest_real_bnci_artifact_templates(BNCI_DIR, n_templates=24)
    raw_eegmat = load_all_eegmat_raw()

    clean_streams = {s: prepare_eegmat_subject(raw_eegmat[s], fault_rate=0.0, seed=100 + s) for s in range(36)}
    clean_bundles = {s: build_eegmat_representations(clean_streams[s]) for s in range(36)}
    stress30_streams = {
        s: prepare_eegmat_subject(raw_eegmat[s], fault_rate=0.30, fault_mode="mixed", real_templates=real_templates, seed=400 + s)
        for s in range(36)
    }
    stress30_bundles = {s: build_eegmat_representations(stress30_streams[s]) for s in range(36)}

    print("[2/5] Profiling 4-band full-upper 1s-hop streaming latency & SL+(d) closure...", flush=True)
    lat_geo = profile_single_step_latency_and_geometry(raw_eegmat[6], clean_bundles[6])
    with open(os.path.join(RESULTS_DIR, "latency_and_geometry_check.json"), "w", encoding="utf-8") as f:
        json.dump(lat_geo, f, indent=2)
    print("  Latency & Geometry:", lat_geo, flush=True)

    print("[3/5] Running Upgraded M1 (Unseen n=30, Full N=36, Guarded Block-CV)...", flush=True)
    unseen_30 = list(range(6, 36))
    full_36 = list(range(36))
    inc_deep = not args.reuse_deep_cache
    fitted_unseen30 = fit_loso_clean_models(clean_bundles, unseen_30, include_deep=inc_deep)
    fitted_full36 = fit_loso_clean_models(clean_bundles, full_36, include_deep=inc_deep)

    m1_unseen_clean = eval_frozen_loso(fitted_unseen30, clean_bundles, unseen_30, include_deep=inc_deep, cached_deep_models=cached_m1_unseen)
    m1_full_clean = eval_frozen_loso(fitted_full36, clean_bundles, full_36, include_deep=inc_deep, cached_deep_models=cached_m1_full)
    m1_block_cv = run_within_subject_block_cv(clean_bundles, unseen_30)

    decoded_stress_full = eval_frozen_loso(fitted_full36, stress30_bundles, full_36, include_deep=False)["decoded_trajs"]
    m1_payload = {
        "unseen_cohort_n30_loso": {k: v for k, v in m1_unseen_clean.items() if k != "decoded_trajs"},
        "full_cohort_N36_loso": {k: v for k, v in m1_full_clean.items() if k != "decoded_trajs"},
        "within_subject_block_cv_n30": m1_block_cv,
    }
    with open(os.path.join(RESULTS_DIR, "m1_eegmat_results.json"), "w", encoding="utf-8") as f:
        json.dump(m1_payload, f, indent=2)
    print(f"  M1 Unseen n=30 QFSC-Safe: Acc={m1_unseen_clean['models']['QFSC_Safe_Ours']['acc_mean']} | F1={m1_unseen_clean['models']['QFSC_Safe_Ours']['macro_f1_mean']} | AUROC={m1_unseen_clean['models']['QFSC_Safe_Ours']['auroc_mean']} | ECE={m1_unseen_clean['models']['QFSC_Safe_Ours']['ece_mean']}", flush=True)
    print(f"  M1 Full N=36   QFSC-Safe: Acc={m1_full_clean['models']['QFSC_Safe_Ours']['acc_mean']} | AUROC={m1_full_clean['models']['QFSC_Safe_Ours']['auroc_mean']}", flush=True)

    print("[4/5] Running Upgraded M3 (8-Variant Ablation) & M4 (0-40% Fault Stress with Fair Raw-ECG Baselines)...", flush=True)
    m3_ablation = {
        "clean": eval_m3_ablations_frozen(fitted_unseen30, clean_bundles, unseen_30),
        "stress_30pct": eval_m3_ablations_frozen(fitted_unseen30, stress30_bundles, unseen_30),
    }
    with open(os.path.join(RESULTS_DIR, "m3_ablations.json"), "w", encoding="utf-8") as f:
        json.dump(m3_ablation, f, indent=2)

    m4_curves = {"mixed_rate_sweep": {}, "per_mode_at_30pct": {}}
    key_m4_models = [
        "SingleCh_Fz", "Resting_EA_TSLR", "Resting_EA_EEGNet", "Naive_EarlyConcat",
        "QMF_Dynamic", "Trusted_Dirichlet_Evidential", "QFSC_LinearMargin_SQI", "QFSC_Safe_Ours"
    ]
    for rate in [0.0, 0.10, 0.20, 0.30, 0.40]:
        rkey = f"{int(rate*100)}pct"
        if rate == 0.0:
            b_use = clean_bundles
        elif rate == 0.30:
            b_use = stress30_bundles
        else:
            st_r = {
                s: prepare_eegmat_subject(raw_eegmat[s], fault_rate=rate, fault_mode="mixed", real_templates=real_templates, seed=int(rate * 1000) + s)
                for s in unseen_30
            }
            b_use = {s: build_eegmat_representations(st_r[s]) for s in unseen_30}
        res_r = eval_frozen_loso(fitted_unseen30, b_use, unseen_30, include_deep=inc_deep)["models"]
        row = {}
        for m in key_m4_models:
            if m == "Resting_EA_EEGNet" and args.reuse_deep_cache:
                row[m] = cached_m4["mixed_rate_sweep"][rkey][m]
            else:
                row[m] = {"acc": res_r[m]["acc_mean"], "macro_f1": res_r[m]["macro_f1_mean"], "auroc": res_r[m]["auroc_mean"], "ece": res_r[m]["ece_mean"]}
        m4_curves["mixed_rate_sweep"][rkey] = row

    for fmode in ["broadband_emg", "flatline_bridge", "aux_dropout"]:
        st_m = {
            s: prepare_eegmat_subject(raw_eegmat[s], fault_rate=0.30, fault_mode=fmode, real_templates=real_templates, seed=700 + s)
            for s in unseen_30
        }
        bm = {s: build_eegmat_representations(st_m[s]) for s in unseen_30}
        res_m = eval_frozen_loso(fitted_unseen30, bm, unseen_30, include_deep=inc_deep)["models"]
        row_m = {}
        for m in key_m4_models:
            if m == "Resting_EA_EEGNet" and args.reuse_deep_cache:
                row_m[m] = cached_m4["per_mode_at_30pct"][fmode][m]
            else:
                row_m[m] = {"acc": res_m[m]["acc_mean"], "macro_f1": res_m[m]["macro_f1_mean"], "auroc": res_m[m]["auroc_mean"]}
        m4_curves["per_mode_at_30pct"][fmode] = row_m

    with open(os.path.join(RESULTS_DIR, "m4_stress_curves.json"), "w", encoding="utf-8") as f:
        json.dump(m4_curves, f, indent=2)

    print("[5/5] Running Upgraded Symmetric-State M5 Closed-Loop Safe RL (full tau in {1..5} + Wilcoxon)...", flush=True)
    source_trajs = [decoded_stress_full[s] for s in range(0, 18)]
    heldout_trajs = [decoded_stress_full[s] for s in range(18, 36)]
    m5_cl = evaluate_controller_suite(source_trajs, heldout_trajs, seed=42)
    with open(os.path.join(RESULTS_DIR, "m5_closed_loop.json"), "w", encoding="utf-8") as f:
        json.dump(m5_cl, f, indent=2)
    print(f"  M5 Ours: Flow={m5_cl['main_comparison']['v2_UncertCQL_3LockShield_Ours']['flow_residence_mean']} | NES={m5_cl['main_comparison']['v2_UncertCQL_3LockShield_Ours']['neural_efficiency_mean']} | Osc={m5_cl['main_comparison']['v2_UncertCQL_3LockShield_Ours']['oscillation_rate_mean']} | FalseEsc={m5_cl['main_comparison']['v2_UncertCQL_3LockShield_Ours']['false_escalation_rate_mean']}", flush=True)
    print(f"ROUND 2 UPGRADE COMPLETED in {time.time()-t_global:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
