"""
Baseline Models (Classical, SPD Manifold Alignment, Calibration-Fair Deep Learning,
ICML-2023 QMF, TPAMI-2023 Trusted Dirichlet Evidential Fusion), QFSC-Safe, and Statistical Evaluators.
"""
import numpy as np
from scipy.linalg import eigh
from scipy.stats import wilcoxon
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, cohen_kappa_score
import torch
import torch.nn as nn


# ---------------- Classical & Riemannian Baselines ----------------


class FBCSPLDA:
    def __init__(self, n_components=4):
        self.n_comp = n_components
        self.filters_ = []
        self.scaler_ = StandardScaler()
        self.lda_ = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")

    def _csp_pair(self, covs_a, covs_b):
        Ca = np.mean(covs_a, axis=0)
        Cb = np.mean(covs_b, axis=0)
        vals, vecs = eigh(Ca, Ca + Cb + 1e-6 * np.eye(Ca.shape[0]))
        order = np.argsort(vals)[::-1]
        vecs = vecs[:, order]
        k = min(self.n_comp // 2, Ca.shape[0] // 2)
        return np.hstack([vecs[:, :k], vecs[:, -k:]]).T

    def fit(self, band_covs_list, y):
        # band_covs_list: list over N samples of list over B bands of (C, C) SPD matrices
        classes = np.unique(y)
        n_bands = len(band_covs_list[0])
        self.filters_ = []
        for bi in range(n_bands):
            b_covs = np.array([s[bi] for s in band_covs_list])
            if len(classes) == 2:
                W = self._csp_pair(b_covs[y == classes[0]], b_covs[y == classes[1]])
                self.filters_.append((bi, W))
            else:
                for c in classes:
                    W = self._csp_pair(b_covs[y == c], b_covs[y != c])
                    self.filters_.append((bi, W))
        feats = self._transform_feats(band_covs_list)
        self.lda_.fit(self.scaler_.fit_transform(feats), y)
        return self

    def _transform_feats(self, band_covs_list):
        out = []
        for sample_covs in band_covs_list:
            f_row = []
            for bi, W in self.filters_:
                proj = np.diag(W @ sample_covs[bi] @ W.T)
                proj = np.clip(proj, 1e-8, None)
                f_row.append(np.log(proj / (np.sum(proj) + 1e-8)))
            out.append(np.concatenate(f_row))
        return np.array(out)

    def predict_proba(self, band_covs_list):
        feats = self.scaler_.transform(self._transform_feats(band_covs_list))
        return self.lda_.predict_proba(feats)


class RiemannianMDM:
    """Minimum Distance to Riemannian Mean (Barachant et al., IEEE TBME 2012) with true AIRM Karcher mean."""
    def __init__(self, max_iter=15, tol=1e-5):
        self.max_iter = max_iter
        self.tol = tol
        self.classes_ = None
        self.means_ = {}

    @staticmethod
    def _geodesic_dist2(A, B_inv_sqrt):
        M = B_inv_sqrt @ A @ B_inv_sqrt
        vals = eigh(0.5 * (M + M.T), eigvals_only=True)
        return float(np.sum(np.log(np.clip(vals, 1e-8, None)) ** 2))

    def _airm_karcher_mean(self, covs):
        G = np.mean(covs, axis=0)
        G = 0.5 * (G + G.T)
        for _ in range(self.max_iter):
            vg, ug = eigh(G)
            vg = np.clip(vg, 1e-8, None)
            G_inv_sq = (ug * (vg ** -0.5)) @ ug.T
            G_sq = (ug * (vg ** 0.5)) @ ug.T
            tsum = np.zeros_like(G)
            for C in covs:
                M = G_inv_sq @ C @ G_inv_sq
                vm, um = eigh(0.5 * (M + M.T))
                tsum += (um * np.log(np.clip(vm, 1e-8, None))) @ um.T
            delta = tsum / len(covs)
            norm_d = np.linalg.norm(delta, ord="fro")
            vd, ud = eigh(0.5 * (delta + delta.T))
            G = G_sq @ ((ud * np.exp(vd)) @ ud.T) @ G_sq
            G = 0.5 * (G + G.T)
            if norm_d < self.tol:
                break
        vg, ug = eigh(G)
        return (ug * (np.clip(vg, 1e-8, None) ** -0.5)) @ ug.T

    def fit(self, covs, y):
        self.classes_ = np.unique(y)
        self.means_ = {}
        for c in self.classes_:
            self.means_[c] = self._airm_karcher_mean(covs[y == c])
        return self

    def predict_proba(self, covs):
        dists = np.zeros((len(covs), len(self.classes_)))
        for idx, C in enumerate(covs):
            for ci, c in enumerate(self.classes_):
                dists[idx, ci] = self._geodesic_dist2(C, self.means_[c])
        logits = -0.5 * dists
        logits -= logits.max(axis=1, keepdims=True)
        ex = np.exp(logits)
        return ex / np.sum(ex, axis=1, keepdims=True)


# ---------------- Deep Neural Baselines (EEGNet, ShallowConvNet, MultiScale-TCN-Attn) ----------------

class CompactEEGNet(nn.Module):
    """EEGNet-8,2 architecture (Lawhern et al., J. Neural Eng. 2018) at canonical 125 Hz rate (lossless for 1-40 Hz EEG)."""
    def __init__(self, n_ch=19, n_samples=1000, n_classes=2, F1=8, D=2, dropout=0.35):
        super().__init__()
        F2 = F1 * D
        self.temp = nn.Sequential(
            nn.Conv2d(1, F1, (1, 31), padding=(0, 15), bias=False),
            nn.BatchNorm2d(F1),
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(F1, F2, (n_ch, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
        )
        self.sep = nn.Sequential(
            nn.Conv2d(F2, F2, (1, 15), padding=(0, 7), groups=F2, bias=False),
            nn.Conv2d(F2, F2, (1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AdaptiveAvgPool2d((1, 4)),
            nn.Dropout(dropout),
        )
        self.fc = nn.Linear(F2 * 4, n_classes)

    def forward(self, x):
        if x.shape[-1] >= 700:
            x = x[:, :, ::2]  # Lossless 250 -> 125 Hz decimation on 1-40 Hz bandlimited signal
        h = self.temp(x.unsqueeze(1))
        h = self.spatial(h)
        h = self.sep(h).flatten(1)
        return self.fc(h)


class ShallowConvNet(nn.Module):
    """ShallowConvNet log-bandpower CNN (Schirrmeister et al., Hum. Brain Mapp. 2017) using fused spatio-temporal Conv1d @ 125 Hz."""
    def __init__(self, n_ch=19, n_classes=2, n_filters=24, dropout=0.4):
        super().__init__()
        self.st_conv = nn.Sequential(
            nn.Conv1d(n_ch, n_filters, kernel_size=13, padding=6, bias=False),
            nn.Conv1d(n_filters, n_filters, kernel_size=1, bias=False),
            nn.BatchNorm1d(n_filters),
        )
        self.pool = nn.AvgPool1d(kernel_size=37, stride=7)
        self.drop = nn.Dropout(dropout)
        self.apool = nn.AdaptiveAvgPool1d(4)
        self.fc = nn.Linear(n_filters * 4, n_classes)

    def forward(self, x):
        if x.shape[-1] >= 700:
            x = x[:, :, ::2]
        h = self.st_conv(x)
        h = h * h
        h = self.pool(h)
        h = torch.log(torch.clamp(h, min=1e-6))
        h = self.apool(self.drop(h)).flatten(1)
        return self.fc(h)


class MultiScaleTCNAttn(nn.Module):
    """Dual-scale Temporal Convolutional Self-Attention Network @ 125 Hz."""
    def __init__(self, n_ch=19, n_classes=2):
        super().__init__()
        self.fast = nn.Sequential(nn.Conv1d(n_ch, 20, 9, stride=2, padding=4), nn.BatchNorm1d(20), nn.ELU())
        self.slow = nn.Sequential(nn.Conv1d(n_ch, 20, 33, stride=2, padding=16), nn.BatchNorm1d(20), nn.ELU())
        self.attn = nn.MultiheadAttention(embed_dim=40, num_heads=4, batch_first=True, dropout=0.25)
        self.fc = nn.Linear(40, n_classes)

    def forward(self, x):
        if x.shape[-1] >= 700:
            x = x[:, :, ::2]
        h = torch.cat([self.fast(x), self.slow(x)], dim=1)
        h = nn.functional.avg_pool1d(h, kernel_size=5, stride=5).transpose(1, 2)
        a, _ = self.attn(h, h, h)
        return self.fc((h + a).mean(dim=1))


def train_predict_deep_model(model_cls, X_train, y_train, X_test, n_classes=2, epochs=32, lr=2.5e-3, batch_size=64, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_ch, n_samp = X_train.shape[1], X_train.shape[2]
    if model_cls == CompactEEGNet:
        model = CompactEEGNet(n_ch=n_ch, n_samples=n_samp, n_classes=n_classes)
    else:
        model = model_cls(n_ch=n_ch, n_classes=n_classes)

    # Class-balanced cross-entropy
    classes, counts = np.unique(y_train, return_counts=True)
    weights = np.zeros(n_classes, dtype=np.float32)
    for c, cnt in zip(classes, counts):
        weights[int(c)] = len(y_train) / (n_classes * max(cnt, 1))
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    X_tr_t = torch.tensor(X_train, dtype=torch.float32)
    y_tr_t = torch.tensor(y_train, dtype=torch.long)
    ds = torch.utils.data.TensorDataset(X_tr_t, y_tr_t)
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            opt.zero_grad()
            loss = loss_fn(model(bx), by)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X_test, dtype=torch.float32))
        probs = torch.softmax(logits, dim=1).numpy()
    return probs


# ---------------- Multimodal Dynamic & Evidential Fusion Rules ----------------

def fuse_qmf_energy(logits_list):
    """
    QMF-style Dynamic Multimodal Fusion (Zhang et al., ICML 2023):
    Weights each view by predictive energy / logit margin confidence WITHOUT physical SQI.
    """
    probs_list = []
    weights = []
    for lg in logits_list:
        lg_s = lg - lg.max(axis=1, keepdims=True)
        ex = np.exp(lg_s)
        p = ex / ex.sum(axis=1, keepdims=True)
        energy = np.log(np.sum(np.exp(np.clip(lg, -15, 15)), axis=1))
        margin = np.max(p, axis=1) - (1.0 / p.shape[1])
        w = np.maximum(0.05, margin * np.log1p(np.exp(energy)))
        probs_list.append(p)
        weights.append(w)
    W = np.stack(weights, axis=1)
    W /= W.sum(axis=1, keepdims=True) + 1e-8
    P = np.stack(probs_list, axis=1)
    return np.sum(P * W[:, :, None], axis=1)


def fit_source_evidential_priors(oof_probs_list, y_true, min_alpha=0.35, max_alpha=2.2):
    """
    Learn modality reliability priors alpha_m strictly from source-training out-of-fold
    cross-validation Brier skill (Work II Sec. 3.5; zero target leakage).
    """
    K = oof_probs_list[0].shape[1]
    y_oh = np.eye(K)[y_true.astype(int)]
    inv_briers = []
    for p in oof_probs_list:
        brier = float(np.mean(np.sum((p - y_oh) ** 2, axis=1)))
        inv_briers.append(1.0 / max(brier, 0.05))
    arr = np.array(inv_briers, dtype=float)
    arr = arr / np.mean(arr)  # Mean-normalized to 1.0
    return [float(np.clip(a, min_alpha, max_alpha)) for a in arr]


def fuse_dirichlet_evidential(logits_list, sqi_matrix=None, tau_list=None, prior_alphas=None, temp=1.0):
    """
    Trusted Multi-View Dirichlet Subjective-Logic Dempster-Shafer Fusion (Han et al., IEEE TPAMI 2023).
    When sqi_matrix is provided (QFSC-Safe), physical SQI scales evidence e_m <- alpha_m * phi(q_m) * e_m,
    inflating epistemic uncertainty u_m = K / S_m automatically when a sensor suffers physical artifacts!
    """
    K = logits_list[0].shape[1]
    M = len(logits_list)
    if tau_list is None:
        tau_list = [0.12] * M
    if prior_alphas is None:
        prior_alphas = [1.0] * M

    b_comb = None
    u_comb = None

    for m in range(M):
        ev = np.log1p(np.exp(np.clip(logits_list[m] / max(temp, 1e-3), -12.0, 12.0)))
        if sqi_matrix is not None:
            gate = prior_alphas[m] * np.maximum(0.0, sqi_matrix[:, m] - tau_list[m]) / max(1.0 - tau_list[m], 1e-3)
            ev = ev * gate[:, None]
        else:
            ev = ev * prior_alphas[m]
        alpha = ev + 1.0
        S = np.sum(alpha, axis=1, keepdims=True)
        b = ev / S
        u = K / S

        if b_comb is None:
            b_comb, u_comb = b, u
        else:
            b1_dot_b2 = np.sum(b_comb * b, axis=1, keepdims=True)
            b1_sum_b2 = np.sum(b_comb, axis=1, keepdims=True) * np.sum(b, axis=1, keepdims=True)
            conflict = np.clip(b1_sum_b2 - b1_dot_b2, 0.0, 0.99)
            denom = 1.0 - conflict + 1e-8
            b_comb = (b_comb * b + b_comb * u + b * u_comb) / denom
            u_comb = (u_comb * u) / denom

    probs = b_comb + (u_comb / K)
    probs /= np.sum(probs, axis=1, keepdims=True) + 1e-8
    return probs


def fuse_qfsc_sqi_confidence(probs_list, sqi_matrix, prior_alphas=(0.64, 0.36), tau_list=(0.12, 0.25)):
    """QFSC-Safe SQI-Confidence Dynamic Gating: multiplicative physical SQI x predictive margin."""
    M = len(probs_list)
    K = probs_list[0].shape[1]
    weights = []
    for m in range(M):
        p = probs_list[m]
        conf = (1.0 / K) + (np.max(p, axis=1) - (1.0 / K))
        phi_q = np.maximum(0.0, sqi_matrix[:, m] - tau_list[m])
        weights.append(prior_alphas[m] * phi_q * conf)
    W = np.stack(weights, axis=1)
    w_sum = W.sum(axis=1, keepdims=True)
    uniform = np.full_like(probs_list[0], 1.0 / K)
    P = np.stack(probs_list, axis=1)
    fused = np.sum(P * (W / (w_sum + 1e-8))[:, :, None], axis=1)
    return np.where(w_sum > 1e-4, fused, uniform)


# ---------------- Metrics & Statistical Verification ----------------

def compute_ece(y_true, probs, n_bins=10):
    """Expected Calibration Error (ECE)."""
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    acc = (pred == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i == 0:
            m = (conf >= bins[i]) & (conf <= bins[i + 1])
        else:
            m = (conf > bins[i]) & (conf <= bins[i + 1])
        if np.any(m):
            ece += (np.sum(m) / len(y_true)) * abs(np.mean(acc[m]) - np.mean(conf[m]))
    return float(ece)


def evaluate_predictions(y_true, probs):
    pred = np.argmax(probs, axis=1)
    n_cls = probs.shape[1]
    acc = float(accuracy_score(y_true, pred))
    bacc = float(balanced_accuracy_score(y_true, pred))
    f1 = float(f1_score(y_true, pred, average="macro", zero_division=0))
    kappa = float(cohen_kappa_score(y_true, pred))
    ece = compute_ece(y_true, probs)
    try:
        if n_cls == 2:
            auroc = float(roc_auc_score(y_true, probs[:, 1]))
        else:
            auroc = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    except Exception:
        auroc = 0.5
    return {"acc": acc, "bacc": bacc, "macro_f1": f1, "auroc": auroc, "kappa": kappa, "ece": ece}


def bootstrap_ci(vals, n_boot=5000, seed=42):
    rng = np.random.default_rng(seed)
    arr = np.asarray(vals, dtype=float)
    means = [float(np.mean(rng.choice(arr, size=len(arr), replace=True))) for _ in range(n_boot)]
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


def paired_stats_with_holm(ref_scores, comp_dict):
    """Paired Wilcoxon signed-rank tests + Cohen's d_z + Holm-Bonferroni correction against reference method."""
    ref = np.asarray(ref_scores, dtype=float)
    raw_p = {}
    stats_out = {}
    for name, vals in comp_dict.items():
        v = np.asarray(vals, dtype=float)
        diff = ref - v
        sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
        dz = float(np.mean(diff) / sd) if sd > 1e-9 else 0.0
        if np.allclose(diff, 0.0):
            p = 1.0
        else:
            try:
                _, p = wilcoxon(ref, v, zero_method="zsplit", alternative="two-sided")
                p = float(p)
            except Exception:
                p = 1.0
        raw_p[name] = p
        stats_out[name] = {
            "mean_diff": round(float(np.mean(diff)), 4),
            "cohen_dz": round(dz, 4),
            "p_raw": round(p, 6),
        }

    # Holm-Bonferroni step-down adjustment
    sorted_names = sorted(raw_p.keys(), key=lambda k: raw_p[k])
    m = len(sorted_names)
    running_max = 0.0
    for rank, k in enumerate(sorted_names):
        adj = min(1.0, raw_p[k] * (m - rank))
        running_max = max(running_max, adj)
        stats_out[k]["p_holm"] = round(running_max, 6)
    return stats_out
