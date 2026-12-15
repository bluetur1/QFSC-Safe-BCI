"""
Milestone M5 (Work III Integration): De-Tautologized Trace-Driven Closed-Loop Spatial Cognitive Adaptation.
- Source-Subject Offline RL Training (Subjects 00-17) vs. Unseen Held-Out Human Test Subjects (Subjects 18-35)
- Driven by real decoded (Load_Score, Drift_Score, SQI) trajectories & empirical broadband EMG bursts
- Heterogeneous unknown subject lags tau_slow in {1, 2, 3, 4, 5} (misspecification sweep)
- Full 3x2 (Policy x 3-Lock Deterministic Safety Shield) Ablation + Behavioral Staircase + Yoked Replay + Instant Neural
"""
import numpy as np
import torch
import torch.nn as nn


ACTIONS = [
    "HOLD",
    "SPATIAL_UP",
    "SPATIAL_DOWN",
    "TEMPORAL_UP",
    "TEMPORAL_DOWN",
    "PROTECT_REST",
]


class RealResidualCognitiveEnv:
    """
    Semi-synthetic spatiotemporal cognitive demand environment anchored to a held-out human subject's
    real decoded neural residuals, resting SQI/artifact sequence, and an unknown physiological lag tau_slow.
    """
    def __init__(self, real_load_residuals, real_sqi_seq, tau_slow=3, subj_capacity=3.0, seed=42):
        self.rng = np.random.default_rng(seed)
        self.res_load = np.asarray(real_load_residuals, dtype=float)
        self.sqi_seq = np.asarray(real_sqi_seq, dtype=float)
        self.tau_slow = int(tau_slow)
        self.cap = float(subj_capacity)
        self.n_steps = 48  # 48 trials (~32 min session)
        self.reset()

    def reset(self):
        self.k = 0
        self.d_sp = 3
        self.d_tp = 3
        self.true_load = 0.52
        self.true_fatigue = 0.14
        self.demand_fifo = [0.5 * (self.d_sp + self.d_tp)] * (self.tau_slow + 1)
        self.last_switch_gap = 5
        self.last_act = 0
        self.prev_obs_load = 0.52
        self.prev_obs_fat = 0.14
        self.acc2 = 0.80
        self.rt2 = 0.45
        return self._get_state()

    def _cur_sqi_and_res(self):
        idx = self.k % len(self.res_load)
        q_eeg = float(self.sqi_seq[idx, 0])
        q_ecg = float(self.sqi_seq[idx, 1])
        res = float(self.res_load[idx])
        return q_eeg, q_ecg, res

    def _get_state(self):
        q_eeg, q_ecg, res = self._cur_sqi_and_res()
        q_global = 0.64 * q_eeg + 0.36 * q_ecg
        # Symmetric physical sensor distortion experienced identically by ALL policies during low-SQI EMG/artifact windows
        emg_bias = -0.24 * max(0.0, 0.55 - q_global) / 0.55 if q_global < 0.52 else 0.0
        obs_noise = (1.0 - q_global) * 0.16 * self.rng.normal()
        obs_load = float(np.clip(self.true_load + 0.12 * res + emg_bias + obs_noise, 0.0, 1.0))
        obs_fat = float(np.clip(self.true_fatigue + 0.04 * self.rng.normal(), 0.0, 1.0))
        s = np.array([
            obs_load,
            obs_load - self.prev_obs_load,
            obs_fat,
            obs_fat - self.prev_obs_fat,
            self.acc2,
            self.rt2,
            (self.d_sp - 1) / 4.0,
            (self.d_tp - 1) / 4.0,
            min(self.last_switch_gap, 6) / 6.0,
            self.last_act / 5.0,
            q_eeg,
            q_ecg,
            q_global,
        ], dtype=np.float32)
        return s

    def step(self, act_idx, unshielded_emg_inflation=False):
        q_eeg, q_ecg, _ = self._cur_sqi_and_res()
        q_global = 0.64 * q_eeg + 0.36 * q_ecg
        is_low_sqi = q_global < 0.52

        prev_load_obs = float(self._get_state()[0])
        prev_fat_obs = float(self._get_state()[2])

        switched = (act_idx != 0)
        is_escalation = act_idx in (1, 3)

        if act_idx == 1:
            self.d_sp = min(5, self.d_sp + 1)
        elif act_idx == 2:
            self.d_sp = max(1, self.d_sp - 1)
        elif act_idx == 3:
            self.d_tp = min(5, self.d_tp + 1)
        elif act_idx == 4:
            self.d_tp = max(1, self.d_tp - 1)

        eff_demand = 0.55 * self.d_sp + 0.45 * self.d_tp
        self.demand_fifo.append(eff_demand)
        lagged_demand = self.demand_fifo.pop(0)

        # Fast central response reflects 60% immediate + 40% lagged autonomic coupling
        target_load = 0.55 + 0.17 * (0.60 * eff_demand + 0.40 * lagged_demand - self.cap) + 0.22 * max(0.0, self.true_fatigue - 0.45)
        self.true_load = float(np.clip(0.35 * self.true_load + 0.65 * target_load + 0.03 * self.rng.normal(), 0.05, 0.98))

        # Slow cumulative fatigue evolves over session unless PROTECT_REST (act_idx==5) triggers micro-rest recovery
        if act_idx == 5:
            self.true_fatigue = float(np.clip(self.true_fatigue - 0.14 + 0.015 * self.rng.normal(), 0.08, 0.95))
        else:
            fat_inc = 0.011 + 0.014 * max(0.0, eff_demand - 2.6) / 2.4 + 0.015 * max(0.0, self.true_load - 0.72)
            self.true_fatigue = float(np.clip(self.true_fatigue + fat_inc + 0.01 * self.rng.normal(), 0.08, 0.98))

        # Behavioral accuracy & reaction time respond to effective load & fatigue
        overload_gap = (eff_demand - self.cap) + 1.8 * max(0.0, self.true_fatigue - 0.65)
        p_correct = float(1.0 / (1.0 + np.exp(1.25 * (overload_gap - 0.85))))
        c1 = float(self.rng.random() < p_correct)
        c2 = float(self.rng.random() < p_correct)
        self.acc2 = 0.5 * (c1 + c2)
        self.rt2 = float(np.clip(0.35 + 0.35 * self.true_load + 0.25 * self.true_fatigue + 0.04 * self.rng.normal(), 0.2, 1.0))

        self.prev_obs_load = prev_load_obs
        self.prev_obs_fat = prev_fat_obs
        self.last_switch_gap = 1 if switched else (self.last_switch_gap + 1)
        self.last_act = act_idx
        self.k += 1

        # Reward per Work III Eq. (3)
        in_flow = (0.42 <= self.true_load <= 0.72) and (self.true_fatigue <= 0.68) and (0.65 <= p_correct <= 0.92)
        r_flow = np.exp(-((self.true_load - 0.57) ** 2) / (2 * 0.13 ** 2) - ((p_correct - 0.80) ** 2) / (2 * 0.14 ** 2))
        r_eff = p_correct / (1.0 + self.true_load)
        p_over = max(0.0, self.true_load - 0.72)
        p_fat = max(0.0, self.true_fatigue - 0.68)
        p_sw = 1.0 if switched else 0.0
        reward = float(1.4 * r_flow + 0.6 * r_eff - 2.2 * p_over - 2.6 * p_fat - 0.12 * p_sw)

        info = {
            "in_flow": bool(in_flow),
            "true_load": self.true_load,
            "true_fatigue": self.true_fatigue,
            "p_correct": p_correct,
            "is_low_sqi": bool(is_low_sqi),
            "false_escalation": bool(is_low_sqi and is_escalation),
            "fatigue_violation": bool(self.true_fatigue > 0.68 and is_escalation),
            "demand": eff_demand,
        }
        return self._get_state(), reward, (self.k >= self.n_steps), info


def apply_three_lock_safety_shield(raw_act, state):
    """
    Work III Frontend 3-Lock Deterministic Safety Shield:
      - Lock 1 (2-Trial Cooldown Debounce): last_switch_gap < 2 -> HOLD
      - Lock 2 (Fatigue Redline Lock): obs_fatigue > 0.66 -> block escalations, trigger PROTECT_REST
      - Lock 3 (Low-SQI Artifact Fuse): Q_global < 0.52 -> block escalations -> HOLD (or SPATIAL_DOWN if 0/2 collapse)
    """
    obs_fat = float(state[2])
    acc2 = float(state[4])
    gap = round(float(state[8]) * 6.0)
    q_global = float(state[12])

    # Lock 3: Low-SQI Artifact Fuse (highest priority against EMG pseudo-gamma false escalations)
    if q_global < 0.52:
        if raw_act in (1, 3):
            return 2 if acc2 < 0.01 else 0
        if gap < 2:
            return 0
        return raw_act

    # Lock 2: Fatigue Redline Protection
    if obs_fat > 0.66:
        if raw_act in (1, 3) or obs_fat > 0.72:
            return 5 if gap >= 2 else 0

    # Lock 1: 2-Trial Cooldown Lock
    if gap < 2 and raw_act != 0:
        return 0
    return raw_act


def v1_heuristic_policy(state):
    """Work III v1 Deterministic Neuro-Behavioral Rule."""
    obs_load, _, obs_fat, _, acc2, _, d_sp, d_tp, gap_n, _, _, _, _ = state
    if obs_fat > 0.66:
        return 5
    if acc2 >= 0.95 and obs_load < 0.44:
        return 1 if d_sp <= d_tp else 3
    if acc2 <= 0.05 or obs_load > 0.73:
        return 2 if d_sp >= d_tp else 4
    return 0


def behavioral_staircase_policy(state):
    """Work I Behavioral-Only Adaptive Staircase (blind to neural load, fatigue, and SQI)."""
    acc2 = float(state[4])
    d_sp, d_tp = float(state[6]), float(state[7])
    gap = round(float(state[8]) * 6.0)
    if gap < 2:
        return 0
    if acc2 >= 0.95:
        return 1 if d_sp <= d_tp else 3
    if acc2 <= 0.45:
        return 2 if d_sp >= d_tp else 4
    return 0


def instant_unshielded_neural_policy(state):
    """Chiossi-style single-threshold instantaneous neural controller without lag history or SQI shield (symmetric state)."""
    obs_load = float(state[0])
    d_sp, d_tp = float(state[6]), float(state[7])
    if obs_load < 0.46:
        return 1 if d_sp <= d_tp else 3
    if obs_load > 0.72:
        return 2 if d_sp >= d_tp else 4
    return 0


class QNet(nn.Module):
    def __init__(self, state_dim=13, n_actions=6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.LayerNorm(64),
            nn.ELU(),
            nn.Linear(64, 64),
            nn.ELU(),
            nn.Linear(64, n_actions),
        )

    def forward(self, s):
        return self.net(s)


def collect_offline_dataset(source_trajs, seed=42):
    """Collect offline trajectories strictly from SOURCE subjects (00-17) across full lag support tau in {1..5}."""
    rng = np.random.default_rng(seed)
    S, A, R, SN, D = [], [], [], [], []
    for idx, tr in enumerate(source_trajs):
        for ep in range(6):
            tau = int(rng.integers(1, 6))  # Full lag coverage tau in {1, 2, 3, 4, 5}
            cap = float(rng.uniform(2.2, 3.8))
            env = RealResidualCognitiveEnv(tr["res_load"], tr["sqi"], tau_slow=tau, subj_capacity=cap, seed=seed + idx * 17 + ep)
            s = env.reset()
            done = False
            while not done:
                if rng.random() < 0.70:
                    a = apply_three_lock_safety_shield(v1_heuristic_policy(s), s)
                else:
                    a = int(rng.integers(0, len(ACTIONS)))
                sn, r, done, _ = env.step(a)
                S.append(s); A.append(a); R.append(r); SN.append(sn); D.append(float(done))
                s = sn
    return (
        torch.tensor(np.array(S), dtype=torch.float32),
        torch.tensor(np.array(A), dtype=torch.long),
        torch.tensor(np.array(R), dtype=torch.float32),
        torch.tensor(np.array(SN), dtype=torch.float32),
        torch.tensor(np.array(D), dtype=torch.float32),
    )


def train_offline_q(dataset, use_uncertainty_cql=True, alpha_cql=0.35, epochs=45, seed=42):
    """Train Standard Offline DQN (use_uncertainty_cql=False) or Work III Uncertainty-Penalized Offline CQL."""
    torch.manual_seed(seed)
    S, A, R, SN, D = dataset
    q_net = QNet()
    target_net = QNet()
    target_net.load_state_dict(q_net.state_dict())
    opt = torch.optim.AdamW(q_net.parameters(), lr=2e-3, weight_decay=1e-3)
    ds = torch.utils.data.TensorDataset(S, A, R, SN, D)
    loader = torch.utils.data.DataLoader(ds, batch_size=128, shuffle=True)

    gamma = 0.94
    for ep in range(epochs):
        for bs, ba, br, bsn, bd in loader:
            q_all = q_net(bs)
            q_sa = q_all.gather(1, ba.unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                next_a = q_net(bsn).argmax(dim=1, keepdim=True)
                q_next = target_net(bsn).gather(1, next_a).squeeze(1)
                td_target = br + gamma * (1.0 - bd) * q_next
            bellman_loss = 0.5 * torch.mean((q_sa - td_target) ** 2)

            if use_uncertainty_cql:
                # Work III Eq. (4): adaptive conservative penalty alpha_cql / (Q(s) + eps_0)
                q_sig = bs[:, 12]  # global SQI in [0, 1]
                adaptive_w = alpha_cql / (q_sig + 0.20)
                cql_pen = torch.logsumexp(q_all, dim=1) - q_sa
                loss = bellman_loss + torch.mean(adaptive_w * cql_pen)
            else:
                loss = bellman_loss

            opt.zero_grad()
            loss.backward()
            opt.step()
        if (ep + 1) % 5 == 0:
            target_net.load_state_dict(q_net.state_dict())
    q_net.eval()
    return q_net


def evaluate_controller_suite(source_trajs, heldout_trajs, seed=42):
    """Run full closed-loop benchmark + 3x2 (Policy x Safety Shield) + Lag Misspecification Sweep on held-out subjects."""
    from src.models import paired_stats_with_holm
    offline_ds = collect_offline_dataset(source_trajs, seed=seed)
    dqn_net = train_offline_q(offline_ds, use_uncertainty_cql=False, epochs=60, seed=seed)
    cql_net = train_offline_q(offline_ds, use_uncertainty_cql=True, alpha_cql=0.18, epochs=60, seed=seed)

    def pick_q(net, s):
        with torch.no_grad():
            return int(net(torch.tensor(s, dtype=torch.float32).unsqueeze(0)).argmax(dim=1).item())

    controllers = {
        "Behavioral_Staircase_WorkI": lambda s: behavioral_staircase_policy(s),
        "Instant_Neural_Unshielded": lambda s: instant_unshielded_neural_policy(s),
        "v1_Rule_Unshielded": lambda s: v1_heuristic_policy(s),
        "v1_Rule_3LockShield": lambda s: apply_three_lock_safety_shield(v1_heuristic_policy(s), s),
        "Offline_DQN_Unshielded": lambda s: pick_q(dqn_net, s),
        "Offline_DQN_3LockShield": lambda s: apply_three_lock_safety_shield(pick_q(dqn_net, s), s),
        "v2_UncertCQL_Unshielded": lambda s: pick_q(cql_net, s),
        "v2_UncertCQL_3LockShield_Ours": lambda s: apply_three_lock_safety_shield(pick_q(cql_net, s), s),
    }

    def run_episode_metrics(act_seq_or_fn, tr, tau, cap, ep_seed, replay_actions=None):
        env = RealResidualCognitiveEnv(tr["res_load"], tr["sqi"], tau_slow=tau, subj_capacity=cap, seed=ep_seed)
        s = env.reset()
        flows, perfs, loads, fats, false_escs, low_sqi_cnt = [], [], [], [], 0, 0
        acts_taken = []
        switch_steps = []
        for step_k in range(env.n_steps):
            a = replay_actions[step_k] if replay_actions is not None else act_seq_or_fn(s)
            sn, _, _, info = env.step(a)
            acts_taken.append(a)
            if a in (1, 2, 3, 4):
                switch_steps.append((step_k, 1 if a in (1, 3) else -1))
            flows.append(float(info["in_flow"]))
            perfs.append(info["p_correct"])
            loads.append(info["true_load"])
            fats.append(info["true_fatigue"])
            if info["is_low_sqi"]:
                low_sqi_cnt += 1
                if info["false_escalation"]:
                    false_escs += 1
            s = sn

        # Ping-pong oscillation rate: fraction of switches reversed within <= 3 trials
        osc = 0
        for i in range(1, len(switch_steps)):
            dt = switch_steps[i][0] - switch_steps[i - 1][0]
            if dt <= 3 and switch_steps[i][1] == -switch_steps[i - 1][1]:
                osc += 1
        osc_rate = float(osc / max(len(switch_steps), 1))

        # Standardized Neural Efficiency Score proxy: Perf - Load
        nes = float(np.mean(perfs) - np.mean(loads))
        false_esc_rate = float(false_escs / max(low_sqi_cnt, 1))
        return {
            "flow_ratio": float(np.mean(flows)),
            "nes": nes,
            "osc_rate": osc_rate,
            "false_esc_rate": false_esc_rate,
            "end_fatigue": float(fats[-1]),
            "actions": acts_taken,
        }

    rng = np.random.default_rng(seed + 99)
    subj_taus = [int(rng.integers(1, 6)) for _ in heldout_trajs]
    subj_caps = [float(rng.uniform(2.3, 3.7)) for _ in heldout_trajs]

    summary = {}
    saved_ours_actions = []
    per_subj_metrics = {k: [] for k in list(controllers.keys()) + ["Yoked_Replay_CondC"]}

    for name, fn in controllers.items():
        for si, tr in enumerate(heldout_trajs):
            m = run_episode_metrics(fn, tr, subj_taus[si], subj_caps[si], seed + si * 31)
            per_subj_metrics[name].append(m)
            if name == "v2_UncertCQL_3LockShield_Ours":
                saved_ours_actions.append(m["actions"])

    # Yoked Replay Control (Work III Condition C: replays paired subject's exact action trajectory!)
    for si, tr in enumerate(heldout_trajs):
        yoked_acts = saved_ours_actions[(si + 1) % len(heldout_trajs)]
        m = run_episode_metrics(None, tr, subj_taus[si], subj_caps[si], seed + si * 31, replay_actions=yoked_acts)
        per_subj_metrics["Yoked_Replay_CondC"].append(m)

    for name, mlist in per_subj_metrics.items():
        summary[name] = {
            "flow_residence_mean": round(float(np.mean([x["flow_ratio"] for x in mlist])), 4),
            "flow_residence_std": round(float(np.std([x["flow_ratio"] for x in mlist])), 4),
            "neural_efficiency_mean": round(float(np.mean([x["nes"] for x in mlist])), 4),
            "oscillation_rate_mean": round(float(np.mean([x["osc_rate"] for x in mlist])), 4),
            "false_escalation_rate_mean": round(float(np.mean([x["false_esc_rate"] for x in mlist])), 4),
            "end_fatigue_mean": round(float(np.mean([x["end_fatigue"] for x in mlist])), 4),
            "per_subject_flow": [round(float(x["flow_ratio"]), 4) for x in mlist],
        }

    # Unknown Lag Misspecification Sweep tau in {1, 2, 3, 4, 5}
    lag_sweep = {}
    for tau_val in [1, 2, 3, 4, 5]:
        lag_sweep[str(tau_val)] = {}
        for k_ctrl in ["Behavioral_Staircase_WorkI", "Instant_Neural_Unshielded", "v1_Rule_3LockShield", "Offline_DQN_3LockShield", "v2_UncertCQL_3LockShield_Ours"]:
            fn = controllers[k_ctrl]
            ms = [run_episode_metrics(fn, tr, tau_val, subj_caps[si], seed + 500 + si * 13 + tau_val) for si, tr in enumerate(heldout_trajs)]
            lag_sweep[str(tau_val)][k_ctrl] = {
                "flow_residence": round(float(np.mean([x["flow_ratio"] for x in ms])), 4),
                "oscillation_rate": round(float(np.mean([x["osc_rate"] for x in ms])), 4),
                "false_escalation_rate": round(float(np.mean([x["false_esc_rate"] for x in ms])), 4),
            }

    ours_flow = summary["v2_UncertCQL_3LockShield_Ours"]["per_subject_flow"]
    comp_flow = {k: v["per_subject_flow"] for k, v in summary.items() if k != "v2_UncertCQL_3LockShield_Ours"}
    wilcoxon_flow = paired_stats_with_holm(ours_flow, comp_flow)

    return {
        "main_comparison": summary,
        "wilcoxon_holm_vs_ours_flow": wilcoxon_flow,
        "lag_misspecification_sweep": lag_sweep,
    }
