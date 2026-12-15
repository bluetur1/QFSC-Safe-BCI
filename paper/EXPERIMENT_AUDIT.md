# Experiment Audit (`EXPERIMENT_AUDIT`)

- **Verdict**: `PASS` (ARIS Cold-Context Reviewer `8437c914-0fa3-4d1b-b28d-67d3a1be3abb`, Round 2 Score `8.5/10`)
- **Review Independence**: `same-family` (`acceptance_status: provisional`)
- **Scope**: Verified all 6 raw JSON outputs in `results/` covering M1–M5 and streaming latency/geometry closure.

## Key Integrity Checks Passed
1. **Anti-Leakage & Cohort Isolation**: Subjects 00–05 strictly isolated for Stage 1 pilot; primary M1 evaluation on unseen Subjects 06–35 ($n=30$) with zero window overlap and 12 s temporal guard gap in within-subject Block-CV.
2. **Calibration Parity**: Deep and manifold baselines receive the exact same task-free resting segment as `QFSC-Safe`; SQI-blind fusion baselines consume raw un-gated cardiac features.
3. **Numerical Geometry Closure**: Full 4-band upper-triangular $SL^+(11)$ congruence whitening achieves $|\log\det| \le 1.60 \times 10^{-14}$ vs. `10.94` unit-trace drift, at `4.57 ms` mean / `5.90 ms` P95 per 1 s streaming hop.
4. **M5 Trace-Driven Scope**: Symmetric low-SQI EMG bias across all controllers and full $\tau_{\text{slow}} \in \{1,\dots,5\}$ lag sweep.
