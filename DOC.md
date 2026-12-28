# PranaChain Digital Twin

## What this is and what was broken

I started with a single-file prototype (`simulate.py`) that tried to model a cold-storage room, a reefer truck, and an audit ledger. Running it showed five concrete problems:

1. In cold storage, the core temperature started at 4.2 C, rose to 6.32 C during the two door openings, and then cooled by only 0.0075 C per hour. Because the warning threshold was 6.5 C, the warning never fired.
2. The cold-storage estimator did not actually estimate anything from the wall sensor. It ran the ground-truth core equation directly, which a real deployment cannot do because you only have a wall sensor and a door switch.
3. The code claimed 2D heat transfer and a Merkle chain, but it had 0D scalar updates and a linear hash chain.
4. Reefer fault detection used a single threshold (`residual > 3.0 C`), so a brief door opening, a broken sensor spike, and a switched-off compressor all triggered the same fraud alert.
5. The ledger only checked `record_hash` and `prev_hash` for `i > 0`. Anyone could edit a record, recompute the SHA-256 hashes, or drop records from the start or end without detection.

Everything in this repository is synthetic data. None of the numbers here represent real-world accuracy or regulatory compliance.

## Approach and equations

### 2D pallet ground truth

In `pranachain/simulator.py`, I replaced the scalar room update with a 15x15 explicit finite-difference grid representing a 1.2 m x 1.2 m pallet cross-section (`dx = 0.0857 m`). At each 15-minute observation step (`dt_h = 0.25`), the solver sub-steps so that `alpha * dt_sub / dx^2 <= 0.20` for numerical stability. Interior cells update via the 2D Laplacian plus a small internal heat term when airflow is occluded and the door is open. The four outer edges couple to the noisy wall air temperature through a convective coefficient reduced by the occlusion factor.

I chose a 15x15 grid because it is small enough to run dozens of scenarios in about a second on a CPU, while still showing thermal lag between the outer faces and the center cell `(7, 7)`.

### Core estimation from observables only

The estimator only receives `wall_temp_c` (with Gaussian noise, `std = 0.15 C`) and `door_open`. I compared two methods in `pranachain/estimator.py`:

- Physics baseline: a 1-state lumped-capacitance observer (`k_wall = 0.08`, `q_door = 0.28`) that nudges the estimated core toward the wall reading and adds a fixed bump when the door is open.
- Gradient boosting: `HistGradientBoostingRegressor` (`max_iter=120`, `max_depth=5`, `learning_rate=0.08`) trained on 40 randomized 8-hour scenarios using 7 causal features (current wall temp, 1-step and 2-step lags, 4-step rolling wall mean, current door state, 4-step door sum, and cumulative door steps).

### Reefer event separation

In `pranachain/detector.py`, I separated the three reefer events:
- `SENSOR_FAULT`: an unphysical step jump (`|delta| > 10.0 C` in 15 minutes with the door closed) or out-of-range reading (`< -30 C` or `> 60 C`).
- `DOOR_OPEN`: the door sensor is active.
- `COMPRESSOR_OFF`: the door is closed, no sensor fault is active, and the cooling residual (`supply_air_c - 4.0`) stays above `2.5 C` for at least 2 consecutive steps.

### Tamper-evident ledger

In `pranachain/ledger.py`, each `AuditRecord` now includes a UTC ISO-8601 timestamp, a SHA-256 `record_hash`, and an HMAC-SHA256 `hmac_tag`. `verify_ledger` checks `records[0].prev_hash == "GENESIS"` to catch prefix truncation, verifies every HMAC tag so an attacker without the key cannot rehash, and checks an anchored head hash and binary SHA-256 Merkle root to catch suffix truncation or full-chain replacement.

## Results (measured on CPU)

I ran the evaluation on 20 unseen synthetic scenarios (`seed=42`) and measured memory with `/usr/bin/time -l` on macOS:

- Training time (40 scenarios): 1.030 s
- Evaluation time (20 scenarios): 0.057 s
- Peak RAM (`eval`): 109,936,640 bytes (~104.8 MB)
- Peak RAM (`demo`): 109,477,888 bytes (~104.4 MB)

On the 20 unseen scenarios, the physics baseline had an MAE of 1.059 C, a mean warning (> 6.5 C) detection delay of 0.62 hours (19/20 excursions detected), and 22 false-alarm steps. Gradient boosting had an MAE of 0.256 C, a mean detection delay of 0.00 hours (20/20 detected), and 2 false-alarm steps.

[ART: add what you saw here when inspecting the generated plots in plots/]

## Failures and limitations

- The 2D simulator uses constant thermal diffusivity and uniform occlusion around all four edges. Real pallets have uneven wrapping, mixed produce, and 3D vertical airflow.
- The gradient boosting model is trained on scenarios from the same simulator family. If real sensor noise or ambient heat differs from the training distribution, its MAE will degrade.
- Requiring 2 consecutive steps for `COMPRESSOR_OFF` avoids single-step noise spikes, but it introduces a 15-minute detection delay by design.
- The HMAC key is passed in memory (`pranachain-demo-key` by default). In a real deployment, key management and external anchoring of the head hash would need separate infrastructure.

## How to run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Run unit tests (including tampering cases)
PYTHONPATH=. .venv/bin/pytest -v

# Run demo, evaluation, and plots
.venv/bin/python -m pranachain.cli demo --seed 42
.venv/bin/python -m pranachain.cli eval --seed 42
.venv/bin/python -m pranachain.cli plots --seed 42
```
