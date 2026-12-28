"""CLI for PranaChain synthetic cold-chain digital twin."""

import argparse
from pathlib import Path
import time
import numpy as np

from pranachain.simulator import (
    simulate_pallet_2d,
    generate_cold_storage_scenarios,
    simulate_reefer_transit,
)
from pranachain.estimator import PhysicsBaselineEstimator, GradientBoostingCoreEstimator
from pranachain.detector import detect_reefer_events
from pranachain.ledger import AuditLedger, verify_ledger


def _warning_metrics(
    true_core: np.ndarray, pred_core: np.ndarray, dt_h: float, thresh_c: float = 6.5
) -> tuple[list[float], int, int]:
    """Return (detection_delays_h, false_alarms, total_true_excursions)."""
    true_above = true_core > thresh_c
    pred_above = pred_core > thresh_c
    false_alarms = int(np.sum(pred_above & ~true_above))
    if not np.any(true_above):
        return [], false_alarms, 0
    first_true = int(np.argmax(true_above))
    if np.any(pred_above[first_true:]):
        first_pred = first_true + int(np.argmax(pred_above[first_true:]))
        delay_h = (first_pred - first_true) * dt_h
        return [delay_h], false_alarms, 1
    return [], false_alarms, 1


def run_eval(seed: int = 42, n_train: int = 40, n_test: int = 20) -> None:
    t0 = time.perf_counter()
    train_scenarios = generate_cold_storage_scenarios(n_scenarios=n_train, seed=seed)
    test_scenarios = generate_cold_storage_scenarios(n_scenarios=n_test, seed=seed + 1000)

    baseline = PhysicsBaselineEstimator()
    gbdt = GradientBoostingCoreEstimator(random_state=seed).fit(train_scenarios)
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    base_maes, gbdt_maes = [], []
    base_delays, gbdt_delays = [], []
    base_fa, gbdt_fa = 0, 0
    total_excursions = 0

    for sc in test_scenarios:
        true_core = np.array([s.true_core_c for s in sc])
        dt_h = sc[1].time_h - sc[0].time_h if len(sc) > 1 else 0.25

        pred_base = baseline.predict_series(sc)
        pred_gbdt = gbdt.predict_series(sc)

        base_maes.append(float(np.mean(np.abs(pred_base - true_core))))
        gbdt_maes.append(float(np.mean(np.abs(pred_gbdt - true_core))))

        d_b, fa_b, exc = _warning_metrics(true_core, pred_base, dt_h)
        d_g, fa_g, _ = _warning_metrics(true_core, pred_gbdt, dt_h)
        base_delays.extend(d_b)
        gbdt_delays.extend(d_g)
        base_fa += fa_b
        gbdt_fa += fa_g
        total_excursions += exc

    eval_time = time.perf_counter() - t1

    print(f"=== EVALUATION ON {n_test} UNSEEN SYNTHETIC SCENARIOS (seed={seed}) ===")
    print(f"Train time: {train_time:.3f}s | Eval time: {eval_time:.3f}s")
    print(
        f"Physics Baseline | MAE: {np.mean(base_maes):.3f} C | "
        f"Mean Delay: {np.mean(base_delays) if base_delays else float('nan'):.2f} h "
        f"({len(base_delays)}/{total_excursions} detected) | False Alarms: {base_fa}"
    )
    print(
        f"Gradient Boosting| MAE: {np.mean(gbdt_maes):.3f} C | "
        f"Mean Delay: {np.mean(gbdt_delays) if gbdt_delays else float('nan'):.2f} h "
        f"({len(gbdt_delays)}/{total_excursions} detected) | False Alarms: {gbdt_fa}"
    )


def run_demo(seed: int = 42) -> None:
    steps, _ = simulate_pallet_2d(hours=8.0, dt_h=0.25, seed=seed, occlusion=0.45)
    train_sc = generate_cold_storage_scenarios(n_scenarios=30, seed=seed)
    gbdt = GradientBoostingCoreEstimator(random_state=seed).fit(train_sc)
    est_core = gbdt.predict_series(steps)

    ledger = AuditLedger()
    print("=== 1. COLD STORAGE 2D TWIN (Observable Estimator) ===")
    for st, est in zip(steps, est_core):
        alert = "OK"
        if est > 8.0:
            alert = "CRITICAL: Estimated core > 8.0C"
        elif est > 6.5:
            alert = "WARNING: Estimated core > 6.5C"
        ledger.append(st.step, "ColdRoom-A", st.wall_temp_c, float(est), alert)
        if st.step % 4 == 0 or alert != "OK":
            print(
                f"t={st.time_h:4.2f}h | Wall: {st.wall_temp_c:4.1f}C | "
                f"Est Core: {est:4.1f}C (True: {st.true_core_c:4.1f}C) | {alert}"
            )

    reefer_steps = simulate_reefer_transit(hours=8.0, dt_h=0.25, seed=seed)
    detections = detect_reefer_events(reefer_steps)
    print("\n=== 2. REEFER TRANSIT EVENT SEPARATION ===")
    for st, det in zip(reefer_steps, detections):
        ledger.append(st.step, "Reefer-MH12", st.supply_air_c, st.true_core_c, det.alert)
        if det.predicted_event != "NONE":
            print(
                f"t={st.time_h:4.2f}h | Air: {st.supply_air_c:5.1f}C | "
                f"True: {st.true_event:14s} | Pred: {det.predicted_event}"
            )

    head = ledger.head_hash()
    mroot = ledger.merkle_root()
    ok, msg = verify_ledger(ledger.records, expected_head_hash=head, expected_merkle_root=mroot)
    print("\n=== 3. TAMPER-EVIDENT AUDIT LEDGER ===")
    print(f"Records: {len(ledger.records)} | Verified: {ok} ({msg})")
    print(f"Anchored Head: {head[:16]}... | Merkle Root: {mroot[:16]}...")


def run_plots(seed: int = 42, out_dir: str = "plots") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Path(out_dir).mkdir(parents=True, exist_ok=True)

    # 1. 2D pallet heatmap
    steps, grid = simulate_pallet_2d(
        hours=8.0, dt_h=0.25, seed=seed, occlusion=0.45, return_final_grid=True
    )
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(grid, cmap="coolwarm", origin="lower")
    ax.set_title("2D Pallet Cross-Section Temperature (C) at t=8h")
    ax.set_xlabel("X cell")
    ax.set_ylabel("Y cell")
    fig.colorbar(im, ax=ax, label="Temp (C)")
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "pallet_2d_heatmap.png", dpi=150)
    plt.close(fig)

    # 2. Core estimation comparison on unseen scenario
    train_sc = generate_cold_storage_scenarios(n_scenarios=40, seed=seed)
    test_sc = generate_cold_storage_scenarios(n_scenarios=1, seed=seed + 1000)[0]
    base_pred = PhysicsBaselineEstimator().predict_series(test_sc)
    gbdt_pred = GradientBoostingCoreEstimator(random_state=seed).fit(train_sc).predict_series(test_sc)
    t = [s.time_h for s in test_sc]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t, [s.wall_temp_c for s in test_sc], label="Wall Sensor (observed)", alpha=0.6)
    ax.plot(t, [s.true_core_c for s in test_sc], label="True 2D Core", linewidth=2)
    ax.plot(t, base_pred, "--", label="Physics Baseline")
    ax.plot(t, gbdt_pred, "-.", label="Gradient Boosting")
    ax.axhline(6.5, color="red", linestyle=":", label="Warning (6.5C)")
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Temperature (C)")
    ax.set_title("Unseen Scenario: Core Estimation from Wall Sensor")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "core_estimation.png", dpi=150)
    plt.close(fig)

    # 3. Reefer event separation
    r_steps = simulate_reefer_transit(hours=8.0, dt_h=0.25, seed=seed)
    dets = detect_reefer_events(r_steps)
    rt = [s.time_h for s in r_steps]
    air = [s.supply_air_c for s in r_steps]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(rt, air, color="black", label="Supply Air (C)")
    colors = {"DOOR_OPEN": "orange", "SENSOR_FAULT": "purple", "COMPRESSOR_OFF": "red"}
    for ev, col in colors.items():
        xs = [s.time_h for s, d in zip(r_steps, dets) if d.predicted_event == ev]
        ys = [s.supply_air_c for s, d in zip(r_steps, dets) if d.predicted_event == ev]
        if xs:
            ax.scatter(xs, ys, color=col, label=ev, zorder=5)
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Supply Air (C)")
    ax.set_title("Reefer Event Separation (Door vs Sensor Fault vs Compressor Off)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "reefer_events.png", dpi=150)
    plt.close(fig)
    print(f"Saved plots to {out_dir}/")


def main() -> None:
    parser = argparse.ArgumentParser(description="PranaChain Cold-Chain Digital Twin CLI")
    parser.add_argument("command", choices=["demo", "eval", "plots"], help="Subcommand")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    if args.command == "demo":
        run_demo(seed=args.seed)
    elif args.command == "eval":
        run_eval(seed=args.seed)
    elif args.command == "plots":
        run_plots(seed=args.seed)


if __name__ == "__main__":
    main()
