"""Unit tests for PranaChain synthetic cold-chain digital twin."""

import copy
import numpy as np

from pranachain.simulator import (
    simulate_pallet_2d,
    generate_cold_storage_scenarios,
    simulate_reefer_transit,
)
from pranachain.estimator import PhysicsBaselineEstimator, GradientBoostingCoreEstimator
from pranachain.detector import detect_reefer_events
from pranachain.ledger import AuditLedger, verify_ledger


def test_cold_storage_2d_warning_fires():
    steps, grid = simulate_pallet_2d(
        hours=8.0, dt_h=0.25, seed=42, occlusion=0.45, return_final_grid=True
    )
    assert grid is not None and grid.shape == (15, 15)
    max_core = max(s.true_core_c for s in steps)
    assert max_core > 6.5, f"Expected core to cross 6.5C warning, got {max_core:.2f}C"


def test_estimators_only_use_observables_and_are_deterministic():
    train_sc = generate_cold_storage_scenarios(n_scenarios=15, seed=42)
    test_sc = generate_cold_storage_scenarios(n_scenarios=5, seed=99)

    # Corrupt true_core_c in test_sc to prove estimators never read it
    corrupted_test = copy.deepcopy(test_sc)
    for sc in corrupted_test:
        for st in sc:
            st.true_core_c = -999.0

    base = PhysicsBaselineEstimator()
    gbdt = GradientBoostingCoreEstimator(random_state=42).fit(train_sc)

    for sc, c_sc in zip(test_sc, corrupted_test):
        assert np.allclose(base.predict_series(sc), base.predict_series(c_sc))
        assert np.allclose(gbdt.predict_series(sc), gbdt.predict_series(c_sc))


def test_reefer_event_separation():
    steps = simulate_reefer_transit(hours=8.0, dt_h=0.25, seed=42)
    dets = detect_reefer_events(steps)
    preds = {d.predicted_event for d in dets}
    assert "DOOR_OPEN" in preds
    assert "SENSOR_FAULT" in preds
    assert "COMPRESSOR_OFF" in preds

    # Sensor fault steps should not be misclassified as COMPRESSOR_OFF
    for st, det in zip(steps, dets):
        if st.true_event == "SENSOR_FAULT":
            assert det.predicted_event == "SENSOR_FAULT"
        if st.true_event == "DOOR_OPEN":
            assert det.predicted_event == "DOOR_OPEN"


def test_ledger_tampering_and_truncation():
    key = b"test-secret-key"
    ledger = AuditLedger(hmac_key=key)
    for i in range(1, 6):
        ledger.append(i, "ColdRoom-A", 4.0 + i * 0.2, 4.5 + i * 0.3, "OK")

    head = ledger.head_hash()
    mroot = ledger.merkle_root()
    ok, _ = verify_ledger(ledger.records, key, expected_head_hash=head, expected_merkle_root=mroot)
    assert ok

    # 1. Modify a record
    tampered = copy.deepcopy(ledger.records)
    tampered[2].estimated_core_c = 1.0
    ok, _ = verify_ledger(tampered, key, expected_head_hash=head, expected_merkle_root=mroot)
    assert not ok

    # 2. Rewrite and rehash without HMAC key
    rehashed = copy.deepcopy(ledger.records)
    rehashed[2].estimated_core_c = 1.0
    rehashed[2].record_hash = rehashed[2].compute_hash()
    ok, _ = verify_ledger(rehashed, key)
    assert not ok

    # 3. Prefix truncation (genesis check)
    ok, reason = verify_ledger(ledger.records[1:], key, expected_head_hash=head)
    assert not ok
    assert "Genesis" in reason

    # 4. Suffix truncation (anchored head hash)
    ok, reason = verify_ledger(ledger.records[:-1], key, expected_head_hash=head)
    assert not ok
    assert "head hash" in reason.lower()

    # 5. Merkle root mismatch
    ok, reason = verify_ledger(
        ledger.records, key, expected_head_hash=head, expected_merkle_root="0" * 64
    )
    assert not ok
    assert "Merkle" in reason


def test_sparse_ble_pings_and_physical_path_bound():
    train_sc = generate_cold_storage_scenarios(n_scenarios=15, seed=42)
    test_sc = generate_cold_storage_scenarios(n_scenarios=1, seed=123)[0]

    # Drop 50% of wall readings (AirTag-style intermittent BLE pings)
    sparse_sc = copy.deepcopy(test_sc)
    for i, st in enumerate(sparse_sc):
        if i % 2 == 1:
            st.wall_temp_c = float("nan")

    gbdt = GradientBoostingCoreEstimator(random_state=42).fit(train_sc)
    preds = gbdt.predict_series(sparse_sc)

    assert np.all(np.isfinite(preds))
    diffs = np.abs(np.diff(preds))
    assert np.all(diffs <= 1.2 + 1e-9)
