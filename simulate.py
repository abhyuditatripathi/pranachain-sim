"""Simplistic PranaChain Digital Twin Simulation.

Demonstrates:
1. Cold-storage inner-pallet hotspot estimation from a single wall sensor.
2. Reefer truck cargo-core thermal lag & compressor switch-off fraud detection.
3. SHA-256 Merkle/hash-chain audit ledger verification.
"""

import hashlib
import json
from dataclasses import dataclass, asdict


@dataclass
class AuditRecord:
    step: int
    asset: str
    wall_or_air_c: float
    estimated_core_c: float
    alert: str
    prev_hash: str
    record_hash: str = ""

    def compute_hash(self) -> str:
        payload = json.dumps(
            {
                "step": self.step,
                "asset": self.asset,
                "wall_or_air_c": round(self.wall_or_air_c, 2),
                "estimated_core_c": round(self.estimated_core_c, 2),
                "alert": self.alert,
                "prev_hash": self.prev_hash,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def simulate_cold_storage(hours: int = 6, prev_hash: str = "GENESIS") -> tuple[list[AuditRecord], str]:
    """Simulate a cold room where wall sensor stays ~4C but inner pallet warms up."""
    print("\n=== 1. COLD STORAGE DIGITAL TWIN (Shadow Mode) ===")
    print("Wall sensor reads ~4.0C, but door openings & blocked airflow warm the inner stack.\n")

    wall_temp = 4.0
    core_temp = 4.2
    records: list[AuditRecord] = []

    for h in range(1, hours + 1):
        door_open = h in (2, 3)  # Loading bay door opens at hours 2 and 3
        evap_cooling = 0.6 if not door_open else 0.1
        infiltration_heat = 2.4 if door_open else 0.25

        # Wall sensor sees evaporator air directly
        wall_temp = max(3.5, min(5.5, wall_temp - 0.3 * evap_cooling + (0.6 if door_open else -0.1)))
        # Inner pallet core has poor airflow occlusion -> warms up faster than wall shows
        core_temp = core_temp + 0.45 * infiltration_heat - 0.2 * evap_cooling

        alert = "OK"
        if core_temp > 8.0:
            alert = "CRITICAL: Inner pallet > 8.0C! Prioritize FEFO dispatch."
        elif core_temp > 6.5:
            alert = "WARNING: Inner pallet warming (door/airflow occlusion)."

        rec = AuditRecord(
            step=h,
            asset="ColdRoom-A",
            wall_or_air_c=wall_temp,
            estimated_core_c=core_temp,
            alert=alert,
            prev_hash=prev_hash,
        )
        rec.record_hash = rec.compute_hash()
        prev_hash = rec.record_hash
        records.append(rec)

        print(
            f"Hour {h:02d} | Wall: {wall_temp:4.1f}C | Twin Est. Core: {core_temp:4.1f}C | {alert}"
        )

    return records, prev_hash


def simulate_reefer_transit(hours: int = 8, prev_hash: str = "GENESIS") -> tuple[list[AuditRecord], str]:
    """Simulate a reefer truck with thermal lag and a compressor switch-off at hour 5."""
    print("\n=== 2. REEFER TRANSIT TWIN (Core Lag & Fraud Detection) ===")
    print("Simulating 8-hour highway trip. Driver switches off compressor at Hour 5.\n")

    ambient_c = 42.0  # Indian summer highway
    supply_air_c = 4.0
    core_c = 4.5
    records: list[AuditRecord] = []

    for h in range(1, hours + 1):
        compressor_on = h < 5  # Tampering: switched off from hour 5 onwards

        # Expected physics if compressor were ON
        expected_air_c = 4.0

        # Actual supply air
        if compressor_on:
            supply_air_c = 4.0 + 0.1 * ((h % 2) - 0.5)
        else:
            supply_air_c += 0.18 * (ambient_c - supply_air_c)

        # Lumped-capacitance core lag (core follows supply air slowly)
        core_c += 0.22 * (supply_air_c - core_c)

        # Residual-based fraud/switch-off detection
        residual = supply_air_c - expected_air_c
        alert = "OK"
        if residual > 3.0:
            alert = "FRAUD/FAULT ALERT: Cooling residual > 3.0C (Compressor off?)"
        elif core_c > 8.0:
            alert = "EXCURSION: Cargo core > 8.0C!"

        rec = AuditRecord(
            step=h,
            asset="Reefer-MH12",
            wall_or_air_c=supply_air_c,
            estimated_core_c=core_c,
            alert=alert,
            prev_hash=prev_hash,
        )
        rec.record_hash = rec.compute_hash()
        prev_hash = rec.record_hash
        records.append(rec)

        print(
            f"Hour {h:02d} | Supply Air: {supply_air_c:4.1f}C | Cargo Core: {core_c:4.1f}C | {alert}"
        )

    return records, prev_hash


def verify_ledger(records: list[AuditRecord]) -> bool:
    """Verify that no record in the SHA-256 chain was altered."""
    for i, rec in enumerate(records):
        if rec.record_hash != rec.compute_hash():
            return False
        if i > 0 and rec.prev_hash != records[i - 1].record_hash:
            return False
    return True


def main() -> None:
    room_records, last_hash = simulate_cold_storage()
    truck_records, _ = simulate_reefer_transit(prev_hash=last_hash)
    all_records = room_records + truck_records

    is_valid = verify_ledger(all_records)
    print("\n=== 3. TAMPER-EVIDENT AUDIT LEDGER ===")
    print(f"Total sealed records: {len(all_records)}")
    print(f"Merkle/Hash-Chain Integrity Verified: {is_valid}")
    print(f"Final Chain Hash: {all_records[-1].record_hash[:16]}...\n")


if __name__ == "__main__":
    main()
