"""Tamper-evident audit ledger with timestamps, HMAC-SHA256, genesis check,
anchored head hash, and Merkle tree root.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import json
from typing import Optional


@dataclass
class AuditRecord:
    step: int
    timestamp_utc: str
    asset: str
    wall_or_air_c: float
    estimated_core_c: float
    alert: str
    prev_hash: str
    record_hash: str = ""
    hmac_tag: str = ""

    def canonical_payload(self) -> bytes:
        payload = json.dumps(
            {
                "step": self.step,
                "timestamp_utc": self.timestamp_utc,
                "asset": self.asset,
                "wall_or_air_c": round(self.wall_or_air_c, 3),
                "estimated_core_c": round(self.estimated_core_c, 3),
                "alert": self.alert,
                "prev_hash": self.prev_hash,
            },
            sort_keys=True,
        )
        return payload.encode("utf-8")

    def compute_hash(self) -> str:
        return hashlib.sha256(self.canonical_payload()).hexdigest()

    def compute_hmac(self, key: bytes) -> str:
        return hmac.new(key, self.canonical_payload(), hashlib.sha256).hexdigest()


def compute_merkle_root(hashes: list[str]) -> str:
    """Compute a binary SHA-256 Merkle root over a list of hex hashes."""
    if not hashes:
        return hashlib.sha256(b"EMPTY").hexdigest()
    level = list(hashes)
    while len(level) > 1:
        if len(level) % 2 == 1:
            level.append(level[-1])
        next_level: list[str] = []
        for i in range(0, len(level), 2):
            combined = (level[i] + level[i + 1]).encode("utf-8")
            next_level.append(hashlib.sha256(combined).hexdigest())
        level = next_level
    return level[0]


class AuditLedger:
    """Append-only HMAC-authenticated hash-chain + Merkle-root ledger."""

    def __init__(self, hmac_key: bytes = b"pranachain-demo-key"):
        self.hmac_key = hmac_key
        self.records: list[AuditRecord] = []
        self.prev_hash: str = "GENESIS"

    def append(
        self,
        step: int,
        asset: str,
        wall_or_air_c: float,
        estimated_core_c: float,
        alert: str,
        timestamp_utc: Optional[str] = None,
    ) -> AuditRecord:
        ts = timestamp_utc or datetime.now(timezone.utc).isoformat()
        rec = AuditRecord(
            step=step,
            timestamp_utc=ts,
            asset=asset,
            wall_or_air_c=wall_or_air_c,
            estimated_core_c=estimated_core_c,
            alert=alert,
            prev_hash=self.prev_hash,
        )
        rec.record_hash = rec.compute_hash()
        rec.hmac_tag = rec.compute_hmac(self.hmac_key)
        self.prev_hash = rec.record_hash
        self.records.append(rec)
        return rec

    def head_hash(self) -> str:
        return self.records[-1].record_hash if self.records else "GENESIS"

    def merkle_root(self) -> str:
        return compute_merkle_root([r.record_hash for r in self.records])


def verify_ledger(
    records: list[AuditRecord],
    hmac_key: bytes = b"pranachain-demo-key",
    expected_head_hash: Optional[str] = None,
    expected_merkle_root: Optional[str] = None,
) -> tuple[bool, str]:
    """Verify genesis, per-record hash, HMAC tag, chain links, and anchored head/Merkle root."""
    if not records:
        return False, "Empty ledger"

    if records[0].prev_hash != "GENESIS":
        return False, "Genesis check failed (possible prefix truncation)"

    for i, rec in enumerate(records):
        if rec.record_hash != rec.compute_hash():
            return False, f"Hash mismatch at index {i} (step {rec.step})"
        expected_hmac = rec.compute_hmac(hmac_key)
        if not hmac.compare_digest(rec.hmac_tag, expected_hmac):
            return False, f"HMAC mismatch at index {i} (step {rec.step})"
        if i > 0 and rec.prev_hash != records[i - 1].record_hash:
            return False, f"Chain link broken at index {i} (step {rec.step})"

    if expected_head_hash is not None and records[-1].record_hash != expected_head_hash:
        return False, "Anchored head hash mismatch (possible suffix truncation or rewrite)"

    if expected_merkle_root is not None:
        actual_root = compute_merkle_root([r.record_hash for r in records])
        if actual_root != expected_merkle_root:
            return False, "Merkle root mismatch"

    return True, "OK"
