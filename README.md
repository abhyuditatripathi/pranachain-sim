# PranaChain — Simplistic Digital Twin Simulation

A minimal, zero-dependency Python simulation demonstrating the core concepts of **PranaChain**:
1. **Cold-Storage Hidden Hotspot Detection:** Estimates inner pallet-core temperatures from a single wall sensor using simplified 2D heat-transfer physics.
2. **Reefer Transit Core Lag & Tamper Detection:** Models cargo core thermal lag and flags suspected compressor switch-offs when actual cooling diverges from physics expectations.
3. **Tamper-Evident Audit Ledger:** Seals every telemetry step into a SHA-256 hash chain for CDSCO/APEDA compliance verification.

## Quick Start

```bash
python simulate.py
```
