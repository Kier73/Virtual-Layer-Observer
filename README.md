# Virtual Layer Observer (`vl-observer` v0.5.0)

Active observing-and-translating Virtual Layer interpreter composing directly with `mailcpu.observed_orbit_pipeline` (GGE-001), `GTN v2.2`, `Signal8`, `Pure Math` Paper IV/V, `vDNA-Lang` Profile C CRN, `VLD Genomic-Algebra`, and `SAVCE` Day-0 Zero-Float Purity & Stage 39 Sheaf $H^1$ Conflict Preservation.

$$\mathcal{O}_{\text{VLO}}:\; \text{World}(\text{HTTP206}, \text{Signal8}, \text{Oracle}, \text{NL}) \xrightarrow{\text{Eyes + Reader}} (\text{Kempner-Carleman}, \text{5-adic Genomic}, \text{Tier } \{0,1,2\}) \xrightarrow{\text{Translator}} \text{Capsule}(\text{vDNA-CRN}, \text{C11/Verilog}, \text{GTN v2.2}) \xrightarrow{\text{Explorer}} H^1\text{-Sheaf Resolution}$$

## Architecture & Phases Implemented (v0.5.0)
- **Phase 1 ("The Eyes")** (`vl_observer/phase1_eyes/`): `http206_surface_prober.py`, `signal8_wavelength.py`, `symbolic_prober.py`, `semantic_genomic.py` (deterministic zero-float NL-to-int32 genomic coordinates & 5-adic MoE buckets).
- **Phase 2 ("The Reader")** (`vl_observer/phase2_reader/`): `kempner_carleman.py`, `quotient_surprise.py`, `signal8_lifter.py`, `shannon_tier_classifier.py`.
- **Phase 3 ("The Translator")** (`vl_observer/phase3_translator/`): `gtn_hybrid_emitter.py`, `crn_c11_emitter.py`, `certifier.py` (Day-0 SAVCE AST zero-float & binary/C11 FP-compute audit).
- **Phase 4 ("The Explorer")** (`vl_observer/phase4_explorer/`): `sheaf_h1_engine.py`, `ground_atlas_navigator.py`, `active_explorer_loop.py`.
- **7 Frontier Suites**:
  - `frontier_daemon_bridge/` — Persistent `vlo_gtn_daemon.py` (cross-platform AF_UNIX / loopback TCP) + `GTN v2.2` seed bridging & ETag-412 drift recovery.
  - `frontier_moe/` — Multi-shard MoE explorer (`Qwen3-30B-A3B`, `Qwen4-35B-A3B`).
  - `frontier_multimodal/` — Zero-float audio/video stream observer & C11/Verilog twins.
  - `frontier_webapi/` — Live Web API FSM observer.
  - `frontier_multiagent_web/` — Multi-agent web quorum & $H^1$ disambiguation.
  - `frontier_binary_wasm/` — Opaque `.wasm` binary lifter to C11/Verilog.
  - `frontier_rf_sdr/` — UHF FHSS IQ16 RF/SDR observer.

## Repository Layout
- `vl_observer/` — Core zero-float Python package & `vl-obs` CLI.
- `frontier_*/` — Seven frontier verification & daemon suites.
- `tests/` — Living CI suite (`run_ci_suite.py`) and Phases 1–4 E2E runners.
- `build/` — Certified emitted C11/Verilog/GTN seeds and CI ledger (`vlo_v0_5_ci_ledger.json`).
- `docs/reports/` — Technical reports `00_`–`06_` (`.docx`).
- `artifacts/receipts/` — Archived integer-pure verification receipts & CI ledger.
- `artifacts/releases/` — Historical signed release archives (`v0.1`–`v0.5`).

## Quickstart
```bash
# Install editable CLI (optional)
pip install -e .

# Run Day-0 SAVCE Zero-Float AST audit
python vl_observer/cli.py audit-ast

# Run full Living CI Suite (cross-platform Windows & Linux)
python vl_observer/cli.py run-ci

# Run live Phases 1-3 and Phase 4 E2E suites
python vl_observer/cli.py run-e2e
python vl_observer/cli.py run-phase4
```
