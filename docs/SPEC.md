# CDI Stack Fouling — Technical Specification

## 1. Core Telemetry Schema

Each CDI electrode cell-pair observation (`CellPairSample`) captures one charge/discharge measurement:

| Field | Type | Meaning |
| --- | --- | --- |
| `stack_id` | `str` | Electrode stack identifier (e.g. `STACK-A01`) |
| `cell_pair_no` | `int` | 1-based cell pair index inside the electrode stack |
| `feed_tds_ppm` | `float` | Brackish feed total dissolved solids (mg/L / ppm) |
| `cell_voltage_v` | `float` | Applied cell-pair potential (V) |
| `current_density_ma_cm2` | `float` | Electrode current density (mA/cm^2) |
| `flow_rate_lpm` | `float` | Spacer-channel brine flow rate (L/min) |
| `rinse_cycle_count` | `float` | Cumulative charge/rinse cycle count |
| `inlet_temp_c` | `float` | Feed water inlet temperature (deg C) |
| `polar_drop_kpa` | `float` | Observed concentration-polarization hydraulic pressure drop (kPa) |
| `cell_weight` | `float` | Statistical weight of the cell pair (`<= 0` treated as masked padding) |
| `is_bypassed_cell` | `bool` | Whether the cell pair is hydraulically bypassed or isolated |
| `cycle_ts` | `int` | Unix epoch timestamp (seconds) of the cycle sample |

## 2. Linear-Fourier Fouling Gradient Model

Scaled feature vector `z = (z_tds, z_voltage, z_current, z_flow, z_rinse, z_temp)` predicts hydraulic polarization pressure drop via:

`y_hat = w . z + b`

For every active, non-quarantined cell pair `i` with effective weight `alpha_i > 0` (product of `cell_weight` and polarization-gate attenuation factor):

- Residual: `r_i = y_hat_i - polar_drop_kpa_i`
- Weighted squared loss: `L = (1 / sum_i alpha_i) * sum_i (0.5 * alpha_i * r_i^2)`
- Gradient w.r.t. weights `w_j`: `g_j = (1 / sum_i alpha_i) * sum_i (alpha_i * r_i * z_{i,j})`
- Gradient w.r.t. bias `b`: `g_b = (1 / sum_i alpha_i) * sum_i (alpha_i * r_i)`

Gradient updates apply L2 norm clipping (`max_grad_norm`) and adsorption-decay regularization (`weight_decay`) before updating `w` and `b`.

## 3. SQLite WAL Ledger Schema

- `polar_model_versions`: versioned parameter vectors, revision counter, active flag, base version lineage, and feature scale anchors.
- `fouling_checkpoints`: per-commit loss, gradient norm, effective sample weight, active cell count, and commit payload digest.
- `stack_commit_log`: idempotent commit tokens, stack IDs, commit status (`committed`, `retracted`, `rolled_back`), and timestamps.
- `quarantined_cells`: isolated cell pairs flagged by `polar_gate` with reason codes and checkpoint linkage so rollbacks restore clean quarantine state.

## 4. Operational Interfaces

### CLI

`python3 -m cdi_stack_fouling.cli <command>`

- `demo`: Runs an end-to-end CDI stack fouling update and prints JSON summary.
- `bench --items N --batches B`: Executes streaming micro-batch processing under `tracemalloc` and reports throughput and peak memory delta.
- `fault-replay`: Executes 5-mode numerical parity checks and concurrent optimistic-lock / retraction / rollback replay.
- `serve --host H --port P`: Starts the HTTP API server.

### HTTP API

- `GET /healthz`: Returns status, active version, and revision.
- `GET /routes`: Lists available HTTP endpoints.
- `POST /api/cdi/cycles`: Accepts JSON `samples`, `commit_token`, optional `expected_revision` and `micro_batch_size`; executes accumulation and persists a new pinned version.
- `GET /api/cdi/versions`: Lists all model versions and active pointer.
- `POST /api/cdi/rollback`: Rolls back to `target_version_id` or retracts `retract_commit_token`.
- `GET /api/cdi/audit`: Returns parity reconciliation and polarization drift summary.
