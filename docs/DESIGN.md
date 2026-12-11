# CDI Stack Fouling — System Design

## 1. Domain Overview

Capacitive deionization (CDI) porous carbon electrode stacks desalinate brackish water across repeated charge (ion adsorption) and discharge (regeneration/rinse) cycles. Over extended operation, divalent scaling and concentration polarization raise hydraulic pressure drop (`polar_drop_kpa`) across individual cell pairs and degrade desalination efficiency.

`cdi_stack_fouling` models the hydraulic pressure-drop fouling response across multi-cell CDI stacks using deterministic micro-batch gradient accumulation. The core engineering challenge is ensuring that model parameter updates remain bit-stable whether telemetry arrives one cell pair at a time, in micro-batches, as a full stack snapshot, in shuffled arrival order, or merged across cell shards.

## 2. Module Dependency Graph

The eight domain subpackages form a strict DAG with cross-module imports restricted exclusively to package entrypoints, `contracts`, and `service`:

- **Layer 0**: `cell_intake`, `stack_ledger`
- **Layer 1**: `brine_scale` (`cell_intake`, `stack_ledger`), `polar_gate` (`cell_intake`, `brine_scale`)
- **Layer 2**: `electrode_agg` (`cell_intake`, `brine_scale`, `polar_gate`)
- **Layer 3**: `foul_accum` (`cell_intake`, `stack_ledger`, `brine_scale`, `polar_gate`, `electrode_agg`), `flux_audit` (`stack_ledger`, `electrode_agg`, `foul_accum`)
- **Layer 4**: `cdi_replay` (verifies all layers end-to-end)

## 3. Numerical Alignment Architecture

1. **Exact Mask Separation**: Bypassed cell slots (`is_bypassed_cell=True`), zero/negative weight padding slots, and sentinel-faulted probe readings are excluded before computing scale statistics, gate scores, loss numerators, gradient sums, and effective weight denominators.
2. **Shift-Invariant Feature Centering**: `brine_scale` selects a deterministic anchor from active samples, shifts values in exact rational arithmetic (`fractions.Fraction`) before computing weighted mean and variance, and guards near-zero variance channels so constant process settings cannot trigger division blowups.
3. **Order-Invariant Exact Reduction**: `electrode_agg` canonicalizes cell contributions by `(stack_id, cell_pair_no, cycle_ts)` and accumulates per-feature weighted gradients, loss, and effective weights using exact `Fraction` sums before converting the final reduced vector to IEEE-754 floats. As a result, single-cell, micro-batch, full-stack, shuffled, and cell-sharded executions yield bit-identical outputs.
4. **Atomic Versioned Ledger**: `stack_ledger` runs SQLite in WAL mode with four normalized tables (`polar_model_versions`, `fouling_checkpoints`, `stack_commit_log`, `quarantined_cells`). Commits require an expected active revision (optimistic lock) and a deterministic `commit_token` (idempotent replay with payload digest validation). Late-stack retractions rebuild the lineage by recomputing each healthy successor batch from its persisted raw samples against the rebuilt base versions (gradients are base-weight dependent), so the live tip matches a full-stack run that skipped the bad batch while already-signed healthy batches remain reconciled. Rollbacks restore an isolated snapshot without leaking retracted weights or quarantine entries into subsequent commits; retracted and superseded versions remain queryable but are permanently barred from going live. Lineage rebuild streams rows through fixed-size keyset pages, keeping retraction working memory bounded as history grows.

## 4. Phase-2 Evolution Seams

The following boundaries are intentionally isolated to support future production expansion without modifying the core numerical kernel:

1. **Adaptive Per-Membrane Ion-Exchange Priors**: `BrineScaleService` reads versioned feature anchors from `stack_ledger`, allowing future membrane-chemistry specific priors (e.g., cation vs. anion selective fouling curves) to be attached to `PolarModelVersion` records without changing `electrode_agg`.
2. **Distributed Multi-Node Shard Transport**: `ShardPartialSum` in `electrode_agg.contracts` carries exact rational numerator/denominator pairs serializable as integer ratios, providing a clean wire seam for multi-plant asynchronous shard aggregation over gRPC or message queues.
3. **Closed-Loop Backwash PLC Actuator Hook**: `BackwashArbitration` in `polar_gate.contracts` and `StackHoldDecision` in `flux_audit.contracts` expose structured severity codes and target stack identifiers so an external SCADA/PLC controller can subscribe to rinse triggers without coupling control I/O into the training loop.
