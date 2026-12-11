> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# cdi_stack_fouling

Capacitive deionization (CDI) porous electrode stack desalination and concentration-polarization fouling pressure-drop micro-batch gradient accumulation engine with deterministic numerical alignment and SQLite WAL versioned ledger.

## Local Quickstart (Pure Python 3.11)

No third-party Python packages are required. Run tests, benchmarks, and CLI subcommands directly from the repository root:

```bash
# Run full unit test suite (unittest)
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# Optional pytest runner (if installed locally)
PYTHONPATH=src pytest -q

# Run deterministic CDI stack micro-batch demo
PYTHONPATH=src python3 -m cdi_stack_fouling.cli demo

# Run bounded-memory streaming throughput benchmark
PYTHONPATH=src python3 -m cdi_stack_fouling.cli bench --items 600 --batches 30

# Run 5-mode parity and concurrent rollback fault replay
PYTHONPATH=src python3 -m cdi_stack_fouling.cli fault-replay

# Start local HTTP service on port 18489
PYTHONPATH=src python3 -m cdi_stack_fouling.cli serve --host 127.0.0.1 --port 18489
```

## Architecture & Module Layout

The package `src/cdi_stack_fouling` is organized into eight independent domain modules arranged in a strict directed acyclic graph:

| Module | Responsibility |
| --- | --- |
| `cell_intake` | Cell-pair telemetry normalization, bypassed-slot masking, cycle-window cutoff filtering, and micro-batch slicing |
| `stack_ledger` | SQLite WAL persistence (`polar_model_versions`, `fouling_checkpoints`, `stack_commit_log`, `quarantined_cells`), optimistic locking, idempotent commits, late-stack retraction with streamed lineage rebuild, and rollback isolation |
| `brine_scale` | Shift-invariant feed-TDS / voltage / current-density scaling, conductivity-probe sentinel isolation, and zero-variance channel protection |
| `polar_gate` | Concentration-polarization and mineral scaling outlier scoring, down-weighting, cell quarantine, and stack backwash arbitration |
| `electrode_agg` | Canonical key-sorted exact-precision multi-cell gradient reducer guaranteeing identical results across single-cell, micro-batch, full-stack, shuffled, and cell-sharded runs |
| `foul_accum` | Micro-batch gradient accumulation, L2 norm clipping, adsorption-decay parameter updates, and ledger-pinned atomic commits |
| `flux_audit` | Pre/post-cycle pressure-drop parity reconciliation, cross-cell polarization drift telemetry, and anomalous stack hold decisions |
| `cdi_replay` | Five-mode numerical parity verifier, concurrent version-rollback fault replay, and `tracemalloc` linear bounded-memory benchmark |

## HTTP API Endpoints

When started with `serve`, the built-in `ThreadingHTTPServer` exposes:

- `GET /healthz` — Service liveness and active ledger version summary
- `GET /routes` — Machine-readable route catalog
- `POST /api/cdi/cycles` — Ingest CDI stack micro-batches and commit a fouling model update
- `GET /api/cdi/versions` — Inspect pinned polarization model versions and active revision
- `POST /api/cdi/rollback` — Roll back active model state to a pinned historical version or retract a late stack commit
- `GET /api/cdi/audit` — Retrieve parity reconciliation and polarization drift telemetry

## Numerical Guarantees

- **Five-Mode Parity**: Single-cell, micro-batch, full-stack, shuffled-arrival, and cell-sharded reductions produce exact matching gradients, weighted losses, and updated weights.
- **Exact Masking**: Bypassed, non-positive-weight, or probe-faulted electrode slots contribute exact zero to scaling statistics, weighted loss, and gradient denominators.
- **Shift-Invariant Centering**: Two-pass anchor-shifted scaling preserves feature means and variances under large baseline offsets on `feed_tds_ppm` and `rinse_cycle_count`.
- **Ledger Isolation**: Version pinning, optimistic revision checks, idempotent commit tokens, late-stack retraction, and version rollbacks keep persisted checkpoints consistent.
- **Selective Retraction Parity**: Retracting a voided batch skips only its gradient step and recomputes every healthy successor batch from its persisted raw samples against the rebuilt base versions, yielding bit-identical online parameters to a full-stack run that never saw the bad batch. Already-signed healthy batches stay on the reconciliation.
- **Voided-Token/Version Guard**: A retracted commit token can never produce another receipt (`RetractedCommitError`, HTTP 409 `retracted_commit_replay_denied`); retracted/superseded versions remain queryable but can never be restored to live (`RetractedVersionError`, HTTP 409 `retracted_version_restore_denied`).
- **Bounded Retraction Memory**: Lineage rebuild streams successor batches through fixed-size keyset pages, so repeated retractions over a doubling history keep peak traced memory growth within 1.5x rather than scaling with history length.

## Optional Container Deployment

A minimal container image using only the Python 3.11 standard library is provided for isolated deployment on port `18489`:

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18489/healthz
```
