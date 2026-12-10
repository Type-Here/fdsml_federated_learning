# Hierarchical runs — client, edge, cloud

The hierarchical topology replicates the star on two levels: every client
reports to an **edge** aggregator, the edges report to the **cloud**. Edges
aggregate their own clients every round; the cloud aggregates the edges every
`cloud_period` rounds, and every edge then restarts from the global model.

```
            [cloud]                 every cloud_period rounds
           /       \
      [edge 0]   [edge 1]           every round
      / | | \     / | | \
     c0 c1 c2 c3 c4 c5 c6 c7        unchanged FederatedClient
```

The edges run inside the server process (`federated_server_hier.py`); the
clients are the same as in the star and cannot tell the difference. Selected by
`"topology": "hierarchical"` in the configuration.

| key | meaning |
|---|---|
| `num_edges` | number of edges; must divide `num_clients` |
| `cloud_period` | rounds between two cloud aggregations; `global_epoch` must be a multiple of it, so the run ends on a global model |
| `edge_grouping` | `contiguous`, `random`, `similar` (edges as label-skewed as possible), `diverse` (edges as balanced as possible) |
| `cloud_aggregation_algorithm` | the cloud's rule; defaults to `aggregation_algorithm`, which is also the edges' rule. FedAvg, FedProx, FedLC or FedDisco; FIPA is refused |

With FedAvg and `cloud_period: 1` the hierarchy computes exactly what the star
computes - the cloud's sum of the edges' sums is the star's sum. The results
differ from the star only through `cloud_period > 1`, the grouping, or a
non-linear rule such as FedDisco applied per level.

## Three grid files

| file | runs | what |
|---|---|---|
| `grid_search_config_hier_smoke.json` | 4 | FedAvg and FedDisco, plaintext and encrypted, 4 rounds on a subsample. **Run first** |
| `grid_search_config_hier.json` | 19 | the experiment: algorithm x alpha x grouping, a `cloud_period` ablation, FedDisco per level |
| `grid_search_config_hier_encryption.json` | 6 | encrypted runs and their plaintext twins, 9 rounds: cost and correctness of the encrypted path |

All of them use ResNet18, 8 clients in 2 edges, `local_epoch: 1`, Dirichlet on
tracks, `early_stop_patience: 999` (every run completes its rounds, so durations
and curves compare), and their own output paths (`csv_hier*`, `logs_hier*`,
`checkpoints_hier*`, ...).

`grid_search_config_hier.json` uses **`search_blocks`**: each block overrides
the common search space and is expanded on its own, and a configuration two
blocks both produce runs once.

| block | cells | runs |
|---|---|---|
| 1 | {FedAvg, FedProx, FedDisco} x alpha {0.1, 0.5} x {similar, diverse}, `cloud_period` 3 | 12 |
| 2 | FedAvg, alpha 0.1, {similar, diverse} x `cloud_period` {5, 10} | 4 |
| 3 | alpha 0.1, similar, `cloud_period` 3: edge rule x cloud rule in {FedAvg, FedDisco} | 2 new (2 are in block 1) |
| 4 | FedDisco, alpha 0.1, similar, `cloud_period` 1 | 1 |

Rough durations on a Colab GPU at 128 px: a 30-round plaintext run with 8
clients takes ~50-55 min, so `grid_search_config_hier.json` is ~17 h. Encryption
roughly doubles the time per round.

## Cells

```python
# 1. Clone the branch that contains the hierarchical topology.
!git clone -b features/hierarchical https://github.com/Type-Here/fdsml_federated_learning.git fdsml
%cd fdsml

# 2. Install only what Colab is missing, unpinned. Do NOT install
#    requirements_gpu.txt as-is: re-pinning numpy==1.26.4 breaks the
#    preinstalled CUDA torch, and the pinned flask-socketio 5.1.1 does not
#    import under the Flask 3 that Colab ships.
!pip install -q phe gmpy2 flask-socketio python-socketio eventlet

# 3. Build the dataset (downloads ~200 MB).
!python datasets_prep/prepare_gtsrb.py --splits train

# 4. Smoke first, then the experiment, then the encrypted runs.
!python federated_grid_search.py grid_search_config_hier_smoke.json
!python federated_grid_search.py grid_search_config_hier.json
!python federated_grid_search.py grid_search_config_hier_encryption.json
```

`gmpy2` matters: `phe` uses it for modular exponentiation when present and
falls back to pure Python without a warning, which makes an encrypted round
several times slower.

A grid interrupted by the end of a Colab session can be restarted with the same
command: runs already written to the results CSV are skipped. Save the
`csv_hier_<host>/` directory (and `checkpoints_hier_<host>/`) to Drive before the
session ends.

## What a correct smoke run looks like

1. **The process exits on its own** after the four runs, each with a row in
   `csv_hier_smoke_<host>/<host>/federated_grid_search_results_<host>.csv`.
2. **The hierarchy is built once per run.** In the server log:
   `Hierarchy: 2 edges x 4 clients, cloud every 2 round(s), grouping 'similar', ...`
   followed by the assignment and each edge's label discrepancy `d_e`.
3. **Rounds alternate edge, cloud, edge, cloud:**
   `--- Starting Round 0 (edge round) ---`, `--- Starting Round 1 (cloud round) ---`, ...
   and `Cloud round 1: evaluating the global model` only after rounds 1 and 3.
4. **The clients divide by the right number.** In a client log, for FedAvg:
   round 0 `Aggregation denominator is 0. Using weights as is.`; round 1
   `Rescaling server payload by denominator <N_e>` where `N_e` is the training
   size of the client's edge; the evaluation after round 1 and round 2 by `<N>`,
   the total of all eight clients. For FedDisco the denominator is 1.0 in
   plaintext and 16777216 (the integer grid of the encrypted path) encrypted.
5. **The per-round CSV** (`csv_hier_smoke_<host>/runs/`) has `test_f1` only on
   rounds 1 and 3, `hier_cloud_round` 0/1/0/1, and the four `bytes_*` columns;
   `bytes_edge_to_cloud` is non-zero only on cloud rounds.
6. **Plaintext and encrypted agree.** For FedAvg the encrypted sum is exact and
   the plaintext one differs from it only by float32 rounding; for FedDisco the
   encrypted weights are rounded to ~3e-7 relative. A gap larger than the spread between two runs of the same
   configuration points at the encrypted path, not at the encryption cost.
7. **A checkpoint per plaintext run** in `checkpoints_hier_smoke_<host>/`, named
   `..._hier-e2-k2-similar.pkl`; encrypted runs write none (the server holds no
   private key).

## Reading the results

- **Evaluations exist only on cloud rounds**, so `best_round` is always a cloud
  round and `early_stop_patience` counts cloud rounds. To compare with a star
  run, read the star's per-round CSV at the same rounds rather than its best
  over every round, which would give the star more chances to peak.
- **Traffic per round**: `bytes_edge_to_client` and `bytes_client_to_edge` are
  the clients' links, `bytes_edge_to_cloud` and `bytes_cloud_to_edge` the
  edges' links. A star run of the same configuration sends every client payload
  to the server: its server traffic per round equals `bytes_client_to_edge` +
  `bytes_edge_to_client`.
- **Diagnostics**: `hier_weight_shift` (largest distance from the star's FedAvg
  weights `n_k / N` at a cloud round), `hier_clients_dropped` and
  `hier_edges_dropped` (weights set to zero by FedDisco's ReLU), and
  `hier_edge<e>_clients_dropped` on edge rounds.
