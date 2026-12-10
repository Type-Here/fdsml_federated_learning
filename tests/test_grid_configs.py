"""The grid files expand into exactly the runs they are meant to describe.

A configuration that collapses two runs into one fingerprint loses a run
silently; one that drifts from the code's validation fails hours into a GPU
session. Both are checked here on the real files, through the same
`generate_run_configs` the grid search uses.

`federated_grid_search` imports the server and the clients, so the two
torch-dependent modules are stubbed before importing it.
"""

import json
import sys
import types

import pytest

for _name, _attr in (("model_manager", "ModelManager"),
                     ("model_manager_ext", "ExtendedModelManager")):
    if _name not in sys.modules:
        _module = types.ModuleType(_name)
        setattr(_module, _attr, object)
        sys.modules[_name] = _module

import federated_grid_search as grid  # noqa: E402
from hierarchy import spec_from_config  # noqa: E402


def load(path):
    with open(path) as handle:
        return json.load(handle)


def expand(path, keys=None):
    """`(configurations, distinct fingerprints)` of a grid file, as `main` builds them.

    `keys` defaults to the file's own fingerprint keys. Comparing the runs of two
    files needs one key set for both: the grid being launched fingerprints the
    rows other files wrote with ITS keys.
    """
    base = load(path)
    fixed = {k: v for k, v in base.items() if k not in
             ('datasets', 'common_search_space', 'search_blocks', 'model_specific_search_space')}
    fixed['shared_csv_path'] = 'unused.csv'
    keys = keys or grid.grid_search_keys(base)
    generated = list(grid.generate_run_configs(base, fixed, keys))
    distinct = {}
    for config, fingerprint in generated:
        distinct.setdefault(fingerprint, config)
    return generated, distinct


# ---------------------------------------------------------------------------
# The star grid, unchanged by the refactor that introduced blocks
# ---------------------------------------------------------------------------
def test_star_grid_still_expands_to_60_distinct_runs():
    generated, distinct = expand("grid_search_config.json")
    assert len(generated) == len(distinct) == 60
    assert {c['topology'] for c in distinct.values()} == {'star'}


def test_checkpoint_runs_are_still_a_subset_of_the_star_grid():
    keys = grid.grid_search_keys(load("grid_search_config.json"))
    _, star = expand("grid_search_config.json", keys)
    _, checkpoints = expand("grid_search_config_checkpoints.json", keys)
    assert len(checkpoints) == 4
    assert set(checkpoints) <= set(star)


# ---------------------------------------------------------------------------
# The hierarchical grids
# ---------------------------------------------------------------------------
def test_hierarchical_grid_is_19_distinct_runs_from_21_generated():
    # Main sweep 12, cloud_period ablation 4, FedDisco-per-level 4 of which 2
    # repeat main-sweep cells, FedDisco with a cloud round every round 1.
    generated, distinct = expand("grid_search_config_hier.json")
    assert len(generated) == 21
    assert len(distinct) == 19


def _cells(distinct):
    return {(c['aggregation_algorithm'], c['cloud_aggregation_algorithm'],
             c['dirichlet_alpha'], c['edge_grouping'], c['cloud_period'])
            for c in distinct.values()}


def test_hierarchical_grid_contains_the_planned_cells():
    cells = _cells(expand("grid_search_config_hier.json")[1])
    main = {(a, a, alpha, g, 3) for a in ('FedAvg', 'FedProx', 'FedDisco')
            for alpha in (0.1, 0.5) for g in ('similar', 'diverse')}
    period = {('FedAvg', 'FedAvg', 0.1, g, k) for g in ('similar', 'diverse') for k in (5, 10)}
    levels = {(e, c, 0.1, 'similar', 3) for e in ('FedAvg', 'FedDisco')
              for c in ('FedAvg', 'FedDisco')}
    single = {('FedDisco', 'FedDisco', 0.1, 'similar', 1)}
    assert cells == main | period | levels | single


@pytest.mark.parametrize("path, runs", [
    ("grid_search_config_hier.json", 19),
    ("grid_search_config_hier_encryption.json", 6),
    ("grid_search_config_hier_smoke.json", 4),
])
def test_every_hierarchical_run_passes_the_servers_validation(path, runs):
    _, distinct = expand(path)
    assert len(distinct) == runs
    for config in distinct.values():
        config['MIN_NUM_WORKERS'] = config['num_clients']
        spec_from_config(config)  # raises on anything the server would refuse


def test_feddisco_dials_reach_every_run_where_some_level_uses_feddisco():
    for config in expand("grid_search_config_hier.json")[1].values():
        uses_feddisco = 'FedDisco' in (config['aggregation_algorithm'],
                                       config['cloud_aggregation_algorithm'])
        assert (config['feddisco_a'] == 0.5) == uses_feddisco


def test_hierarchical_runs_never_collide_with_star_runs():
    for path in ("grid_search_config_hier.json", "grid_search_config_hier_encryption.json"):
        keys = grid.grid_search_keys(load(path))
        _, star = expand("grid_search_config.json", keys)
        _, tree = expand(path, keys)
        assert not set(tree) & set(star)


def test_encryption_grid_pairs_every_encrypted_run_with_its_plaintext_twin():
    distinct = expand("grid_search_config_hier_encryption.json")[1].values()
    pairs = {}
    for config in distinct:
        pairs.setdefault(config['aggregation_algorithm'], set()).add(config['encryption_mode'])
    assert pairs == {a: {'no_encryption', 'direct_encrypted_update'}
                     for a in ('FedAvg', 'FedProx', 'FedDisco')}


# ---------------------------------------------------------------------------
# The results file
# ---------------------------------------------------------------------------
import csv  # noqa: E402
import multiprocessing  # noqa: E402


def _read(path):
    with open(path, newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def test_a_row_with_new_keys_does_not_shift_the_columns(tmp_path):
    path = str(tmp_path / 'results.csv')
    lock = multiprocessing.Lock()
    old = {'model_name': 'ResNet18', 'best_f1': '0.6', 'seed': '42'}
    grid.append_results_to_csv(path, old, lock)
    # A key that sorts before the old ones, as `cloud_period` sorts before `model_name`.
    new = {'model_name': 'ResNet18', 'best_f1': '0.7', 'seed': '42', 'cloud_period': '3'}
    grid.append_results_to_csv(path, new, lock)
    grid.append_results_to_csv(path, dict(new, best_f1='0.8'), lock)

    rows = _read(path)
    assert [r['best_f1'] for r in rows] == ['0.6', '0.7', '0.8']
    assert [r['model_name'] for r in rows] == ['ResNet18'] * 3
    assert [r['cloud_period'] for r in rows] == ['', '3', '3']
    assert not (tmp_path / 'results.csv.tmp').exists()


def test_a_row_with_fewer_keys_leaves_its_missing_columns_empty(tmp_path):
    path = str(tmp_path / 'results.csv')
    lock = multiprocessing.Lock()
    grid.append_results_to_csv(path, {'a': '1', 'b': '2', 'c': '3'}, lock)
    grid.append_results_to_csv(path, {'a': '4', 'c': '6'}, lock)
    assert _read(path) == [{'a': '1', 'b': '2', 'c': '3'}, {'a': '4', 'b': '', 'c': '6'}]
