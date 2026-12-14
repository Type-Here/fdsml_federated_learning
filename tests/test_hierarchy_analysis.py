"""The hierarchy analysis on synthetic grids whose answers are known by construction."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'analysis'))

import hierarchy_analysis as ha  # noqa: E402

COMMON = {
    'model_name': 'ResNet18', 'num_custom_layers': 2, 'image_size': 128,
    'dataset_name': 'gtsrb', 'num_clients': 8, 'local_epoch': 1,
    'learning_rate': 0.001, 'batch_size': 16, 'partition_strategy': 'dirichlet',
    'partition_unit': 'track', 'encryption_mode': 'no_encryption', 'global_epoch': 6,
}


def write_grid(directory, runs):
    """`runs`: list of (row, per-round frame). Lays them out like a grid's csv dir."""
    os.makedirs(os.path.join(directory, 'host', ), exist_ok=True)
    os.makedirs(os.path.join(directory, 'runs'), exist_ok=True)
    rows = []
    for i, (row, rounds) in enumerate(runs):
        name = f'run_{i}.csv'
        rounds.to_csv(os.path.join(directory, 'runs', name))
        rows.append({**row, 'dataframe_path': f'C:\\elsewhere\\runs\\{name}'})
    pd.DataFrame(rows).to_csv(
        os.path.join(directory, 'host', 'federated_grid_search_results_host.csv'), index=False)


def star_rounds():
    # Peaks at round 3, which is NOT a cloud round for cloud_period 3 (2, 5).
    return pd.DataFrame({'train_loss': 1.0,
                         'test_f1': [0.40, 0.45, 0.50, 0.70, 0.55, 0.60]})


def hier_rounds(encrypted_shift=0.0):
    f1 = [np.nan, np.nan, 0.52 + encrypted_shift, np.nan, np.nan, 0.58 + encrypted_shift]
    return pd.DataFrame({
        'train_loss': 1.0, 'test_f1': f1,
        'hier_cloud_round': [0, 0, 1, 0, 0, 1],
        'bytes_edge_to_client': 800, 'bytes_client_to_edge': 800,
        'bytes_edge_to_cloud': [0, 0, 200, 0, 0, 200],
        'bytes_cloud_to_edge': [0, 0, 200, 0, 0, 200],
    })


@pytest.fixture
def grids(tmp_path):
    star_dir, hier_dir = str(tmp_path / 'star'), str(tmp_path / 'hier')
    # Star rows carry no topology column: written before the hierarchy existed.
    write_grid(star_dir, [
        ({**COMMON, 'aggregation_algorithm': 'FedAvg', 'dirichlet_alpha': 0.1,
          'best_f1': 0.70, 'total_duration': 600}, star_rounds()),
        ({**COMMON, 'aggregation_algorithm': 'FedAvg', 'dirichlet_alpha': 0.5,
          'best_f1': 0.99, 'total_duration': 600}, star_rounds()),
    ])
    hier = {**COMMON, 'topology': 'hierarchical', 'num_edges': 2, 'cloud_period': 3,
            'aggregation_algorithm': 'FedAvg', 'cloud_aggregation_algorithm': 'FedAvg',
            'dirichlet_alpha': 0.1, 'best_f1': 0.58, 'best_round': 5}
    write_grid(hier_dir, [
        ({**hier, 'edge_grouping': 'similar', 'total_duration': 600}, hier_rounds()),
        ({**hier, 'edge_grouping': 'similar', 'encryption_mode': 'direct_encrypted_update',
          'total_duration': 1500}, hier_rounds(encrypted_shift=0.01)),
    ])
    return star_dir, hier_dir


def test_cloud_rounds():
    assert ha.cloud_rounds(6, 3) == [2, 5]
    assert ha.cloud_rounds(30, 10) == [9, 19, 29]


def test_best_at_restricts_to_the_given_rounds():
    assert ha.best_at(star_rounds()) == (0.70, 3)
    assert ha.best_at(star_rounds(), [2, 5]) == (0.60, 5)
    value, round_ = ha.best_at(star_rounds(), [99])
    assert np.isnan(value) and round_ is None


def test_old_star_rows_are_star_and_the_twin_matches_alpha(grids):
    star_dir, hier_dir = grids
    star, hier = ha.load_source(star_dir), ha.load_source(hier_dir)
    assert set(star['topology']) == {'star'}
    assert all(star['rounds_file'] != '')  # resolved despite the Windows path
    twin = ha.star_twin(star, hier.iloc[0])
    assert twin['dirichlet_alpha'] == 0.1


def test_comparison_takes_the_star_at_the_cloud_rounds(grids):
    star_dir, hier_dir = grids
    table = ha.comparison_table(ha.load_source(hier_dir), ha.load_source(star_dir))
    plain = table[table['encryption'] == 'no_encryption'].iloc[0]
    assert plain['hier_f1'] == pytest.approx(0.58)
    assert plain['hier_round'] == 5
    assert plain['star_f1_same_rounds'] == pytest.approx(0.60)  # not the 0.70 of round 3
    assert plain['star_f1_all_rounds'] == pytest.approx(0.70)
    assert plain['diff_same_rounds'] == pytest.approx(-0.02)
    # Cloud links: 400 B per cloud round x 2. Star server: 1600 B x 6 rounds.
    assert plain['cloud_MB'] == pytest.approx(800 / 1e6)
    assert plain['star_server_MB'] == pytest.approx(9600 / 1e6)


def test_encrypted_run_has_no_plaintext_star_twin(grids):
    star_dir, hier_dir = grids
    table = ha.comparison_table(ha.load_source(hier_dir), ha.load_source(star_dir))
    encrypted = table[table['encryption'] != 'no_encryption'].iloc[0]
    assert np.isnan(encrypted['star_f1_same_rounds'])


def test_encryption_table_pairs_the_twins(grids):
    _, hier_dir = grids
    table = ha.encryption_table(ha.load_source(hier_dir))
    assert len(table) == 1
    row = table.iloc[0]
    assert row['slowdown'] == pytest.approx(2.5)
    assert row['max_round_gap'] == pytest.approx(0.01)


def test_main_writes_tables_and_figures(grids, tmp_path):
    star_dir, hier_dir = grids
    out = str(tmp_path / 'out')
    ha.main(['--star', star_dir, '--hier', hier_dir, '--encryption', str(tmp_path / 'none'),
             '--out', out])
    assert os.path.isfile(os.path.join(out, 'hierarchy_tables.md'))
    assert os.path.isfile(os.path.join(out, 'curves.png'))
    assert os.path.isfile(os.path.join(out, 'cloud_period.png'))
    assert os.path.isfile(os.path.join(out, 'hier_vs_star.png'))


def test_missing_sources_are_skipped(tmp_path):
    out = str(tmp_path / 'out')
    ha.main(['--star', str(tmp_path / 'a'), '--hier', str(tmp_path / 'b'),
             '--encryption', str(tmp_path / 'c'), '--out', out])
    assert 'No data' in open(os.path.join(out, 'hierarchy_tables.md')).read()


def test_per_round_files_resolve_one_level_down_and_missing_ones_have_no_traffic(tmp_path):
    # A grid copied off the training machine: the results file and `runs/` sit
    # inside a `csv_<name>_<host>/` folder, one level below the directory given.
    grid = str(tmp_path / 'copied' / 'csv_hier_host')
    rounds = pd.DataFrame({'test_f1': [0.5, 0.6], 'bytes_edge_to_cloud': [0, 100],
                           'bytes_cloud_to_edge': [0, 100]})
    write_grid(grid, [({**COMMON, 'topology': 'hierarchical'}, rounds),
                      ({**COMMON, 'topology': 'hierarchical'}, rounds)])
    os.remove(os.path.join(grid, 'runs', 'run_1.csv'))
    frame = ha.load_source(str(tmp_path / 'copied'))
    assert frame['rounds_file'].iloc[0].endswith('run_0.csv')
    assert frame['rounds_file'].iloc[1] == ''
    assert ha.traffic_to_cloud(ha.read_rounds(frame['rounds_file'].iloc[0]))[0] == 200
    assert np.isnan(ha.traffic_to_cloud(ha.read_rounds(frame['rounds_file'].iloc[1]))[0])
