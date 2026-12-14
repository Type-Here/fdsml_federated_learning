"""Hierarchical topology against the star: tables and figures from finished grids.

    python analysis/hierarchy_analysis.py \
        --star results/part_a --hier results/hierarchy \
        --encryption results/hierarchy_encryption --out results/hierarchy/figures

Each source is a directory holding a grid's run-level results file
(`federated_grid_search_results_*.csv`, searched recursively) and its
per-round files in `runs/`, which is how a grid's `csv_<name>_<host>/`
directory is laid out. Any source may be missing; the sections that need it
are skipped. Nothing here imports torch.

Outputs, in `--out`:

  hierarchy_tables.md       every table below, in Markdown
  hier_vs_star.{pdf,png}    best F1 per cell: star, hierarchy with similar and
                            with diverse edges
  cloud_period.{pdf,png}    F1 against the cloud period, and against the bytes
                            that reached the cloud
  curves.{pdf,png}          F1 per round, hierarchy against star

**The comparison rule.** A hierarchical run evaluates the global model only
after cloud rounds; a star run evaluates every round. Taking the star's best
over all its rounds would give it `cloud_period` times as many chances to
peak, so the star's score is its best **over the same rounds** the
hierarchical run was evaluated at. Both numbers are reported.

**Uncertainty.** One run per cell. The validation share is 10% of GTSRB's
tracks, about 89 independent signs (30 frames of one sign count as one
observation), so a single score at F1 ~0.6 carries a 95% half-width of about
+-0.10 and a difference between two runs about +-0.14. The tables carry that
number next to every difference.
"""

from __future__ import annotations

import argparse
import glob
import os
from math import sqrt
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ALGORITHM_COLOURS: Dict[str, str] = {
    'FedAvg': '#0072B2', 'FedProx': '#E69F00', 'FedDisco': '#009E73',
}
ALGORITHMS: List[str] = ['FedAvg', 'FedProx', 'FedDisco']
GROUPING_MARKERS: Dict[str, str] = {'star': 'o', 'similar': '^', 'diverse': 's'}
GROUPING_COLOURS: Dict[str, str] = {'star': '#555555', 'similar': '#D55E00', 'diverse': '#0072B2'}

# Keys that make a star run the twin of a hierarchical one: same model, data,
# split and training, differing only in topology.
TWIN_KEYS: Tuple[str, ...] = (
    'model_name', 'num_custom_layers', 'image_size', 'dataset_name',
    'num_clients', 'local_epoch', 'learning_rate', 'batch_size',
    'partition_strategy', 'dirichlet_alpha', 'partition_unit', 'encryption_mode',
)

FRAMES_PER_TRACK = 30
VALIDATION_SPLIT = 0.1
GTSRB_TRAIN_IMAGES = 26640


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_source(directory: Optional[str]) -> pd.DataFrame:
    """Every run of a grid directory, each pointed at its per-round file.

    Adds `rounds_file`: the file in `<directory>/runs/` with the basename of
    `dataframe_path` (the run-level row records the path on the machine that
    trained, not this one), or '' when it is missing. Rows without a `topology`
    column were written before the hierarchy existed and are star runs.
    """
    if not directory or not os.path.isdir(directory):
        return pd.DataFrame()
    files = sorted(glob.glob(os.path.join(directory, '**', 'federated_grid_search_results*.csv'),
                             recursive=True))
    if not files:
        return pd.DataFrame()
    frame = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if 'topology' not in frame:
        frame['topology'] = 'star'
    frame['topology'] = frame['topology'].fillna('star')
    # Per-round files are found by basename anywhere under `directory`: a grid
    # copied off the training machine keeps its `runs/` folder next to the
    # results file's folder, not necessarily directly under `directory`.
    per_round = {os.path.basename(p): p
                 for p in glob.glob(os.path.join(directory, '**', 'runs', '*.csv'), recursive=True)}

    def resolve(path: object) -> str:
        if not isinstance(path, str) or not path:
            return ''
        return per_round.get(os.path.basename(path.replace('\\', '/')), '')

    frame['rounds_file'] = frame['dataframe_path'].map(resolve)
    return frame


def read_rounds(path: str) -> pd.DataFrame:
    """One run's per-round metrics, indexed by round number."""
    if not path:
        return pd.DataFrame()
    return pd.read_csv(path, index_col=0).sort_index()


# ---------------------------------------------------------------------------
# The comparison rule
# ---------------------------------------------------------------------------
def cloud_rounds(global_epoch: int, cloud_period: int) -> List[int]:
    """Rounds after which the cloud aggregates, counted from 0."""
    return [r for r in range(int(global_epoch)) if (r + 1) % int(cloud_period) == 0]


def best_at(rounds: pd.DataFrame, at: Optional[Iterable[int]] = None,
            metric: str = 'test_f1') -> Tuple[float, Optional[int]]:
    """Best `metric` over the rounds `at` (all evaluated rounds when None).

    Returns `(nan, None)` when none of those rounds was evaluated, e.g. a star
    run that stopped early before the first cloud round of its twin.
    """
    if rounds.empty or metric not in rounds:
        return float('nan'), None
    series = rounds[metric].dropna()
    if at is not None:
        series = series[series.index.isin(list(at))]
    if series.empty:
        return float('nan'), None
    return float(series.max()), int(series.idxmax())


def star_twin(star: pd.DataFrame, run: pd.Series,
              algorithm: Optional[str] = None) -> Optional[pd.Series]:
    """The star run with the same configuration as `run`, or None.

    `algorithm` defaults to the hierarchical run's edge rule, which is also the
    rule its clients train with. When several star rows match (a grid run twice)
    the latest is used.
    """
    if star.empty:
        return None
    mask = star['topology'] == 'star'
    for key in TWIN_KEYS:
        if key not in star or key not in run or pd.isna(run[key]):
            continue
        if isinstance(run[key], (int, float, np.number)):
            mask &= np.isclose(pd.to_numeric(star[key], errors='coerce'), float(run[key]))
        else:
            mask &= star[key].astype(str) == str(run[key])
    mask &= star['aggregation_algorithm'] == (algorithm or run['aggregation_algorithm'])
    matches = star[mask]
    return None if matches.empty else matches.iloc[-1]


def score_half_width(score: float = 0.6, z: float = 1.96) -> float:
    """95% half-width of one run's validation score, counted in tracks.

        n_eff = 0.1 * 26640 / 30 ~ 89     validation images as whole signs
        half  = z * sqrt(p (1 - p) / n_eff)

    The splitter holds out whole tracks, so the image count is exactly 30 times
    the number of independent signs; treating the 30 frames of a sign as one
    observation is the conservative reading of their correlation.
    """
    n_effective = GTSRB_TRAIN_IMAGES * VALIDATION_SPLIT / FRAMES_PER_TRACK
    return z * sqrt(score * (1.0 - score) / n_effective)


def difference_half_width(score: float = 0.6) -> float:
    """95% half-width of the difference between two independent runs."""
    return sqrt(2.0) * score_half_width(score)


def traffic_to_cloud(rounds: pd.DataFrame) -> Tuple[float, float]:
    """Bytes over the cloud's links for the hierarchy, and for the star.

    Hierarchy: edges to cloud plus cloud to edges, summed over rounds. Star:
    every client payload crosses the server's link both ways every round, which
    is what the hierarchy measured on its client links
    (`bytes_client_to_edge + bytes_edge_to_client`) - the payloads are the same.

    A run whose per-round file is missing has no traffic record at all, so it
    gets NaN rather than 0 bytes, which would read as a run that sent nothing.
    """
    if rounds.empty:
        return float('nan'), float('nan')

    def total(*columns: str) -> float:
        return float(sum(rounds[c].fillna(0).sum() for c in columns if c in rounds))

    hierarchy = total('bytes_edge_to_cloud', 'bytes_cloud_to_edge')
    star = total('bytes_client_to_edge', 'bytes_edge_to_client')
    return hierarchy, star


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def comparison_table(hier: pd.DataFrame, star: pd.DataFrame) -> pd.DataFrame:
    """One row per hierarchical run: its best score against its star twin's."""
    rows = []
    for _, run in hier[hier['topology'] == 'hierarchical'].iterrows():
        rounds = read_rounds(run['rounds_file'])
        period = int(run['cloud_period'])
        at = cloud_rounds(run['global_epoch'], period)
        hier_best, hier_round = best_at(rounds, at)
        if np.isnan(hier_best):
            hier_best, hier_round = float(run.get('best_f1', np.nan)), run.get('best_round')

        twin = star_twin(star, run)
        twin_rounds = read_rounds(twin['rounds_file']) if twin is not None else pd.DataFrame()
        star_same, _ = best_at(twin_rounds, at)
        star_all, _ = best_at(twin_rounds)
        if twin is not None and np.isnan(star_all):
            star_all = float(twin.get('best_f1', np.nan))

        to_cloud, star_traffic = traffic_to_cloud(rounds)
        rows.append({
            'algorithm': run['aggregation_algorithm'],
            'cloud_rule': run.get('cloud_aggregation_algorithm', run['aggregation_algorithm']),
            'alpha': run['dirichlet_alpha'],
            'grouping': run['edge_grouping'],
            'cloud_period': period,
            'encryption': run.get('encryption_mode', 'no_encryption'),
            'hier_f1': hier_best,
            'hier_round': hier_round,
            'star_f1_same_rounds': star_same,
            'star_f1_all_rounds': star_all,
            'diff_same_rounds': hier_best - star_same,
            'diff_half_width': difference_half_width(),
            'cloud_MB': to_cloud / 1e6,
            'star_server_MB': star_traffic / 1e6,
            'traffic_ratio': (to_cloud / star_traffic) if star_traffic else np.nan,
            'duration_min': float(run.get('total_duration', np.nan)) / 60.0,
        })
    return pd.DataFrame(rows)


def feddisco_levels_table(comparison: pd.DataFrame, alpha: float = 0.1,
                          grouping: str = 'similar', period: int = 3) -> pd.DataFrame:
    """Best F1 for edge rule x cloud rule, at one cell of the grid."""
    cell = comparison[np.isclose(comparison['alpha'], alpha)
                      & (comparison['grouping'] == grouping)
                      & (comparison['cloud_period'] == period)
                      & (comparison['encryption'] == 'no_encryption')
                      & comparison['algorithm'].isin(['FedAvg', 'FedDisco'])
                      & comparison['cloud_rule'].isin(['FedAvg', 'FedDisco'])]
    if cell.empty:
        return pd.DataFrame()
    return cell.pivot_table(index='algorithm', columns='cloud_rule',
                            values='hier_f1', aggfunc='last')


def encryption_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Each encrypted run against its plaintext twin: time and agreement.

    `max_round_gap` is the largest per-round difference in F1 between the two;
    the encrypted path reproduces the plaintext arithmetic (exactly for the
    size-weighted rules, to ~3e-7 relative in the weights for FedDisco), so a
    gap well beyond the spread between two runs of one configuration points at
    the encrypted path rather than at the cost of encryption.
    """
    if runs.empty:
        return pd.DataFrame()
    rows = []
    keys = ['aggregation_algorithm', 'cloud_aggregation_algorithm', 'dirichlet_alpha',
            'edge_grouping', 'cloud_period', 'global_epoch']
    keys = [k for k in keys if k in runs]
    for values, group in runs.groupby(keys, dropna=False):
        modes = {row['encryption_mode']: row for _, row in group.iterrows()}
        plain, secret = modes.get('no_encryption'), modes.get('direct_encrypted_update')
        if plain is None or secret is None:
            continue
        plain_rounds, secret_rounds = read_rounds(plain['rounds_file']), read_rounds(secret['rounds_file'])
        gap = np.nan
        if 'test_f1' in plain_rounds and 'test_f1' in secret_rounds:
            joined = pd.concat([plain_rounds['test_f1'], secret_rounds['test_f1']], axis=1).dropna()
            if not joined.empty:
                gap = float((joined.iloc[:, 0] - joined.iloc[:, 1]).abs().max())
        rows.append({
            **dict(zip(keys, values if isinstance(values, tuple) else (values,))),
            'plain_f1': plain['best_f1'], 'encrypted_f1': secret['best_f1'],
            'max_round_gap': gap,
            'plain_min': plain['total_duration'] / 60.0,
            'encrypted_min': secret['total_duration'] / 60.0,
            'slowdown': secret['total_duration'] / plain['total_duration'],
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def figure_hier_vs_star(comparison: pd.DataFrame, out_stem: str) -> Tuple[str, ...]:
    """Best F1 per (algorithm, alpha): star, hierarchy similar, hierarchy diverse."""
    main = comparison[(comparison['cloud_rule'] == comparison['algorithm'])
                      & (comparison['cloud_period'] == 3)
                      & (comparison['encryption'] == 'no_encryption')]
    if main.empty:
        return ()
    alphas = sorted(main['alpha'].unique())
    fig, axes = plt.subplots(1, len(alphas), figsize=(4.6 * len(alphas), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    width = 0.25
    for axis, alpha in zip(axes, alphas):
        block = main[np.isclose(main['alpha'], alpha)]
        for i, algorithm in enumerate(ALGORITHMS):
            runs = block[block['algorithm'] == algorithm]
            if runs.empty:
                continue
            star_value = runs['star_f1_same_rounds'].iloc[0]
            points = [('star', star_value)] + [
                (g, runs[runs['grouping'] == g]['hier_f1'].iloc[0])
                for g in ('similar', 'diverse') if (runs['grouping'] == g).any()]
            for j, (label, value) in enumerate(points):
                x = i + (j - 1) * width
                axis.errorbar(x, value, yerr=score_half_width(), fmt=GROUPING_MARKERS[label],
                              color=GROUPING_COLOURS[label], capsize=3, markersize=6,
                              label=label if (i == 0) else None)
        axis.set_xticks(range(len(ALGORITHMS)))
        axis.set_xticklabels(ALGORITHMS)
        axis.set_title(rf'Dirichlet $\alpha$ = {alpha:g}')
        axis.grid(True, axis='y', alpha=0.25)
    axes[0].set_ylabel('Best weighted F1 (same rounds)')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=3,
               frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle('Hierarchy (2 edges x 4 clients, cloud every 3 rounds) vs star', fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return _save(fig, out_stem)


def figure_cloud_period(comparison: pd.DataFrame, star: pd.DataFrame, hier: pd.DataFrame,
                        out_stem: str, alpha: float = 0.1) -> Tuple[str, ...]:
    """FedAvg: F1 against the cloud period, and against the bytes that reached the cloud.

    The star is the point `cloud_period = 1`: with FedAvg and a cloud round
    every round the two topologies compute the same model.
    """
    sweep = comparison[(comparison['algorithm'] == 'FedAvg') & (comparison['cloud_rule'] == 'FedAvg')
                       & np.isclose(comparison['alpha'], alpha)
                       & (comparison['encryption'] == 'no_encryption')]
    if sweep.empty:
        return ()
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 3.8))
    # With a cloud round every round the star's best over all its rounds is
    # also its best over the cloud rounds: one point, shared by both groupings.
    star_f1 = sweep['star_f1_all_rounds'].iloc[0]
    star_mb = sweep['star_server_MB'].iloc[0]
    star_style = dict(marker=GROUPING_MARKERS['star'], color=GROUPING_COLOURS['star'],
                      label='star', zorder=4)
    left.errorbar([1], [star_f1], yerr=score_half_width(), capsize=3, **star_style)
    right.plot([star_mb], [star_f1], linestyle='none', **star_style)
    for offset, grouping in zip((0.96, 1.04), ('similar', 'diverse')):
        runs = sweep[sweep['grouping'] == grouping].sort_values('cloud_period')
        if runs.empty:
            continue
        periods = np.array(runs['cloud_period'], dtype=float)
        style = dict(marker=GROUPING_MARKERS[grouping], color=GROUPING_COLOURS[grouping],
                     label=grouping)
        # The dotted segment joins each grouping to the shared star point.
        left.plot([1, periods[0] * offset], [star_f1, runs['hier_f1'].iloc[0]],
                  linestyle=':', color=GROUPING_COLOURS[grouping], linewidth=1)
        left.errorbar(periods * offset, runs['hier_f1'], yerr=score_half_width(),
                      capsize=3, **style)
        right.plot(runs['cloud_MB'], runs['hier_f1'], **style)
    left.set_xscale('log')
    left.set_xticks([1, 3, 5, 10])
    left.set_xticklabels(['1\n(star)', '3', '5', '10'])
    left.set_xlabel('cloud period (rounds between cloud aggregations)')
    left.set_ylabel('Best weighted F1')
    right.set_xscale('log')
    right.set_xlabel('MB exchanged with the cloud, whole run')
    for axis in (left, right):
        axis.grid(True, alpha=0.25)
        axis.legend(frameon=False, fontsize=8)
    fig.suptitle(rf'FedAvg, $\alpha$ = {alpha:g}: communication against accuracy', fontsize=10)
    fig.tight_layout()
    return _save(fig, out_stem)


def figure_curves(hier: pd.DataFrame, star: pd.DataFrame, out_stem: str,
                  alpha: float = 0.1, period: int = 3) -> Tuple[str, ...]:
    """F1 per evaluated round, one panel per algorithm: star, similar, diverse."""
    runs = hier[(hier['topology'] == 'hierarchical')
                & np.isclose(pd.to_numeric(hier['dirichlet_alpha']), alpha)
                & (pd.to_numeric(hier['cloud_period']) == period)
                & (hier['aggregation_algorithm'] == hier['cloud_aggregation_algorithm'])
                & (hier.get('encryption_mode', 'no_encryption') == 'no_encryption')]
    if runs.empty:
        return ()
    fig, axes = plt.subplots(1, len(ALGORITHMS), figsize=(13, 3.6), sharey=True)
    for axis, algorithm in zip(axes, ALGORITHMS):
        block = runs[runs['aggregation_algorithm'] == algorithm]
        star_drawn = False
        for _, run in block.iterrows():
            rounds = read_rounds(run['rounds_file'])
            if 'test_f1' in rounds:
                series = rounds['test_f1'].dropna()
                axis.plot(series.index, series.values, marker=GROUPING_MARKERS[run['edge_grouping']],
                          color=GROUPING_COLOURS[run['edge_grouping']], markersize=4,
                          label=f"hier {run['edge_grouping']}")
            twin = star_twin(star, run)
            if twin is not None and not star_drawn:
                star_rounds = read_rounds(twin['rounds_file'])
                if 'test_f1' in star_rounds:
                    series = star_rounds['test_f1'].dropna()
                    axis.plot(series.index, series.values, color=GROUPING_COLOURS['star'],
                              alpha=0.6, linewidth=1.2, label='star')
                    star_drawn = True
        axis.set_title(algorithm)
        axis.set_xlabel('round')
        axis.grid(True, alpha=0.25)
        axis.legend(frameon=False, fontsize=7)
    axes[0].set_ylabel('Weighted F1')
    fig.suptitle(rf'$\alpha$ = {alpha:g}, cloud every {period} rounds', fontsize=10)
    fig.tight_layout()
    return _save(fig, out_stem)


def _save(figure: plt.Figure, stem: str) -> Tuple[str, ...]:
    os.makedirs(os.path.dirname(stem) or '.', exist_ok=True)
    paths = (f'{stem}.pdf', f'{stem}.png')
    for path in paths:
        figure.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(figure)
    return paths


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def _markdown(title: str, frame: pd.DataFrame, note: str = '') -> str:
    if frame is None or frame.empty:
        return f'## {title}\n\n_No data._\n'
    try:
        body = frame.to_markdown(floatfmt='.4f')
    except ImportError:  # pandas renders Markdown through the optional `tabulate`
        body = '```\n' + frame.to_string(float_format=lambda v: f'{v:.4f}') + '\n```'
    return f'## {title}\n\n{note}{body}\n'


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--star', default='results/part_a',
                        help='directory of the star grid (run-level CSV + runs/)')
    parser.add_argument('--hier', default='results/hierarchy',
                        help='directory of the hierarchical grid')
    parser.add_argument('--encryption', default='results/hierarchy_encryption',
                        help='directory of the encrypted/plaintext twin runs')
    parser.add_argument('--out', default='results/hierarchy/figures')
    args = parser.parse_args(argv)

    star = load_source(args.star)
    hier = load_source(args.hier)
    encryption = load_source(args.encryption)
    print(f'Loaded {len(star)} star runs, {len(hier)} hierarchical runs, '
          f'{len(encryption)} encryption runs.')

    comparison = comparison_table(hier, star) if not hier.empty else pd.DataFrame()
    sections = [
        '# Hierarchical topology: results\n',
        _markdown('Hierarchy vs star', comparison,
                  'Star scores are taken at the hierarchical run\'s cloud rounds '
                  '(`star_f1_same_rounds`); `star_f1_all_rounds` is the star\'s own best. '
                  '`diff_half_width` is the 95% half-width a difference had to beat.\n\n'),
        _markdown('FedDisco per level (rows: edge rule, columns: cloud rule)',
                  feddisco_levels_table(comparison) if not comparison.empty else pd.DataFrame()),
        _markdown('Encryption: each encrypted run against its plaintext twin',
                  encryption_table(encryption if not encryption.empty else
                                   hier[hier['topology'] == 'hierarchical'] if not hier.empty
                                   else pd.DataFrame())),
    ]
    os.makedirs(args.out, exist_ok=True)
    tables_path = os.path.join(args.out, 'hierarchy_tables.md')
    with open(tables_path, 'w') as handle:
        handle.write('\n'.join(sections))
    print(f'Wrote {tables_path}')

    if not comparison.empty:
        for paths in (figure_hier_vs_star(comparison, os.path.join(args.out, 'hier_vs_star')),
                      figure_cloud_period(comparison, star, hier, os.path.join(args.out, 'cloud_period')),
                      figure_curves(hier, star, os.path.join(args.out, 'curves'))):
            for path in paths:
                print(f'Wrote {path}')


if __name__ == '__main__':
    main()
