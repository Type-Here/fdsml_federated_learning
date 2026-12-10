"""Hierarchical topology: the decisions, without the arithmetic on models.

A hierarchical federation replicates the star on two levels: clients report to
an **edge** aggregator, edges report to the **cloud**. Each edge is the centre
of a star for its own clients and a leaf of the cloud's star.

    round r:   client k  -> trains on the model of ITS edge
               edge e    -> aggregates its own clients, every round
               cloud     -> aggregates the edges every `cloud_period` rounds,
                            and every edge restarts from the global model

This module holds the small amount of policy that topology needs - validating
the configuration, the round calendar, which client sits under which edge, and
the per-level aggregation weights - as pure functions over numbers. The state
machine that applies them to model weights, in plaintext or under Paillier, is
`hierarchical_aggregation.py`. Both are torch-free on purpose, like
`aggregation_policy`: they are the parts that decide what a run computes, so
they are the parts worth being able to test on a machine without a GPU stack.

One fact shapes everything below. With a size-weighted rule (FedAvg) and a
cloud aggregation every round, the hierarchy computes exactly what the star
does: the cloud's sum of the edges' sums `sum_e sum_{k in e} n_k W_k` is the
star's `sum_k n_k W_k`, only grouped differently. The topology only changes
the result through the levers configured here:

  - `cloud_period > 1`: edges train apart between two synchronisations;
  - `edge_grouping`: who shares an edge decides how skewed each edge is;
  - a non-linear rule (FedDisco): applied per level it is a different rule
    from the one applied to all clients at once.
"""

import itertools
import re
from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence

import numpy as np

from aggregation_policy import (FEDDISCO_DEFAULT_A, FEDDISCO_DEFAULT_B,
                                SUM_WEIGHTED_BY_SIZE, feddisco_weights,
                                label_distribution_discrepancy)

TOPOLOGY_STAR = "star"
TOPOLOGY_HIERARCHICAL = "hierarchical"

# How clients are assigned to edges.
#   contiguous : client_0..client_{m-1} to edge 0, the next m to edge 1, ...
#                (m = clients per edge). Ignores the data entirely.
#   random     : a seeded permutation, then contiguous chunks.
#   similar    : the assignment that makes the edges as label-skewed as
#                possible - clients with alike label distributions share an
#                edge. The realistic case: signs from one region look alike.
#   diverse    : the assignment that makes every edge as close to balanced as
#                possible - each edge becomes nearly IID.
GROUPINGS = ("contiguous", "random", "similar", "diverse")

# The rules a level of the hierarchy can run. The size-weighted family and
# FedDisco are both linear in the client models once their weights are known,
# so they can be applied per level and folded into one weight per client.
#
# FIPA is not here, and not by omission: its consensus curvature
# `H = sum_m a_m H_m` is defined over all the clients of a round, and the
# encrypted route fuses a per-client operator built from that global H. A
# per-edge FIPA would be a different algorithm with its own design.
HIERARCHY_RULES = SUM_WEIGHTED_BY_SIZE + ("FedDisco",)

# Above this many candidate partitions the exhaustive search for `similar` /
# `diverse` stops being instant. 8 clients in 2 edges are 35 partitions, 16 in
# 4 are 2.6 million; nothing planned comes near the limit, and a configuration
# that does should fail loudly rather than hang the server at startup.
MAX_PARTITIONS = 200_000


@dataclass(frozen=True)
class HierarchySpec:
    """A validated hierarchical configuration.

    Attributes:
        num_edges: how many edge aggregators.
        clients_per_edge: `num_clients / num_edges`; edges are equal in size.
        cloud_period: rounds between two cloud aggregations (`kappa_2` in the
            literature). 1 = the cloud aggregates every round.
        edge_grouping: one of `GROUPINGS`.
        edge_algorithm: the rule each edge applies to its clients. It is the
            configured `aggregation_algorithm`, because it is also what the
            clients are told to train with.
        cloud_algorithm: the rule the cloud applies to the edges.
        feddisco_a, feddisco_b: FedDisco's two dials, shared by both levels.
    """
    num_edges: int
    clients_per_edge: int
    cloud_period: int
    edge_grouping: str
    edge_algorithm: str
    cloud_algorithm: str
    feddisco_a: float = FEDDISCO_DEFAULT_A
    feddisco_b: float = FEDDISCO_DEFAULT_B


def is_hierarchical(config: Mapping) -> bool:
    """True when the configuration asks for the hierarchical topology."""
    return config.get("topology", TOPOLOGY_STAR) == TOPOLOGY_HIERARCHICAL


def spec_from_config(config: Mapping) -> HierarchySpec:
    """Read and validate the hierarchical keys of a run configuration.

    Every check here guards against a run that would otherwise start and
    produce a plausible wrong result, not against a crash:

      - `global_epoch` must be a multiple of `cloud_period`, so the last round
        is a cloud round. Otherwise the final rounds of training live only in
        the edges, the checkpoint is a global model from up to
        `cloud_period - 1` rounds earlier, and nothing says so.
      - clients must split evenly across edges, so the groupings compare edges
        of the same size.
      - `models_percentage` must be 1: with a random subset of clients per
        round an edge can be left with nobody to aggregate.
      - FIPA is refused at either level (see `HIERARCHY_RULES`).

    Raises:
        ValueError: on any of the above, naming the key to change.
    """
    if not is_hierarchical(config):
        raise ValueError(
            f"spec_from_config called on a '{config.get('topology', TOPOLOGY_STAR)}' "
            f"configuration; set topology to '{TOPOLOGY_HIERARCHICAL}'.")

    num_clients = int(config["num_clients"])
    num_edges = int(config.get("num_edges", 2))
    cloud_period = int(config.get("cloud_period", 1))
    grouping = config.get("edge_grouping", "contiguous")
    edge_algorithm = config.get("aggregation_algorithm", "FedAvg")
    cloud_algorithm = config.get("cloud_aggregation_algorithm") or edge_algorithm
    global_epoch = int(config["global_epoch"])

    if num_edges < 1:
        raise ValueError(f"num_edges must be >= 1, got {num_edges}.")
    if num_clients % num_edges != 0:
        raise ValueError(
            f"num_clients ({num_clients}) must be a multiple of num_edges "
            f"({num_edges}) so that every edge holds the same number of clients.")
    if cloud_period < 1:
        raise ValueError(f"cloud_period must be >= 1, got {cloud_period}.")
    if global_epoch % cloud_period != 0:
        raise ValueError(
            f"global_epoch ({global_epoch}) must be a multiple of cloud_period "
            f"({cloud_period}), so that the last round is a cloud round and the "
            f"saved model is a global one.")
    if grouping not in GROUPINGS:
        raise ValueError(
            f"Unknown edge_grouping '{grouping}'. Known: {', '.join(GROUPINGS)}.")
    for level, algorithm in (("edge", edge_algorithm), ("cloud", cloud_algorithm)):
        if algorithm not in HIERARCHY_RULES:
            raise ValueError(
                f"'{algorithm}' cannot run at the {level} level of a hierarchical "
                f"topology. Supported: {', '.join(HIERARCHY_RULES)}.")
    if float(config.get("models_percentage", 1)) != 1.0:
        raise ValueError(
            "models_percentage must be 1 with the hierarchical topology: with a "
            "subset of clients per round an edge can have nobody to aggregate.")

    return HierarchySpec(
        num_edges=num_edges,
        clients_per_edge=num_clients // num_edges,
        cloud_period=cloud_period,
        edge_grouping=grouping,
        edge_algorithm=edge_algorithm,
        cloud_algorithm=cloud_algorithm,
        feddisco_a=float(config.get("feddisco_a", FEDDISCO_DEFAULT_A)),
        feddisco_b=float(config.get("feddisco_b", FEDDISCO_DEFAULT_B)),
    )


def is_cloud_round(round_number: int, cloud_period: int) -> bool:
    """Whether the cloud aggregates at the end of `round_number` (from 0).

    Rounds are counted from 0, as `FederatedServer.current_round` does, so with
    `cloud_period = 3` the cloud rounds are 2, 5, 8, ... - the third, sixth,
    ninth round - and with a `global_epoch` that is a multiple of the period
    the last round is always one of them.
    """
    if cloud_period < 1:
        raise ValueError(f"cloud_period must be >= 1, got {cloud_period}.")
    return (round_number + 1) % cloud_period == 0


# ---------------------------------------------------------------------------
# Who sits under which edge
# ---------------------------------------------------------------------------
def natural_client_order(client_ids: Sequence[str]) -> List[str]:
    """Sort ids so that `client_10` comes after `client_9`, not after `client_1`.

    The assignment must not depend on the order in which the clients happened to
    connect, and a plain string sort would put `client_10` between `client_1`
    and `client_2`.
    """
    def key(client_id: str):
        return [int(part) if part.isdigit() else part
                for part in re.split(r"(\d+)", client_id)]
    return sorted(client_ids, key=key)


def _balanced_partitions(items: Sequence[int], num_groups: int):
    """Every way of splitting `items` into `num_groups` groups of equal size.

    Each partition is produced once: the first group always contains the first
    remaining item, so permuting the groups does not yield duplicates. For 8
    items in 2 groups that is C(7,3) = 35 partitions.
    """
    if num_groups == 1:
        yield [list(items)]
        return
    size = len(items) // num_groups
    first, rest = items[0], items[1:]
    for companions in itertools.combinations(rest, size - 1):
        group = [first, *companions]
        remaining = [i for i in rest if i not in companions]
        for others in _balanced_partitions(remaining, num_groups - 1):
            yield [group, *others]


def _count_balanced_partitions(num_items: int, num_groups: int) -> int:
    """`num_items! / ((size!)^groups * groups!)`, without enumerating."""
    from math import comb, factorial
    size = num_items // num_groups
    count, left = 1, num_items
    for _ in range(num_groups):
        count *= comb(left, size)
        left -= size
    return count // factorial(num_groups)


def edge_label_counts(client_stats: Mapping[str, Sequence[float]],
                      assignment: Mapping[str, int]) -> Dict[int, np.ndarray]:
    """Per-class counts of each edge: the sum of its clients' counts.

    This is the label distribution the cloud sees when it weighs an edge, and
    the one the `similar` / `diverse` groupings optimise.
    """
    totals: Dict[int, np.ndarray] = {}
    for client_id, edge in assignment.items():
        counts = np.asarray(client_stats[client_id], dtype=float).ravel()
        totals[edge] = totals[edge] + counts if edge in totals else counts.copy()
    return totals


def assign_edges(client_stats: Mapping[str, Sequence[float]], num_edges: int,
                 strategy: str = "contiguous", seed: int = 42) -> Dict[str, int]:
    """Assign every client to one edge, `{client_id: edge_index}`.

    Edges are numbered from 0 and hold the same number of clients.

    The two data-aware strategies optimise one quantity with opposite signs:

        d_e = || D_e - u ||_2     how far edge e's label distribution is from
                                  uniform, where D_e = the edge's summed
                                  per-class counts as fractions and
                                  u = (1/C, ..., 1/C), C = number of classes.
                                  The same `d_k` FedDisco computes for a
                                  client, computed on the edge's pooled data.

        similar  ->  argmax  sum_e d_e     edges as skewed as possible
        diverse  ->  argmin  sum_e d_e     edges as balanced as possible

    Both are found by trying every balanced partition (35 for 8 clients in 2
    edges), so there is no heuristic to justify. Ties go to the first partition
    in enumeration order, which is fixed by the natural order of the client ids:
    the same statistics always give the same assignment.

    Args:
        client_stats: `{client_id: per-class sample counts}`, as the server
            collects them at `client_ready`.
        num_edges: how many edges; must divide the number of clients.
        strategy: one of `GROUPINGS`.
        seed: used by `random` only.

    Raises:
        ValueError: unknown strategy, uneven split, or too many partitions to
            search exhaustively.
    """
    ids = natural_client_order(list(client_stats))
    if num_edges < 1 or len(ids) % num_edges != 0:
        raise ValueError(
            f"{len(ids)} clients cannot be split evenly into {num_edges} edges.")
    per_edge = len(ids) // num_edges

    if strategy == "contiguous":
        return {cid: index // per_edge for index, cid in enumerate(ids)}
    if strategy == "random":
        order = np.random.default_rng(seed).permutation(len(ids))
        return {ids[i]: rank // per_edge for rank, i in enumerate(order)}
    if strategy not in ("similar", "diverse"):
        raise ValueError(
            f"Unknown edge_grouping '{strategy}'. Known: {', '.join(GROUPINGS)}.")

    candidates = _count_balanced_partitions(len(ids), num_edges)
    if candidates > MAX_PARTITIONS:
        raise ValueError(
            f"'{strategy}' grouping would search {candidates} partitions of "
            f"{len(ids)} clients into {num_edges} edges; the limit is "
            f"{MAX_PARTITIONS}.")

    counts = [np.asarray(client_stats[cid], dtype=float).ravel() for cid in ids]
    sign = 1.0 if strategy == "similar" else -1.0
    best_score, best_partition = -np.inf, None
    for partition in _balanced_partitions(list(range(len(ids))), num_edges):
        total_skew = sum(
            label_distribution_discrepancy(np.sum([counts[i] for i in group], axis=0))
            for group in partition)
        score = sign * total_skew
        if score > best_score:
            best_score, best_partition = score, partition

    return {ids[i]: edge for edge, group in enumerate(best_partition) for i in group}


# ---------------------------------------------------------------------------
# The weights one level of the hierarchy gives its children
# ---------------------------------------------------------------------------
def level_weights(rule: str, sizes: Sequence[float],
                  discrepancies: Sequence[float],
                  a: float = FEDDISCO_DEFAULT_A,
                  b: float = FEDDISCO_DEFAULT_B) -> np.ndarray:
    """Normalised weights one level gives its children, summing to 1.

    A "child" is a client when the level is an edge, and an edge when the level
    is the cloud. The same two rules apply at both:

        size-weighted (FedAvg, FedProx, FedLC):  w_c = n_c / sum_j n_j
        FedDisco:                                w_c = ReLU(n_c/N - a d_c + b) / Z

    where `n_c` = the child's training samples (for an edge, the sum over its
    clients), `d_c` = its label-distribution discrepancy (for an edge, computed
    on its pooled counts), and `Z` normalises.

    Normalised weights are what lets two levels be folded into one weight per
    client - `W_k = w_k^edge * w_e^cloud` - which is how the hierarchy applies
    both levels with a single multiplication per client model. When both levels
    are size-weighted the caller does not use this at all and multiplies by the
    integer sizes instead, which keeps the plaintext and encrypted paths
    identical to the star's.

    Raises:
        ValueError: for a rule outside `HIERARCHY_RULES`.
    """
    n = np.asarray(sizes, dtype=float).ravel()
    if rule in SUM_WEIGHTED_BY_SIZE:
        total = n.sum()
        return n / total if total > 0 else np.full(n.size, 1.0 / max(n.size, 1))
    if rule == "FedDisco":
        return feddisco_weights(n, discrepancies, a=a, b=b)
    raise ValueError(
        f"'{rule}' cannot run at a level of a hierarchical topology. "
        f"Supported: {', '.join(HIERARCHY_RULES)}.")
