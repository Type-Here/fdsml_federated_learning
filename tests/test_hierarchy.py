"""The policy half of the hierarchical topology: config, calendar, grouping, weights."""

import numpy as np
import pytest

from aggregation_policy import feddisco_weights, label_distribution_discrepancy
from hierarchy import (GROUPINGS, assign_edges, edge_label_counts,
                       is_cloud_round, is_hierarchical, level_weights,
                       natural_client_order, spec_from_config,
                       _balanced_partitions, _count_balanced_partitions)

C = 6  # classes, small enough to read the fixtures by eye


def hier_config(**overrides):
    config = {
        "topology": "hierarchical",
        "num_clients": 8,
        "num_edges": 2,
        "cloud_period": 3,
        "global_epoch": 30,
        "edge_grouping": "contiguous",
        "aggregation_algorithm": "FedAvg",
        "models_percentage": 1,
    }
    config.update(overrides)
    return config


def one_hot_stats():
    """8 clients, each concentrated on one of two 'regions' of the label space.

    Clients 0, 2, 4, 6 hold classes 0-2; clients 1, 3, 5, 7 hold classes 3-5.
    So the contiguous split (0-3 | 4-7) mixes the regions, the skew-maximising
    split separates them, and the two data-aware groupings must disagree.
    """
    stats = {}
    for k in range(8):
        counts = np.zeros(C)
        if k % 2 == 0:
            counts[0:3] = [30 + k, 20, 10]
        else:
            counts[3:6] = [30 + k, 20, 10]
        stats[f"client_{k}"] = counts
    return stats


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
def test_star_is_the_default_topology():
    assert not is_hierarchical({})
    assert not is_hierarchical({"topology": "star"})
    assert is_hierarchical({"topology": "hierarchical"})


def test_spec_reads_the_configuration():
    spec = spec_from_config(hier_config(aggregation_algorithm="FedDisco",
                                        feddisco_a=0.3, feddisco_b=0.05))
    assert spec.num_edges == 2
    assert spec.clients_per_edge == 4
    assert spec.cloud_period == 3
    assert spec.edge_algorithm == "FedDisco"
    # The cloud runs the edge's rule unless told otherwise.
    assert spec.cloud_algorithm == "FedDisco"
    assert (spec.feddisco_a, spec.feddisco_b) == (0.3, 0.05)


def test_cloud_rule_can_differ_from_the_edge_rule():
    spec = spec_from_config(hier_config(aggregation_algorithm="FedDisco",
                                        cloud_aggregation_algorithm="FedAvg"))
    assert (spec.edge_algorithm, spec.cloud_algorithm) == ("FedDisco", "FedAvg")


@pytest.mark.parametrize("overrides, fragment", [
    ({"global_epoch": 31}, "multiple of cloud_period"),
    ({"num_clients": 7}, "multiple of num_edges"),
    ({"cloud_period": 0}, "cloud_period must be"),
    ({"num_edges": 0}, "num_edges must be"),
    ({"edge_grouping": "geographic"}, "Unknown edge_grouping"),
    ({"aggregation_algorithm": "FIPA"}, "edge level"),
    ({"cloud_aggregation_algorithm": "FIPA"}, "cloud level"),
    ({"models_percentage": 0.5}, "models_percentage"),
])
def test_spec_refuses_configurations_that_would_run_wrong(overrides, fragment):
    with pytest.raises(ValueError, match=fragment):
        spec_from_config(hier_config(**overrides))


def test_spec_refuses_a_star_configuration():
    with pytest.raises(ValueError, match="topology"):
        spec_from_config(hier_config(topology="star"))


# ---------------------------------------------------------------------------
# Calendar
# ---------------------------------------------------------------------------
def test_cloud_rounds_with_period_three():
    cloud = [r for r in range(30) if is_cloud_round(r, 3)]
    assert cloud == [2, 5, 8, 11, 14, 17, 20, 23, 26, 29]


def test_period_one_is_a_cloud_round_every_round():
    assert all(is_cloud_round(r, 1) for r in range(10))


def test_the_last_round_is_a_cloud_round_whenever_the_spec_validates():
    for period in (1, 2, 3, 5, 10):
        spec = spec_from_config(hier_config(cloud_period=period))
        assert is_cloud_round(30 - 1, spec.cloud_period)


# ---------------------------------------------------------------------------
# Grouping
# ---------------------------------------------------------------------------
def test_natural_order_puts_client_10_after_client_9():
    ids = ["client_10", "client_2", "client_1", "client_9"]
    assert natural_client_order(ids) == ["client_1", "client_2", "client_9", "client_10"]


def test_partitions_are_complete_and_unique():
    partitions = list(_balanced_partitions(list(range(8)), 2))
    assert len(partitions) == 35 == _count_balanced_partitions(8, 2)
    canonical = {frozenset(frozenset(g) for g in p) for p in partitions}
    assert len(canonical) == 35
    assert _count_balanced_partitions(8, 4) == len(list(_balanced_partitions(list(range(8)), 4)))


@pytest.mark.parametrize("strategy", GROUPINGS)
def test_every_client_lands_in_exactly_one_edge_of_equal_size(strategy):
    assignment = assign_edges(one_hot_stats(), 2, strategy, seed=7)
    assert sorted(assignment) == natural_client_order(list(one_hot_stats()))
    sizes = np.bincount(list(assignment.values()))
    assert list(sizes) == [4, 4]


def test_contiguous_follows_the_client_numbering():
    assignment = assign_edges(one_hot_stats(), 2, "contiguous")
    assert [assignment[f"client_{k}"] for k in range(8)] == [0, 0, 0, 0, 1, 1, 1, 1]


def test_assignment_does_not_depend_on_connection_order():
    stats = one_hot_stats()
    reversed_stats = dict(reversed(list(stats.items())))
    for strategy in GROUPINGS:
        assert assign_edges(stats, 2, strategy, seed=3) == \
            assign_edges(reversed_stats, 2, strategy, seed=3)


def test_random_is_seeded():
    stats = one_hot_stats()
    assert assign_edges(stats, 2, "random", seed=1) == assign_edges(stats, 2, "random", seed=1)
    different = {tuple(sorted(assign_edges(stats, 2, "random", seed=s).items()))
                 for s in range(10)}
    assert len(different) > 1


def _total_skew(stats, assignment):
    return sum(label_distribution_discrepancy(c)
               for c in edge_label_counts(stats, assignment).values())


def test_similar_separates_the_regions_and_diverse_mixes_them():
    stats = one_hot_stats()
    similar = assign_edges(stats, 2, "similar")
    diverse = assign_edges(stats, 2, "diverse")

    # similar: the even clients (classes 0-2) share an edge, the odd ones the other.
    assert len({similar[f"client_{k}"] for k in (0, 2, 4, 6)}) == 1
    assert len({similar[f"client_{k}"] for k in (1, 3, 5, 7)}) == 1
    # diverse: each edge holds two clients of each region.
    for edge in (0, 1):
        members = [k for k in range(8) if diverse[f"client_{k}"] == edge]
        assert sum(k % 2 == 0 for k in members) == 2

    assert _total_skew(stats, similar) > _total_skew(stats, diverse)


def test_similar_and_diverse_are_the_extremes_of_all_partitions():
    rng = np.random.default_rng(0)
    stats = {f"client_{k}": rng.dirichlet(np.full(C, 0.3)) * 100 for k in range(8)}
    ids = natural_client_order(list(stats))
    skews = []
    for partition in _balanced_partitions(list(range(8)), 2):
        assignment = {ids[i]: e for e, g in enumerate(partition) for i in g}
        skews.append(_total_skew(stats, assignment))
    assert np.isclose(_total_skew(stats, assign_edges(stats, 2, "similar")), max(skews))
    assert np.isclose(_total_skew(stats, assign_edges(stats, 2, "diverse")), min(skews))


def test_edge_label_counts_sum_the_clients():
    stats = one_hot_stats()
    totals = edge_label_counts(stats, assign_edges(stats, 2, "contiguous"))
    np.testing.assert_array_equal(
        totals[0], sum(stats[f"client_{k}"] for k in range(4)))
    # The source arrays are not modified by the summation.
    assert stats["client_0"][0] == 30


def test_uneven_split_and_unknown_strategy_raise():
    with pytest.raises(ValueError, match="evenly"):
        assign_edges(one_hot_stats(), 3)
    with pytest.raises(ValueError, match="Unknown edge_grouping"):
        assign_edges(one_hot_stats(), 2, "geographic")


# ---------------------------------------------------------------------------
# Level weights
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("rule", ["FedAvg", "FedProx", "FedLC"])
def test_size_weighted_levels_are_proportional_to_size(rule):
    np.testing.assert_allclose(level_weights(rule, [100, 300], [0.9, 0.1]), [0.25, 0.75])


def test_feddisco_level_is_the_feddisco_rule():
    sizes, d = [100, 300, 200], [0.6, 0.1, 0.3]
    np.testing.assert_allclose(level_weights("FedDisco", sizes, d, a=0.5, b=0.1),
                               feddisco_weights(sizes, d, a=0.5, b=0.1))


def test_fipa_has_no_level_weights():
    with pytest.raises(ValueError, match="FIPA"):
        level_weights("FIPA", [1, 1], [0, 0])


def test_folded_weights_of_two_size_weighted_levels_are_the_star_weights():
    # The identity the whole topology rests on, in weight form:
    # (n_k / N_e) * (N_e / N) = n_k / N.
    sizes = {"e0": [120, 80, 200, 100], "e1": [50, 300, 150, 0]}
    edge_sizes = [sum(v) for v in sizes.values()]
    cloud = level_weights("FedAvg", edge_sizes, [0, 0])
    folded = np.concatenate([
        level_weights("FedAvg", s, [0] * len(s)) * cloud[e]
        for e, s in enumerate(sizes.values())])
    flat = np.concatenate(list(sizes.values())) / sum(edge_sizes)
    np.testing.assert_allclose(folded, flat)
