"""The hierarchical state machine, checked against the star it generalises.

The reference is the real star code path - `ExtendedAggregator`, reached by
replacing the one torch-dependent module (`model_manager`) with a stub, as
`test_aggregator_fipa.py` does - not a re-derivation of it. So "the hierarchy
with a cloud aggregation every round computes what the star computes" is
checked against the code that produced every existing result.

Encrypted cases use a real 128-bit Paillier keypair, the Trusted Authority's
length, on models small enough to encrypt in well under a second.
"""

import logging
import sys
import types

import numpy as np
import pytest
from phe import paillier

from aggregation_policy import (FEDDISCO_ENCRYPTED_SCALE, feddisco_weights,
                                label_distribution_discrepancy)
from hierarchy import spec_from_config, level_weights
from utils import decrypt_weights, encrypt_weights

SHAPES = [(2, 3), (3,)]
NUM_CLIENTS = 8
C = 6


def _install_model_manager_stub():
    module = types.ModuleType("model_manager")

    class ModelManager:
        def __init__(self, config, dataset_path):
            pass

        def get_weights(self):
            return [np.zeros(s, dtype=np.float32) for s in SHAPES]

    module.ModelManager = ModelManager
    sys.modules["model_manager"] = module


_install_model_manager_stub()

from aggregator_ext import ExtendedAggregator  # noqa: E402
from hierarchical_aggregation import HierarchicalAggregation, NodeModel  # noqa: E402

LOGGER = logging.getLogger("test-hierarchy")
PUBLIC_KEY, PRIVATE_KEY = paillier.generate_paillier_keypair(n_length=128)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
def client_ids():
    return [f"client_{k}" for k in range(NUM_CLIENTS)]


def label_stats(seed=0):
    """Skewed per-class counts, one row per client, like a Dirichlet split."""
    rng = np.random.default_rng(seed)
    return {cid: np.round(rng.dirichlet(np.full(C, 0.4)) * 400) + 1
            for cid in client_ids()}


def train_sizes(stats):
    return {cid: int(c.sum()) for cid, c in stats.items()}


def models(seed, integer_valued=False):
    rng = np.random.default_rng(seed)
    out = {}
    for cid in client_ids():
        if integer_valued:
            # Every partial sum stays exactly representable in float32, so any
            # difference between the two topologies would be algebra, not rounding.
            out[cid] = [rng.integers(-8, 8, size=s).astype(np.float32) for s in SHAPES]
        else:
            out[cid] = [rng.normal(size=s).astype(np.float32) for s in SHAPES]
    return out


def updates_from(weights, sizes, encrypted=False, order=None):
    order = order or client_ids()
    return [{
        "client_id": cid,
        "train_size": sizes[cid],
        "payload_kind": "weights",
        "weights": encrypt_weights(PUBLIC_KEY, weights[cid]) if encrypted else weights[cid],
    } for cid in order]


def spec(**overrides):
    config = {
        "topology": "hierarchical", "num_clients": NUM_CLIENTS, "num_edges": 2,
        "cloud_period": 1, "global_epoch": 30, "edge_grouping": "contiguous",
        "aggregation_algorithm": "FedAvg", "models_percentage": 1,
    }
    config.update(overrides)
    return spec_from_config(config)


def hierarchy(stats, encrypted=False, **overrides):
    initial = [np.zeros(s, dtype=np.float32) for s in SHAPES]
    if encrypted:
        initial = encrypt_weights(PUBLIC_KEY, initial)
    return HierarchicalAggregation(spec(**overrides), initial, stats, encrypted,
                                   seed=42, logger=LOGGER)


def star(algorithm="FedAvg", encrypted=False):
    return ExtendedAggregator({
        "model_name": "stub", "aggregation_algorithm": algorithm,
        "encryption_mode": "direct_encrypted_update" if encrypted else "no_encryption",
    }, LOGGER)


def parameters(node: NodeModel, encrypted=False):
    """What a client reconstructs: decrypt, then divide by the denominator."""
    weights = decrypt_weights(PRIVATE_KEY, node.weights) if encrypted else node.weights
    if node.denominator > 0:
        return [np.asarray(w, dtype=np.float64) / node.denominator for w in weights]
    return [np.asarray(w, dtype=np.float64) for w in weights]


# ---------------------------------------------------------------------------
# The identity: cloud every round + size-weighted rules = the star
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("algorithm", ["FedAvg", "FedProx"])
@pytest.mark.parametrize("grouping", ["contiguous", "similar", "diverse", "random"])
def test_period_one_reproduces_the_star_exactly_on_representable_values(algorithm, grouping):
    stats = label_stats()
    sizes = train_sizes(stats)
    weights = models(1, integer_valued=True)

    reference = star(algorithm)
    reference.aggregate_weights(updates_from(weights, sizes), algorithm)

    tree = hierarchy(stats, aggregation_algorithm=algorithm, edge_grouping=grouping)
    outcome = tree.aggregate(0, updates_from(weights, sizes))

    assert outcome.cloud_round
    for got, want in zip(tree.global_model.weights, reference.current_weights):
        np.testing.assert_array_equal(got, want)
    # Same denominator the star sends: N, because the payload is sum_k n_k W_k.
    assert tree.global_model.denominator == reference.client_denominator(sum(sizes.values()))


def test_period_one_matches_the_star_to_float32_rounding_on_real_values():
    stats = label_stats()
    sizes = train_sizes(stats)
    weights = models(2)
    reference = star()
    reference.aggregate_weights(updates_from(weights, sizes), "FedAvg")
    tree = hierarchy(stats, edge_grouping="similar")
    tree.aggregate(0, updates_from(weights, sizes))
    for got, want in zip(tree.global_model.weights, reference.current_weights):
        # Grouping the sum by edge reassociates float32 additions; nothing else differs.
        np.testing.assert_allclose(got, want, rtol=1e-6)


def test_period_one_reproduces_the_encrypted_star_bit_for_bit():
    # Paillier arithmetic is integer arithmetic, so reassociating the sum changes
    # nothing at all: the decrypted results are identical, not merely close.
    stats = label_stats()
    sizes = train_sizes(stats)
    weights = models(3)

    reference = star(encrypted=True)
    reference.aggregate_encrypted_updates(updates_from(weights, sizes, encrypted=True), "FedAvg")

    tree = hierarchy(stats, encrypted=True, edge_grouping="diverse")
    tree.aggregate(0, updates_from(weights, sizes, encrypted=True))

    for got, want in zip(decrypt_weights(PRIVATE_KEY, tree.global_model.weights),
                         decrypt_weights(PRIVATE_KEY, reference.current_weights)):
        np.testing.assert_array_equal(got, want)


def test_update_arrival_order_does_not_matter():
    stats = label_stats()
    sizes = train_sizes(stats)
    weights = models(4, integer_valued=True)
    a = hierarchy(stats, edge_grouping="similar")
    b = hierarchy(stats, edge_grouping="similar")
    a.aggregate(0, updates_from(weights, sizes))
    b.aggregate(0, updates_from(weights, sizes, order=list(reversed(client_ids()))))
    for x, y in zip(a.global_model.weights, b.global_model.weights):
        np.testing.assert_array_equal(x, y)


# ---------------------------------------------------------------------------
# The calendar: edges train apart, then the cloud resynchronises them
# ---------------------------------------------------------------------------
def test_round_zero_hands_out_the_initial_weights_unscaled():
    tree = hierarchy(label_stats(), cloud_period=3)
    node = tree.model_for("client_5")
    assert node.denominator == 0.0
    assert all(np.all(w == 0) for w in node.weights)


def test_edge_rounds_keep_the_edges_apart_and_the_cloud_untouched():
    stats = label_stats()
    sizes = train_sizes(stats)
    weights = models(5)
    tree = hierarchy(stats, cloud_period=3)

    outcome = tree.aggregate(0, updates_from(weights, sizes))
    assert not outcome.cloud_round
    assert outcome.diagnostics["hier_cloud_round"] == 0
    assert tree.global_model.denominator == 0.0  # still the initial model

    for edge in (0, 1):
        members = tree.clients_of(edge)
        expected = sum(np.asarray(weights[c][0], dtype=np.float64) * sizes[c] for c in members)
        node = tree.edge_models[edge]
        # Each edge's payload is its own size-weighted sum, divided by ITS total.
        assert node.denominator == sum(sizes[c] for c in members)
        np.testing.assert_allclose(node.weights[0], expected, rtol=1e-6)
        for client in members:
            assert tree.model_for(client) is node

    edge0, edge1 = parameters(tree.edge_models[0]), parameters(tree.edge_models[1])
    assert not np.allclose(edge0[0], edge1[0])


def test_the_cloud_round_resynchronises_every_edge():
    stats = label_stats()
    sizes = train_sizes(stats)
    tree = hierarchy(stats, cloud_period=3)
    for r in range(3):
        outcome = tree.aggregate(r, updates_from(models(10 + r), sizes))
    assert outcome.cloud_round
    assert tree.global_model.denominator == sum(sizes.values())
    assert all(tree.edge_models[e] is tree.global_model for e in (0, 1))
    # The cloud's model is the sum of what the edges sent up.
    partial_sum = tree.last_edge_partials[0][1] + tree.last_edge_partials[1][1]
    np.testing.assert_allclose(tree.global_model.weights[1], partial_sum)


def test_an_edge_round_does_not_leak_into_the_other_edge():
    stats = label_stats()
    sizes = train_sizes(stats)
    tree = hierarchy(stats, cloud_period=2)
    shared_before = tree.edge_models[1]
    only_edge0 = [u for u in updates_from(models(6), sizes) if tree.edge_of(u["client_id"]) == 0]
    tree.aggregate(0, only_edge0)
    assert tree.edge_models[1] is shared_before
    assert all(np.all(w == 0) for w in tree.edge_models[1].weights)


# ---------------------------------------------------------------------------
# FedDisco on two levels
# ---------------------------------------------------------------------------
def _by_hand(stats, sizes, weights, assignment, edge_rule, cloud_rule, a=0.5, b=0.1):
    """theta = sum_e w_e sum_{k in e} w_k W_k, computed without the class under test."""
    edges = sorted(set(assignment.values()))
    members = {e: [c for c in client_ids() if assignment[c] == e] for e in edges}
    edge_sizes = [sum(sizes[c] for c in members[e]) for e in edges]
    edge_d = [label_distribution_discrepancy(sum(stats[c] for c in members[e])) for e in edges]
    w_cloud = level_weights(cloud_rule, edge_sizes, edge_d, a=a, b=b)
    theta = [np.zeros(s) for s in SHAPES]
    for i, e in enumerate(edges):
        w_edge = level_weights(edge_rule, [sizes[c] for c in members[e]],
                               [label_distribution_discrepancy(stats[c]) for c in members[e]],
                               a=a, b=b)
        for w_k, c in zip(w_edge, members[e]):
            for layer in range(len(SHAPES)):
                theta[layer] += w_cloud[i] * w_k * weights[c][layer]
    return theta


@pytest.mark.parametrize("edge_rule, cloud_rule", [
    ("FedDisco", "FedDisco"), ("FedDisco", "FedAvg"), ("FedAvg", "FedDisco")])
def test_two_level_rules_compute_the_folded_average(edge_rule, cloud_rule):
    stats = label_stats()
    sizes = train_sizes(stats)
    weights = models(7)
    tree = hierarchy(stats, aggregation_algorithm=edge_rule,
                     cloud_aggregation_algorithm=cloud_rule, edge_grouping="similar")
    outcome = tree.aggregate(0, updates_from(weights, sizes))

    assert tree.global_model.denominator == 1.0  # a finished model: the client must not divide
    expected = _by_hand(stats, sizes, weights, tree.assignment, edge_rule, cloud_rule)
    for got, want in zip(parameters(tree.global_model), expected):
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)
    assert outcome.diagnostics["hier_weight_shift"] >= 0.0
    assert "hier_clients_dropped" in outcome.diagnostics


def test_feddisco_edge_round_weighs_clients_by_their_share_of_the_edge():
    stats = label_stats()
    sizes = train_sizes(stats)
    weights = models(8)
    tree = hierarchy(stats, aggregation_algorithm="FedDisco", cloud_period=2)
    tree.aggregate(0, updates_from(weights, sizes))

    members = tree.clients_of(0)
    w = feddisco_weights([sizes[c] for c in members],
                         [label_distribution_discrepancy(stats[c]) for c in members])
    expected = sum(w_k * weights[c][0].astype(np.float64) for w_k, c in zip(w, members))
    assert tree.edge_models[0].denominator == 1.0
    np.testing.assert_allclose(tree.edge_models[0].weights[0], expected, rtol=1e-5, atol=1e-6)


def test_two_level_feddisco_is_not_flat_feddisco():
    # Even with a cloud round every round: ReLU and normalisation do not
    # distribute over the grouping, so this is a different rule, not a
    # rearrangement of the same sum.
    stats = label_stats()
    sizes = train_sizes(stats)
    weights = models(9)
    flat = star("FedDisco")
    flat.register_client_stats(stats)
    flat.aggregate_weights(updates_from(weights, sizes), "FedDisco")
    tree = hierarchy(stats, aggregation_algorithm="FedDisco", edge_grouping="similar")
    tree.aggregate(0, updates_from(weights, sizes))
    assert not np.allclose(tree.global_model.weights[0], flat.current_weights[0])


def test_encrypted_two_level_feddisco_matches_plaintext_on_a_layer_that_broke_floats():
    # Two clients' values for the same coordinate five base-16 digits apart -
    # 0.05 against 1e-8 - is the spread at which a float multiplier wrapped
    # Paillier's ceiling. Folding keeps each ciphertext at one integer
    # multiplication, so the encrypted result must still match.
    stats = label_stats()
    sizes = train_sizes(stats)
    weights = models(11)
    for k, cid in enumerate(client_ids()):
        weights[cid][0][0, 0] = 0.05 if k % 2 else 1e-8

    plain = hierarchy(stats, aggregation_algorithm="FedDisco", edge_grouping="similar")
    plain.aggregate(0, updates_from(weights, sizes))
    secret = hierarchy(stats, encrypted=True, aggregation_algorithm="FedDisco",
                       edge_grouping="similar")
    secret.aggregate(0, updates_from(weights, sizes, encrypted=True))

    assert secret.global_model.denominator == float(FEDDISCO_ENCRYPTED_SCALE)
    for got, want in zip(parameters(secret.global_model, encrypted=True),
                         parameters(plain.global_model)):
        # The integer grid represents each weight to ~3e-7 relative.
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-7)


def test_encrypted_feddisco_edge_round_matches_plaintext():
    stats = label_stats()
    sizes = train_sizes(stats)
    weights = models(12)
    plain = hierarchy(stats, aggregation_algorithm="FedDisco", cloud_period=2)
    plain.aggregate(0, updates_from(weights, sizes))
    secret = hierarchy(stats, encrypted=True, aggregation_algorithm="FedDisco", cloud_period=2)
    secret.aggregate(0, updates_from(weights, sizes, encrypted=True))
    for edge in (0, 1):
        for got, want in zip(parameters(secret.edge_models[edge], encrypted=True),
                             parameters(plain.edge_models[edge])):
            np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-7)


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------
def test_deltas_are_refused():
    stats = label_stats()
    updates = updates_from(models(13), train_sizes(stats))
    updates[3]["payload_kind"] = "delta"
    with pytest.raises(ValueError, match="delta"):
        hierarchy(stats).aggregate(0, updates)


def test_an_unregistered_client_is_refused():
    stats = label_stats()
    updates = updates_from(models(14), train_sizes(stats))
    updates[0]["client_id"] = "client_99"
    with pytest.raises(ValueError, match="client_99"):
        hierarchy(stats).aggregate(0, updates)
