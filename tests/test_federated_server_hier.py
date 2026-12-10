"""The hierarchical server, driven through the real protocol without a socket.

Each test plays the clients' side of the exchange - `client_ready`, then per
round a `client_update` from every client and, after a cloud round, a
`client_eval` - by calling the server's handlers directly. Flask-SocketIO's
`emit` is replaced by a recorder and `request` by an object carrying the
sender's `sid`, so what is under test is the server's own round loop: which
payload goes to whom, when the cloud aggregates, when the clients are asked to
evaluate, and what lands in the metrics and the checkpoint.

`model_manager` is stubbed as in the other aggregator tests, since the server
imports the aggregator and the aggregator imports torch.
"""

import pickle
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
from phe import paillier

SHAPES = [(2, 3), (3,)]
NUM_CLIENTS = 4
C = 5


def _install_model_manager_stub():
    if "model_manager" in sys.modules:
        return
    module = types.ModuleType("model_manager")

    class ModelManager:
        def __init__(self, config, dataset_path):
            pass

        def get_weights(self):
            return [np.zeros(s, dtype=np.float32) for s in SHAPES]

    module.ModelManager = ModelManager
    sys.modules["model_manager"] = module


_install_model_manager_stub()

import federated_server  # noqa: E402
import federated_server_hier  # noqa: E402
from utils import (decrypt_weights, encrypt_weights, object_to_pickle_string,  # noqa: E402
                   pickle_string_to_object)

PUBLIC_KEY, PRIVATE_KEY = paillier.generate_paillier_keypair(n_length=128)


# ---------------------------------------------------------------------------
# A fake network
# ---------------------------------------------------------------------------
class Wire:
    """Records every `emit` the server makes, as `(event, data, room)`."""

    def __init__(self):
        self.sent = []

    def emit(self, event, data=None, room=None):
        self.sent.append((event, data, room))

    def take(self, event):
        taken = [(data, room) for e, data, room in self.sent if e == event]
        self.sent = [s for s in self.sent if s[0] != event]
        return taken


def client_stats():
    rng = np.random.default_rng(0)
    return {f"client_{k}": np.round(rng.dirichlet(np.full(C, 0.5)) * 200) + 1
            for k in range(NUM_CLIENTS)}


def local_weights(client_id, round_number):
    """What a client 'trained': a fixed function of who it is and when."""
    seed = int(client_id.split("_")[1]) * 100 + round_number
    rng = np.random.default_rng(seed)
    return [rng.normal(size=s).astype(np.float32) for s in SHAPES]


def config(tmp_path, **overrides):
    base = {
        "MIN_NUM_WORKERS": NUM_CLIENTS, "num_clients": NUM_CLIENTS,
        "models_percentage": 1, "global_epoch": 6, "local_epoch": 1,
        "batch_size": 8, "learning_rate": 0.001, "early_stop_patience": 999,
        "model_name": "stub", "dataset_name": "toy", "seed": 42,
        "aggregation_algorithm": "FedAvg", "encryption_mode": "no_encryption",
        "topology": "hierarchical", "num_edges": 2, "cloud_period": 3,
        "edge_grouping": "contiguous", "cloud_aggregation_algorithm": "FedAvg",
        "ip_address": "127.0.0.1", "port": 0, "ta_port": 0,
        "log_dir": str(tmp_path / "logs"),
        "run_metrics_output_path": str(tmp_path / "metrics"),
        "run_checkpoint_output_path": str(tmp_path / "checkpoints"),
    }
    base.update(overrides)
    return base


class Harness:
    """A server plus the clients' side of the protocol."""

    def __init__(self, monkeypatch, cfg, server_class):
        self.wire = Wire()
        self.monkeypatch = monkeypatch
        for module in (federated_server, federated_server_hier):
            monkeypatch.setattr(module, "emit", self.wire.emit)
        self.server = server_class(cfg)
        self.server.socketio.sleep = lambda seconds: None
        self.server._shutdown_server = lambda broadcast=False: None
        self.encrypted = cfg["encryption_mode"] != "no_encryption"
        self.sizes = {cid: int(c.sum()) for cid, c in client_stats().items()}
        self.received = {}  # sid -> the last request_update payload

    def as_client(self, client_id):
        self.monkeypatch.setattr(federated_server, "request",
                                 SimpleNamespace(sid=f"sid_{client_id}"))

    def register_all(self):
        for cid, counts in client_stats().items():
            self.as_client(cid)
            self.server._on_client_ready({
                "client_id": cid, "samples_per_class": object_to_pickle_string(counts)})

    def play_round(self):
        """Every client answers the request it received. Returns the requests."""
        requests = self.wire.take("request_update")
        assert len(requests) == NUM_CLIENTS
        for data, room in requests:
            self.received[room] = data
        for data, room in requests:
            cid = room.removeprefix("sid_")
            weights = local_weights(cid, data["round_number"])
            if self.encrypted:
                weights = encrypt_weights(PUBLIC_KEY, weights)
            self.as_client(cid)
            self.server._on_client_update({
                "client_id": cid, "round_number": data["round_number"],
                "train_loss": 1.0, "train_size": self.sizes[cid],
                "payload_kind": "weights", "weights": object_to_pickle_string(weights)})
        return requests

    def answer_evaluation(self, f1=0.5):
        evaluations = self.wire.take("stop_and_eval")
        for data, room in evaluations:
            self.as_client(room.removeprefix("sid_"))
            self.server._on_client_eval({
                "test_loss": 1.0 - f1, "test_f1": f1, "test_acc": f1,
                "test_prec": f1, "test_recall": f1, "test_size": 10})
        return evaluations


def parameters(payload, encrypted=False):
    weights = pickle_string_to_object(payload["current_weights"])
    if encrypted and isinstance(weights[0], dict):
        weights = decrypt_weights(PRIVATE_KEY, weights)
    denominator = payload["aggregation_denominator"]
    scale = denominator if denominator > 0 else 1.0
    return [np.asarray(w, dtype=np.float64) / scale for w in weights]


# ---------------------------------------------------------------------------
# The round loop
# ---------------------------------------------------------------------------
def test_configuration_errors_surface_at_startup(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="multiple of cloud_period"):
        Harness(monkeypatch, config(tmp_path, global_epoch=7),
                federated_server_hier.HierarchicalFederatedServer)


def test_evaluation_follows_cloud_rounds_only(monkeypatch, tmp_path):
    h = Harness(monkeypatch, config(tmp_path),
                federated_server_hier.HierarchicalFederatedServer)
    h.register_all()

    evaluated = []
    for round_number in range(6):
        h.play_round()
        if h.answer_evaluation():
            evaluated.append(round_number)
    assert evaluated == [2, 5]
    assert h.server.is_training_finished

    history = h.server.aggregator.metrics_history
    assert sorted(history) == list(range(6))
    assert [r for r in range(6) if "test_f1" in history[r]] == [2, 5]
    assert [history[r]["hier_cloud_round"] for r in range(6)] == [0, 0, 1, 0, 0, 1]
    assert all("train_loss" in history[r] for r in range(6))


def test_each_client_receives_its_edges_model_and_denominator(monkeypatch, tmp_path):
    h = Harness(monkeypatch, config(tmp_path),
                federated_server_hier.HierarchicalFederatedServer)
    h.register_all()
    hierarchy = h.server.hierarchy
    edge_total = {e: sum(h.sizes[c] for c in hierarchy.clients_of(e)) for e in (0, 1)}
    total = sum(h.sizes.values())

    round0 = h.play_round()
    # Round 0: the initial weights, unscaled, identical for everyone.
    assert {data["aggregation_denominator"] for data, _ in round0} == {0.0}

    round1 = h.play_round()
    for data, room in round1:
        edge = hierarchy.edge_of(room.removeprefix("sid_"))
        assert data["aggregation_denominator"] == edge_total[edge]
        # The model of the client's edge: its own clients' weighted average of round 0.
        expected = sum(h.sizes[c] * local_weights(c, 0)[0].astype(np.float64)
                       for c in hierarchy.clients_of(edge)) / edge_total[edge]
        np.testing.assert_allclose(parameters(data)[0], expected, rtol=1e-6)
    by_edge = {hierarchy.edge_of(room.removeprefix("sid_")): parameters(data)[0]
               for data, room in round1}
    assert not np.allclose(by_edge[0], by_edge[1])

    h.play_round()  # round 2, a cloud round
    evaluation = h.answer_evaluation()
    assert {data["aggregation_denominator"] for data, _ in evaluation} == {float(total)}

    round3 = h.play_round()
    # After the cloud round every client starts again from the same global model.
    first = parameters(round3[0][0])
    for data, _ in round3[1:]:
        for got, want in zip(parameters(data), first):
            np.testing.assert_array_equal(got, want)


def test_payload_keys_are_the_ones_the_star_client_reads(monkeypatch, tmp_path):
    h = Harness(monkeypatch, config(tmp_path),
                federated_server_hier.HierarchicalFederatedServer)
    h.register_all()
    event, data, _ = h.wire.sent[0]
    assert event == "request_update"
    assert set(data) == {"epochs", "batch_size", "learning_rate", "round_number",
                         "current_weights", "total_training_size",
                         "aggregation_algorithm", "aggregation_denominator"}


def test_traffic_is_measured_per_link(monkeypatch, tmp_path):
    h = Harness(monkeypatch, config(tmp_path),
                federated_server_hier.HierarchicalFederatedServer)
    h.register_all()
    for _ in range(3):
        h.play_round()
    history = h.server.aggregator.metrics_history
    for r in range(3):
        assert history[r]["bytes_edge_to_client"] > 0
        assert history[r]["bytes_client_to_edge"] > 0
    assert history[0]["bytes_edge_to_cloud"] == history[1]["bytes_edge_to_cloud"] == 0
    assert history[2]["bytes_edge_to_cloud"] > 0
    assert history[2]["bytes_cloud_to_edge"] > 0


# ---------------------------------------------------------------------------
# The star, reproduced through the whole server
# ---------------------------------------------------------------------------
def _run(monkeypatch, tmp_path, server_class, rounds, **overrides):
    h = Harness(monkeypatch, config(tmp_path, global_epoch=rounds, **overrides), server_class)
    h.register_all()
    evaluations = []
    for _ in range(rounds):
        h.play_round()
        evaluations.append(h.answer_evaluation())
    return h, evaluations


def test_period_one_reproduces_the_star_server(monkeypatch, tmp_path):
    _, star = _run(monkeypatch, tmp_path / "star", federated_server.FederatedServer, 3,
                   topology="star")
    _, tree = _run(monkeypatch, tmp_path / "tree",
                   federated_server_hier.HierarchicalFederatedServer, 3,
                   cloud_period=1, edge_grouping="similar")
    for star_round, tree_round in zip(star, tree):
        star_payload, tree_payload = star_round[0][0], tree_round[0][0]
        assert star_payload["aggregation_denominator"] == tree_payload["aggregation_denominator"]
        for got, want in zip(parameters(tree_payload), parameters(star_payload)):
            np.testing.assert_allclose(got, want, rtol=1e-6)


def test_encrypted_feddisco_through_the_server_matches_plaintext(monkeypatch, tmp_path):
    common = dict(aggregation_algorithm="FedDisco", cloud_aggregation_algorithm="FedDisco",
                  cloud_period=2, global_epoch=2, edge_grouping="similar")
    plain, plain_evals = _run_hier(monkeypatch, tmp_path / "plain", **common)
    secret, secret_evals = _run_hier(monkeypatch, tmp_path / "secret",
                                     encryption_mode="direct_encrypted_update", **common)
    for got, want in zip(parameters(secret_evals[-1][0][0], encrypted=True),
                         parameters(plain_evals[-1][0][0])):
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-7)


def _run_hier(monkeypatch, tmp_path, **overrides):
    rounds = overrides["global_epoch"]
    h = Harness(monkeypatch, config(tmp_path, **overrides),
                federated_server_hier.HierarchicalFederatedServer)
    h.register_all()
    evaluations = []
    for _ in range(rounds):
        h.play_round()
        evaluation = h.answer_evaluation()
        if evaluation:
            evaluations.append(evaluation)
    return h, evaluations


# ---------------------------------------------------------------------------
# What the run leaves behind
# ---------------------------------------------------------------------------
def test_checkpoint_is_the_global_model_and_says_it_is_hierarchical(monkeypatch, tmp_path):
    h = Harness(monkeypatch, config(tmp_path),
                federated_server_hier.HierarchicalFederatedServer)
    h.register_all()
    last_evaluation = None
    for round_number in range(6):
        h.play_round()
        # Improving f1, so the best model is the last cloud round's.
        evaluation = h.answer_evaluation(f1=0.1 * (round_number + 1))
        last_evaluation = evaluation or last_evaluation

    files = list((tmp_path / "checkpoints").glob("*.pkl"))
    assert len(files) == 1
    assert "hier-e2-k3-contiguous" in files[0].name
    with open(files[0], "rb") as handle:
        checkpoint = pickle.load(handle)
    metadata = checkpoint["metadata"]
    assert metadata["topology"] == "hierarchical"
    assert metadata["best_round"] == 5
    assert set(metadata["edge_assignment"]) == set(client_stats())
    # Saved on the scale a model is used on: what the clients evaluated.
    for got, want in zip(checkpoint["weights"], parameters(last_evaluation[0][0])):
        np.testing.assert_allclose(got, want, rtol=1e-6)
