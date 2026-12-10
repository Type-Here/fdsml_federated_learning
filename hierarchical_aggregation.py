"""Hierarchical aggregation: the edges' and the cloud's models, round by round.

`hierarchy.py` decides who sits under which edge and how much each child
weighs; this module applies those decisions to model weights, in plaintext or
under Paillier. It imports neither torch nor the server, so the whole state
machine - including the claim that a hierarchy with a cloud aggregation every
round computes exactly what the star does - is testable on a machine without
a GPU stack.

Every node holds a model in the form the rest of the codebase already uses,
**(weights, denominator)**: the parameters are `weights / denominator`, the
server never divides, and the client divides after decrypting
(`federated_client._process_server_weights`). A denominator of 0 marks the
initial weights, which are used unscaled - the same convention as round 0 of
the star.

    edge round                              cloud round
    ----------                              -----------
    edge e:  S_e = sum_{k in e} s_k W_k     edge e:  P_e = sum_{k in e} S_k W_k
             sent to e's clients                     (partial sum, sent up)
             with e's denominator           cloud:   S = sum_e P_e
                                                     sent to every client
                                                     with the global denominator;
                                                     every edge restarts from it

`s_k` is the edge's own rule (FedAvg: the integer `n_k`; FedDisco: its
normalised weight). `S_k` at a cloud round folds the two levels into one
number per client, `S_k = w_k^edge * w_e^cloud`, so each client model is
multiplied exactly once. That is the property that keeps the encrypted path
safe: Paillier is fixed point with a ceiling, and a second multiplication in
cascade - the edge by its weights, then the cloud by its own - spends that
ceiling twice. Folding gives the same result (the rule is linear in the client
models) for the budget of one multiplication, the one the star already spends.
The cloud can hand each edge its `w_e` before the round, because it depends
only on the edge's data size and label counts, so this is what a real
deployment would do too, not a simulation shortcut.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from aggregation_policy import (FEDDISCO_ENCRYPTED_SCALE, NO_RESCALING,
                                SUM_WEIGHTED_BY_SIZE, feddisco_integer_weights,
                                label_distribution_discrepancy)
from hierarchy import (HierarchySpec, assign_edges, edge_label_counts,
                       is_cloud_round, level_weights)
from utils import multiply_encrypted_weights_by_scalar, sum_encrypted_weights

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class NodeModel:
    """A model as it travels: `weights / denominator` are the parameters.

    `weights` is a list of numpy arrays in plaintext, or the list of
    `{'shape', 'values'}` ciphertext dicts `utils.encrypt_weights` produces.
    Frozen and never mutated in place, so the edges can share the global model
    after a cloud round without one edge's aggregation touching another's.
    """
    weights: list
    denominator: float


@dataclass
class RoundOutcome:
    """What one aggregation did, for the server and the per-round CSV."""
    cloud_round: bool
    diagnostics: Dict[str, float] = field(default_factory=dict)


class HierarchicalAggregation:
    """The edges and the cloud of one run.

    Built once, when every client has reported ready, because the data-aware
    groupings need every client's label counts.

    Args:
        spec: the validated configuration (`hierarchy.spec_from_config`).
        initial_weights: the model every node starts from - the cloud
            aggregator's initial weights, so that every edge trains the same
            model at round 0, exactly as the star's clients do.
        client_stats: `{client_id: per-class sample counts}`.
        encrypted: True when `weights` are Paillier ciphertexts.
        seed: for the `random` grouping.
    """

    def __init__(self, spec: HierarchySpec, initial_weights: list,
                 client_stats: Dict[str, Sequence[float]], encrypted: bool,
                 seed: int = 42, logger: Optional[logging.Logger] = None):
        self.spec = spec
        self.encrypted = encrypted
        self.logger = logger or LOGGER
        self.client_stats = {cid: np.asarray(c, dtype=float)
                             for cid, c in client_stats.items()}

        self.assignment: Dict[str, int] = assign_edges(
            self.client_stats, spec.num_edges, spec.edge_grouping, seed)
        self.edge_counts = edge_label_counts(self.client_stats, self.assignment)
        self.edge_discrepancy = {e: label_distribution_discrepancy(c)
                                 for e, c in self.edge_counts.items()}

        initial = NodeModel(initial_weights, 0.0)
        self.global_model: NodeModel = initial
        self.edge_models: Dict[int, NodeModel] = {
            e: initial for e in range(spec.num_edges)}
        # The partial sums the edges sent up at the last cloud round, kept so
        # the server can measure what that traffic costs.
        self.last_edge_partials: Dict[int, list] = {}

        self.logger.info(
            "Hierarchy: %d edges x %d clients, cloud every %d round(s), grouping "
            "'%s', edge rule %s, cloud rule %s. Assignment: %s. Edge label "
            "discrepancy d_e: %s.",
            spec.num_edges, spec.clients_per_edge, spec.cloud_period,
            spec.edge_grouping, spec.edge_algorithm, spec.cloud_algorithm,
            {e: self.clients_of(e) for e in range(spec.num_edges)},
            {e: round(d, 4) for e, d in self.edge_discrepancy.items()},
        )

    # ------------------------------------------------------------------
    # Lookups
    # ------------------------------------------------------------------
    def edge_of(self, client_id: str) -> int:
        try:
            return self.assignment[client_id]
        except KeyError:
            raise ValueError(
                f"Client '{client_id}' was not registered when the hierarchy was "
                f"built, so it belongs to no edge.") from None

    def clients_of(self, edge: int) -> List[str]:
        return [cid for cid, e in self.assignment.items() if e == edge]

    def model_for(self, client_id: str) -> NodeModel:
        """What `client_id` must receive next: its edge's current model."""
        return self.edge_models[self.edge_of(client_id)]

    # ------------------------------------------------------------------
    # One round
    # ------------------------------------------------------------------
    def aggregate(self, round_number: int, updates: List[Dict]) -> RoundOutcome:
        """Aggregate one round's updates at the edges, and at the cloud if due.

        Args:
            round_number: from 0, as the server counts.
            updates: the round's updates, weights unpickled, each stamped with
                its sender's `client_id` (`federated_server._on_client_update`).

        Returns:
            Whether this was a cloud round, plus diagnostics for the CSV.
        """
        for update in updates:
            kind = update.get("payload_kind", "weights")
            if kind != "weights":
                raise ValueError(
                    f"The hierarchical topology aggregates absolute weights, but "
                    f"client '{update.get('client_id', '?')}' sent '{kind}'.")

        by_edge: Dict[int, List[Dict]] = {}
        for update in updates:
            by_edge.setdefault(self.edge_of(update["client_id"]), []).append(update)

        if is_cloud_round(round_number, self.spec.cloud_period):
            diagnostics = self._cloud_round(by_edge)
            return RoundOutcome(cloud_round=True, diagnostics=diagnostics)

        diagnostics: Dict[str, float] = {"hier_cloud_round": 0}
        for edge, edge_updates in sorted(by_edge.items()):
            diagnostics.update(self._edge_round(edge, edge_updates))
        return RoundOutcome(cloud_round=False, diagnostics=diagnostics)

    def _edge_round(self, edge: int, updates: List[Dict]) -> Dict[str, float]:
        """The edge aggregates its own clients with its own rule and keeps the result."""
        sizes = [int(u.get("train_size", 0)) for u in updates]
        if sum(sizes) == 0:
            self.logger.warning("Edge %d: no training data this round; keeping its model.", edge)
            return {}

        rule = self.spec.edge_algorithm
        diagnostics: Dict[str, float] = {}
        if rule in SUM_WEIGHTED_BY_SIZE:
            scalars, denominator = sizes, float(sum(sizes))
        else:
            weights = self._child_weights(rule, updates)
            diagnostics[f"hier_edge{edge}_clients_dropped"] = int(np.sum(weights == 0.0))
            scalars, denominator = self._finished_model_scalars(weights)

        self.edge_models[edge] = NodeModel(
            self._weighted_sum([u["weights"] for u in updates], scalars), denominator)
        return diagnostics

    def _cloud_round(self, by_edge: Dict[int, List[Dict]]) -> Dict[str, float]:
        """Fold both levels into one weight per client, sum per edge, sum the edges."""
        edges = sorted(by_edge)
        all_updates = [u for e in edges for u in by_edge[e]]
        sizes = np.array([int(u.get("train_size", 0)) for u in all_updates])
        if sizes.sum() == 0:
            self.logger.warning("Cloud round with no training data; keeping every model.")
            return {"hier_cloud_round": 1}

        edge_rule, cloud_rule = self.spec.edge_algorithm, self.spec.cloud_algorithm
        diagnostics: Dict[str, float] = {"hier_cloud_round": 1}

        if edge_rule in SUM_WEIGHTED_BY_SIZE and cloud_rule in SUM_WEIGHTED_BY_SIZE:
            # Integers all the way, and the star's denominator: this is the case
            # that must reproduce the star exactly, encrypted included.
            scalars = [int(n) for n in sizes]
            denominator = float(sizes.sum())
        else:
            edge_sizes = [sum(int(u.get("train_size", 0)) for u in by_edge[e]) for e in edges]
            cloud_weights = level_weights(
                cloud_rule, edge_sizes, [self.edge_discrepancy[e] for e in edges],
                a=self.spec.feddisco_a, b=self.spec.feddisco_b)
            folded = np.concatenate([
                self._child_weights(edge_rule, by_edge[e]) * cloud_weights[i]
                for i, e in enumerate(edges)])
            scalars, denominator = self._finished_model_scalars(folded)
            diagnostics.update({
                # How far the round moved from the star's FedAvg weights n_k/N.
                "hier_weight_shift": float(np.max(np.abs(folded - sizes / sizes.sum()))),
                "hier_clients_dropped": int(np.sum(folded == 0.0)),
                "hier_edges_dropped": int(np.sum(cloud_weights == 0.0)),
            })

        partials: Dict[int, list] = {}
        start = 0
        for e in edges:
            count = len(by_edge[e])
            partials[e] = self._weighted_sum(
                [u["weights"] for u in by_edge[e]], scalars[start:start + count])
            start += count

        self.global_model = NodeModel(self._sum([partials[e] for e in edges]), denominator)
        self.edge_models = {e: self.global_model for e in self.edge_models}
        self.last_edge_partials = partials
        return diagnostics

    # ------------------------------------------------------------------
    # Weights and arithmetic
    # ------------------------------------------------------------------
    def _child_weights(self, rule: str, updates: List[Dict]) -> np.ndarray:
        """Normalised weights of one edge's clients under `rule`."""
        sizes = [int(u.get("train_size", 0)) for u in updates]
        discrepancies = [label_distribution_discrepancy(self.client_stats[u["client_id"]])
                         for u in updates]
        return level_weights(rule, sizes, discrepancies,
                             a=self.spec.feddisco_a, b=self.spec.feddisco_b)

    def _finished_model_scalars(self, weights: np.ndarray):
        """Multipliers and denominator for normalised weights summing to 1.

        Plaintext: the weights themselves, denominator 1. Encrypted: the same
        weights on the integer grid FedDisco already uses under Paillier, and
        the grid scale as denominator - never a float multiplier on a
        ciphertext, for the reason `aggregation_policy` explains next to
        `FEDDISCO_ENCRYPTED_SCALE`.
        """
        if self.encrypted:
            return feddisco_integer_weights(weights), float(FEDDISCO_ENCRYPTED_SCALE)
        return [float(w) for w in weights], NO_RESCALING

    def _weighted_sum(self, models: List[list], scalars: Sequence) -> list:
        if self.encrypted:
            total = multiply_encrypted_weights_by_scalar(models[0], int(scalars[0]))
            for model, scalar in zip(models[1:], scalars[1:]):
                total = sum_encrypted_weights(
                    total, multiply_encrypted_weights_by_scalar(model, int(scalar)))
            return total
        total = [layer * scalars[0] for layer in models[0]]
        for model, scalar in zip(models[1:], scalars[1:]):
            for i, layer in enumerate(model):
                total[i] = total[i] + layer * scalar
        return total

    def _sum(self, models: List[list]) -> list:
        if self.encrypted:
            total = models[0]
            for model in models[1:]:
                total = sum_encrypted_weights(total, model)
            return total
        total = [np.array(layer, copy=True) for layer in models[0]]
        for model in models[1:]:
            for i, layer in enumerate(model):
                total[i] = total[i] + layer
        return total
