"""The federated server, running a client-edge-cloud hierarchy in one process.

The edges are not separate servers: they are aggregation states held by
`HierarchicalAggregation`, and this server routes each client's traffic to its
edge. The clients are the unchanged `FederatedClient`: every round they receive
`current_weights` and an `aggregation_denominator`, exactly as from the star
server, except that the weights are those of their own edge.

    star server (federated_server.py)       this server
    ---------------------------------       -----------
    one model for every client              one model per edge, the global
                                            model only after a cloud round
    aggregate every round                   edges every round, cloud every
                                            `cloud_period` rounds
    evaluate every round                    evaluate after cloud rounds only

Evaluating only after cloud rounds is what keeps the inherited bookkeeping
valid: best-model tracking, early stopping and the checkpoint all assume that
what is being evaluated is one global model. Between two cloud rounds there is
no such model, only one per edge. A consequence worth knowing when reading the
results: `early_stop_patience` counts cloud rounds.

The traffic of each link is measured on the payloads actually built - the
length of the pickled weights - and written per round to the metrics
(`bytes_edge_to_client`, `bytes_client_to_edge`, `bytes_edge_to_cloud`,
`bytes_cloud_to_edge`). The evaluation broadcast is not counted: it exists to
measure the model, and a deployed system would not send it.
"""

from typing import Dict, List, Optional

from flask_socketio import emit

from aggregator_ext import ExtendedAggregator
from federated_server import FederatedServer
from hierarchical_aggregation import HierarchicalAggregation, NodeModel
from hierarchy import is_cloud_round, spec_from_config
from utils import object_to_pickle_string


class CloudAggregator(ExtendedAggregator):
    """The cloud's view of the run: the global model, its metrics and its checkpoint.

    Aggregation itself happens in `HierarchicalAggregation`; this class receives
    the resulting global model and keeps everything the star aggregator already
    does with it - evaluation results, the best model, early stopping, the
    per-round CSV and the checkpoint.
    """

    def __init__(self, config: Dict, logger):
        super().__init__(config, logger)
        # {client_id: edge}, set by the server once the hierarchy is built and
        # written into the checkpoint, so the grouping a model was trained under
        # can be recovered from the file alone.
        self.edge_assignment: Dict[str, int] = {}

    def adopt_global_model(self, node: NodeModel) -> None:
        """Make `node` the global model the next evaluation will measure.

        `last_result_denominator` is the scale of these weights; the base class
        copies it into `best_model_denominator` when this model becomes the
        best, and the checkpoint divides by it.
        """
        self.current_weights = node.weights
        self.last_result_denominator = node.denominator

    def _checkpoint_stem(self) -> str:
        """The star's filename plus the topology, so the two never look alike."""
        tag = "hier-e{}-k{}-{}".format(
            self.config.get('num_edges'), self.config.get('cloud_period'),
            self.config.get('edge_grouping'))
        cloud_rule = self.config.get('cloud_aggregation_algorithm')
        if cloud_rule and cloud_rule != self.config.get('aggregation_algorithm'):
            tag += f"-cloud{cloud_rule}"
        return f"{super()._checkpoint_stem()}_{tag}"

    def _checkpoint_metadata(self, weights) -> Dict:
        metadata = super()._checkpoint_metadata(weights)
        metadata.update({
            'topology': 'hierarchical',
            'num_edges': self.config.get('num_edges'),
            'cloud_period': self.config.get('cloud_period'),
            'edge_grouping': self.config.get('edge_grouping'),
            'cloud_aggregation_algorithm': self.config.get('cloud_aggregation_algorithm'),
            'edge_assignment': dict(self.edge_assignment),
        })
        return metadata


class HierarchicalFederatedServer(FederatedServer):
    """`FederatedServer` with the round loop routed through edges and a cloud."""

    aggregator_class = CloudAggregator

    def __init__(self, config: Dict):
        # Validated before the base class binds anything, so a configuration
        # that cannot run - a global_epoch that does not end on a cloud round,
        # FIPA at a level - fails at startup with the reason, not mid-run.
        self.spec = spec_from_config(config)
        super().__init__(config)
        self.hierarchy: Optional[HierarchicalAggregation] = None
        self.last_round_was_cloud: bool = False
        # One-entry cache of the last pickled model. After a cloud round every
        # edge holds the same global model, and it goes to the evaluation and to
        # every client of the next round: pickling it once instead of once per
        # destination matters under encryption, where a model is p ciphertexts.
        self._pickle_cache = (None, None)

    # ------------------------------------------------------------------
    # Startup: the hierarchy needs every client's label counts
    # ------------------------------------------------------------------
    def _finalize_initialization_and_start_training(self):
        """Build the edges, then start round 0 as the star server does.

        Called by `_on_client_ready` once every client has reported its
        per-class counts, which the `similar` and `diverse` groupings need.
        Every edge starts from the cloud aggregator's initial weights, so at
        round 0 all clients train the same model, as in the star.
        """
        self.hierarchy = HierarchicalAggregation(
            self.spec, self.aggregator.current_weights, self.client_stats,
            encrypted=self.encryption_mode != 'no_encryption',
            seed=int(self.config.get('seed', 42)), logger=self.logger)
        self.aggregator.edge_assignment = dict(self.hierarchy.assignment)
        super()._finalize_initialization_and_start_training()

    # ------------------------------------------------------------------
    # The round loop
    # ------------------------------------------------------------------
    def _start_next_training_round(self) -> None:
        """Send every client its edge's model.

        The payload has the same keys as the star's, so the client needs no
        change; only `current_weights` and `aggregation_denominator` differ per
        edge. Every registered client trains every round: the configuration is
        validated to `models_percentage = 1`.
        """
        self.current_round += 1
        self.logger.info("--- Starting Round %d (%s) ---", self.current_round,
                         "cloud round" if is_cloud_round(self.current_round, self.spec.cloud_period)
                         else "edge round")
        self.client_updates_this_round.clear()
        self.client_metrics_buffer.clear()

        sids = list(self.registered_clients)
        if len(sids) < self.min_num_workers:
            self.logger.error(
                "Only %d of the %d required clients are connected. No round can be "
                "requested; waiting for the round watchdog to end the run.",
                len(sids), self.min_num_workers)
            return
        self.num_clients_per_round = len(sids)

        payloads: Dict[int, Dict] = {}
        sent_bytes = 0
        self._note_progress('client updates')
        for sid in sids:
            edge = self.hierarchy.edge_of(self.sid_to_client[sid])
            if edge not in payloads:
                payloads[edge] = self._round_payload(self.hierarchy.edge_models[edge])
            sent_bytes += len(payloads[edge]['current_weights'])
            emit('request_update', payloads[edge], room=sid)

        self._round_metrics(self.current_round)['bytes_edge_to_client'] = sent_bytes

    def _round_payload(self, node: NodeModel) -> Dict:
        return {
            'epochs': self.config['local_epoch'],
            'batch_size': self.config['batch_size'],
            'learning_rate': self.config['learning_rate'],
            'round_number': self.current_round,
            'current_weights': self._pickled(node.weights),
            # Kept for a client that predates `aggregation_denominator`, which
            # falls back to dividing by it.
            'total_training_size': node.denominator,
            # The rule the clients train with is the edge's: it is the one that
            # decides, for example, whether FedProx adds its proximal term.
            'aggregation_algorithm': self.spec.edge_algorithm,
            'aggregation_denominator': node.denominator,
        }

    def _on_client_update(self, data: Dict):
        """Measure the upload, then hand the update to the star's barrier.

        The size is read here because the base handler replaces the pickled
        string with the unpickled weights.
        """
        if isinstance(data.get('weights'), str):
            data['payload_bytes'] = len(data['weights'])
        super()._on_client_update(data)

    def _aggregate_updates(self):
        """Edges always, the cloud when the calendar says so."""
        updates: List[Dict] = self.client_updates_this_round
        train_losses = [u['train_loss'] for u in updates]
        train_sizes = [u['train_size'] for u in updates]
        self.total_training_size_in_round = sum(train_sizes)

        outcome = self.hierarchy.aggregate(self.current_round, updates)
        self.last_round_was_cloud = outcome.cloud_round

        traffic = {
            'bytes_client_to_edge': sum(u.get('payload_bytes', 0) for u in updates),
            'bytes_edge_to_cloud': 0,
            'bytes_cloud_to_edge': 0,
        }
        if outcome.cloud_round:
            node = self.hierarchy.global_model
            self.aggregator.adopt_global_model(node)
            traffic['bytes_edge_to_cloud'] = sum(
                len(object_to_pickle_string(partial))
                for partial in self.hierarchy.last_edge_partials.values())
            traffic['bytes_cloud_to_edge'] = (
                len(self._pickled(node.weights)) * self.spec.num_edges)

        metrics = self._round_metrics(self.current_round)
        metrics.update(outcome.diagnostics)
        metrics.update(traffic)

        if self.config.get('weighted_aggregation', True):
            self.aggregator.aggregate_train_loss_weighted(
                train_losses, train_sizes, self.current_round)
        else:
            self.aggregator.aggregate_train_loss(train_losses, self.current_round)

    def _trigger_global_evaluation(self) -> None:
        """Evaluate after a cloud round; after an edge round, go straight on.

        The base `_on_client_update` calls this once a round is aggregated. An
        edge round has no global model to evaluate, so it opens the next round
        instead, from inside the same handler and under the same lock - the
        same thing `_on_client_eval` does after an evaluation.
        """
        if not self.last_round_was_cloud:
            self._start_next_training_round()
            return

        self.logger.info("Cloud round %d: evaluating the global model on all %d clients.",
                         self.current_round, len(self.registered_clients))
        self.client_evaluations_this_round.clear()
        self._note_progress('client evaluations')

        node = self.hierarchy.global_model
        data_to_send = {
            'batch_size': self.config['batch_size'],
            'current_weights': self._pickled(node.weights),
            'total_training_size': node.denominator,
            'aggregation_denominator': node.denominator,
            'STOP': self.is_training_finished,
            'round_number': self.current_round,
        }
        for sid in self.registered_clients:
            emit('stop_and_eval', data_to_send, room=sid)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _round_metrics(self, round_number: int) -> Dict:
        return self.aggregator.metrics_history.setdefault(round_number, {})

    def _pickled(self, weights) -> str:
        if self._pickle_cache[0] is not weights:
            self._pickle_cache = (weights, object_to_pickle_string(weights))
        return self._pickle_cache[1]
