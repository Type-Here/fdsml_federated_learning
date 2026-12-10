import logging
import random
import time
import os
import numpy as np
import json
from typing import Dict, List, Set, Any
from threading import Lock
from flask import Flask, request, render_template
from flask_socketio import SocketIO, emit

from utils import object_to_pickle_string, pickle_string_to_object, sum_encrypted_weights, \
    multiply_encrypted_weights_by_scalar
from aggregator_ext import ExtendedAggregator


def load_json(filename: str) -> Dict:
    """Loads a JSON file."""
    with open(filename) as f:
        return json.load(f)


class FederatedServer:
    """
    Implements the server-side logic for federated learning orchestration.

    This class manages client connections, initiates training rounds, aggregates
    model updates (both plaintext and homomorphically encrypted), evaluates the
    global model, and serves a status dashboard.
    """

    # The class that owns the global model, its metrics and its checkpoint. A
    # class attribute so that a subclass can extend the aggregator without the
    # server building a second model to replace the first one.
    aggregator_class = ExtendedAggregator

    def __init__(self, config: Dict):
        self.config: Dict = config
        self.logger: logging.Logger = self._setup_logger()
        self.logger.info("Server configuration: %s", self.config)
        self.lock = Lock()
        # --- Federated Learning State ---
        self.min_num_workers: int = self.config['MIN_NUM_WORKERS']
        self.num_clients_per_round: int = 0
        self.registered_clients: Set[str] = set()

        self.current_round: int = -1  # -1 indicates training has not started
        self.is_training_finished: bool = False

        # --- Round-specific Buffers ---
        self.client_updates_this_round: List[Dict] = []
        self.client_evaluations_this_round: List[Dict] = []
        self.client_metrics_buffer: List[Dict] = []  # For 'metrics_first' strategy
        self.total_training_size_in_round: int = 0

        self.aggregator = self.aggregator_class(self.config, self.logger)

        # --- Per-client identity ------------------------------------
        # `samples_per_class` used to be appended to a flat list, which threw
        # away *who* sent it. FedDisco needs, for the same client k, both its
        # sample count n_k (which arrives with the weight update) and its label
        # distribution (which arrives at ready time), and the two lists fill in
        # different orders: readiness in connection order, updates in
        # whoever-finishes-training-first order, over a random subset of clients.
        #
        # Keyed by a STABLE client id, not by the Socket.IO `sid`. The `sid`
        # identifies the *connection* and changes on reconnect, so keying by it
        # would still let one client be counted twice.
        self.client_stats: Dict[str, np.ndarray] = {}   # client_id -> per-class counts
        self.client_sid: Dict[str, str] = {}            # client_id -> its current sid
        self.sid_to_client: Dict[str, str] = {}         # sid -> client_id

        # The "have we already started?" guard used to be
        # `static_calibration_term is None`, but that field is only ever set for
        # FedLC. Under FedAvg it stays None forever, so a late or repeated
        # `client_ready` would start round 0 a second time.
        self.training_started: bool = False

        self.static_calibration_term: np.ndarray = None

        # --- Round watchdog -----------------------------------------
        # A round advances only when every sampled client answers, and no step
        # of the protocol has a deadline. So one client that dies mid-run - an
        # out-of-memory error in its training thread, a process killed by hand -
        # leaves the server waiting on a barrier that can never be satisfied
        # again. The cost is not one run: the launcher that started this server
        # is blocked joining the client threads behind it, so every
        # configuration still queued behind this one waits too.
        #
        # `round_timeout_seconds` bounds the time between two signs of life:
        # a readiness message, an update, an evaluation, or the start of a
        # round. Any of them resets the clock. It is deliberately generous -
        # a whole round passes with no traffic at all while the clients train,
        # and that stretch grows with local_epoch and with how many runs share
        # the GPU - so this is a way out of a hang, not a scheduling policy.
        # Set it to 0 to disable the watchdog entirely.
        self.round_timeout: float = float(self.config.get('round_timeout_seconds', 1800))
        self.last_progress_time: float = time.monotonic()
        self.round_stage: str = 'client readiness'
        self.aborted: bool = False

        # --- Encryption ---
        self.encryption_mode: str = self.config.get('encryption_mode', 'none')
        if self.encryption_mode != 'no_encryption':
            self.logger.info("Encryption mode enabled: %s. The server will operate key-agnostic.", self.encryption_mode)

        # --- Flask & SocketIO Setup ---
        self.app = Flask(__name__)
        self.socketio = SocketIO(self.app, ping_timeout=3600, ping_interval=5, max_http_buffer_size=int(1e32))
        self._register_routes_and_handlers()

    def _setup_logger(self) -> logging.Logger:
        """Configures and returns a logger for the server."""
        logger = logging.getLogger(f"FederatedServer-W{self.config.get('worker_id', 'N/A')}")
        logger.setLevel(logging.INFO)

        # Non pulire gli handler se già configurati per questo logger specifico
        if logger.hasHandlers():
            logger.handlers.clear()

        datestr = time.strftime('%d%m')
        timestr = time.strftime('%m%d%H%M')

        log_dir_base = self.config.get('log_dir', 'logs')  # Fallback a 'logs'
        log_dir = os.path.join(log_dir_base, datestr, "FL-Server-LOG")
        os.makedirs(log_dir, exist_ok=True)

        fh = logging.FileHandler(os.path.join(log_dir, f'{timestr}.log'))
        fh.setLevel(logging.INFO)

        ch = logging.StreamHandler()
        ch.setLevel(logging.WARN)

        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        fh.setFormatter(formatter)
        ch.setFormatter(formatter)

        logger.addHandler(fh)
        logger.addHandler(ch)
        return logger

    def run(self) -> None:
        """Starts the Flask-SocketIO server."""
        self.logger.info("Federated Server starting...")
        if self.round_timeout > 0:
            self.logger.info(
                "Round watchdog armed: %.0f s without a sign of life ends the run.",
                self.round_timeout,
            )
            # A green thread on the same hub as the handlers, so it observes the
            # server's state directly and needs no locking of its own beyond the
            # one lock the handlers already use. It is only scheduled once the
            # hub is running, which is what the next line starts.
            self.socketio.start_background_task(self._round_watchdog)
        else:
            self.logger.info("Round watchdog disabled by configuration.")
        self.socketio.run(self.app, host=self.config['ip_address'], port=self.config['port'])

    # --- Progress tracking and the watchdog ---

    def _note_progress(self, stage: str = None) -> None:
        """Record that the run just moved forward.

        `stage` names what the server is about to wait for, and is only there so
        that a timeout can say which barrier it died on rather than just that it
        died.
        """
        self.last_progress_time = time.monotonic()
        if stage is not None:
            self.round_stage = stage

    def _round_watchdog(self) -> None:
        """End the run when nothing has happened for `round_timeout` seconds.

        Polls rather than arming a timer per round: the thing being measured is
        silence, and silence has no event to hang a callback on. The poll is
        cooperative (`socketio.sleep`), so it never blocks the single OS thread
        the event loop runs on - a long aggregation simply delays the check,
        which is harmless because the check is about minutes, not seconds.
        """
        interval = min(30.0, max(1.0, self.round_timeout / 10.0))
        while not self.is_training_finished and not self.aborted:
            self.socketio.sleep(interval)
            if self.is_training_finished or self.aborted:
                return
            idle = time.monotonic() - self.last_progress_time
            if idle >= self.round_timeout:
                self._abort_run(idle)
                return

    def _abort_run(self, idle_seconds: float) -> None:
        """Stop a run that can no longer finish, and free the launcher.

        The shutdown is done after the lock is released, for the same reason
        `_on_client_eval` does it: the shutdown path yields to the event loop,
        and yielding while holding an ordinary lock on an unpatched eventlet
        server replaces a hang with a deadlock.
        """
        with self.lock:
            if self.is_training_finished or self.aborted:
                return
            self.aborted = True
            self.is_training_finished = True

            message = (
                f"Round watchdog: no progress for {idle_seconds:.0f} s while waiting for "
                f"{self.round_stage} at round {self.current_round} "
                f"({len(self.client_updates_this_round)}/{self.num_clients_per_round} updates, "
                f"{len(self.client_evaluations_this_round)}/{len(self.registered_clients)} evaluations, "
                f"{len(self.client_stats)}/{self.config['num_clients']} clients ever ready). "
                f"Ending this run so the next one can start."
            )
            self.logger.error(message)
            # Also on stdout: the launcher's own output is printed, and this is
            # the line someone reading the terminal afterwards needs to find.
            print("\n" + "!" * 80 + f"\n{message}\n" + "!" * 80, flush=True)

            self.aggregator.log_best_model_stats()
            self.aggregator.save_results()
            # Keep the artifacts, refuse the result. `save_results` has just
            # written the per-round metrics and the checkpoint, so nothing that
            # was actually measured is lost and a truncated run can still be
            # inspected. Dropping the summary keeps it out of the shared results
            # file, where a run that stopped at round 7 would be indistinguishable
            # from one that finished - and the launcher only records a row when a
            # summary is there, so this configuration stays unrecorded and is
            # attempted again the next time the grid is started. Set this to keep
            # the summary if a partial row is ever preferred to a retry.
            self.aggregator.run_summary = None

        self._shutdown_server(broadcast=True)

    def _register_routes_and_handlers(self) -> None:
        """Registers Flask routes and SocketIO event handlers."""
        self.app.route('/')(self._status_page)

        self.socketio.on('connect')(self._on_connect)
        self.socketio.on('disconnect')(self._on_disconnect)
        self.socketio.on('reconnect')(self._on_reconnect)
        self.socketio.on('client_wake_up')(self._on_client_wake_up)
        self.socketio.on('client_ready')(self._on_client_ready)
        self.socketio.on('client_update')(self._on_client_update)
        self.socketio.on('client_eval')(self._on_client_eval)

    def _status_page(self):
        """Renders the HTML status page with training statistics."""
        stats_df = self.aggregator.get_stats()
        images = self.aggregator.get_parameter_plots()
        info_texts = [
            f"Number of Clients Connected: {len(self.registered_clients)}",
            "====== Training Configuration ======",
            f"Model Name: {self.config['model_name']}",
            f"Global Rounds: {self.config['global_epoch']}",
            f"Learning Rate: {self.config['learning_rate']}",
            f"Batch Size: {self.config['batch_size']}",
            f"Local Epochs: {self.config['local_epoch']}"
        ]
        return render_template('stats.html', tables=[stats_df.to_html(classes='data')], texts=info_texts, images=images)

    def _start_next_training_round(self) -> None:
        """Initiates the next round of federated training."""
        self.current_round += 1
        self.logger.info("--- Starting Round %d ---", self.current_round)

        # Clear buffers for the new round
        self.client_updates_this_round.clear()
        self.client_metrics_buffer.clear()

        all_available_clients = list(self.registered_clients)
        print("NUM CLIENT SPLIT:",all_available_clients, self.min_num_workers)
        if len(all_available_clients) < self.min_num_workers:
            # random.sample raises here, and it would raise *inside a SocketIO
            # handler*, where the traceback goes nowhere and the round is simply
            # never requested - a hang with no stated cause. Say the cause, and
            # leave the run to the watchdog, which is already the one thing that
            # can end it. Returning without emitting is not a recovery: a client
            # that is gone cannot be replaced mid-run.
            self.logger.error(
                "Only %d of the %d required clients are connected. No round can be "
                "requested; waiting for the round watchdog to end the run.",
                len(all_available_clients), self.min_num_workers,
            )
            return
        selected_clients = random.sample(all_available_clients, self.min_num_workers)

        self.num_clients_per_round = len(selected_clients)

        current_weights_pickled = object_to_pickle_string(self.aggregator.current_weights)
        request_data = {
            'epochs': self.config['local_epoch'],
            'batch_size': self.config['batch_size'],
            'learning_rate': self.config['learning_rate'],
            'round_number': self.current_round,
            'current_weights': current_weights_pickled,
            'total_training_size': self.total_training_size_in_round,
            # Two keys about two different rounds: which rule governs the round
            # about to run (it can change mid-run, FIPA warms up as FedAvg), and
            # what the client must divide this payload by - which describes what
            # the *previous* aggregation left in `current_weights`. The
            # aggregator owns both, and snapshots the parameters it is
            # broadcasting for the rules that need them.
            **self.aggregator.begin_round(
                self.current_round, self.total_training_size_in_round
            ),
        }

        self.logger.info("Requesting updates from clients: %s", selected_clients)
        self._note_progress('client updates')
        for sid in selected_clients:
            emit('request_update', request_data, room=sid)

    def _trigger_global_evaluation(self) -> None:
        """Sends the aggregated model to all clients for evaluation."""
        self.logger.info("Triggering global model evaluation on all %d clients.", len(self.registered_clients))
        self.client_evaluations_this_round.clear()
        self._note_progress('client evaluations')

        data_to_send = {
            'batch_size': self.config['batch_size'],
            'current_weights': object_to_pickle_string(self.aggregator.current_weights),
            'total_training_size': self.total_training_size_in_round,
            'aggregation_denominator': self.aggregator.client_denominator(
                self.total_training_size_in_round
            ),
            'STOP': self.is_training_finished,
            'round_number': self.current_round
        }

        for sid in self.registered_clients:
            emit('stop_and_eval', data_to_send, room=sid)

    def _aggregate_updates(self):
        """Aggregates client updates based on the configured mode."""
        train_losses = [x['train_loss'] for x in self.client_updates_this_round]
        train_sizes = [x['train_size'] for x in self.client_updates_this_round]
        self.total_training_size_in_round = sum(train_sizes)

        # Hand the label distributions to the aggregator, keyed by client id, so
        # a discrepancy-aware rule can look up the sender of each update. Done
        # here rather than once at startup so the mapping is always current.
        self.aggregator.register_client_stats(self.client_stats)

        # The *effective* algorithm, not the configured one: a rule that warms
        # up spends its first rounds as plain FedAvg, and the clients were told
        # so in the round payload. If the two ever disagreed by one round, the
        # server would aggregate deltas as if they were parameters.
        algorithm = self.aggregator.effective_algorithm(self.current_round)

        if self.encryption_mode == 'no_encryption':
            self.logger.info("Aggregating plaintext updates with '%s'.", algorithm)
            self.aggregator.aggregate_weights(self.client_updates_this_round, algorithm)
        else:  # Encrypted modes
            self.logger.info("Aggregating encrypted updates with '%s'.", algorithm)
            self.aggregator.aggregate_encrypted_updates(
                self.client_updates_this_round, algorithm
            )

        if self.config.get('weighted_aggregation', True):
            self.aggregator.aggregate_train_loss_weighted(train_losses, train_sizes, self.current_round)
        else:
            self.aggregator.aggregate_train_loss(train_losses, self.current_round)

    def _shutdown_server(self, broadcast: bool = False):
        """Shuts down the Werkzeug server. Note: For development use only.

        `broadcast` exists for the watchdog. The default path runs inside a
        SocketIO handler, where flask_socketio's `emit` is bound to the request
        that is being served; the watchdog runs in a background task, where the
        same call raises for want of a request context. `socketio.emit`
        addresses every connected client instead, which is what an aborted run
        wants anyway - a normal shutdown has already told each client
        individually one line earlier.
        """
        # self.logger.info("Shutting down the server.")
        ta_address = f"http://{self.config['ip_address']}:{self.config['ta_port']}"
        if broadcast:
            self.socketio.emit('shutdown', {'ta_address': ta_address})
        else:
            emit('shutdown', {'ta_address': ta_address})
        # socketio.sleep, not time.sleep. The server runs on eventlet without
        # monkey patching, so every connection is a green thread on one OS
        # thread: the real time.sleep blocks the whole hub, the queued
        # 'shutdown' packets are never written to the sockets, and stop() below
        # then tears the server down before any client hears about it. The
        # clients see a bare connection drop instead and, having reconnection
        # enabled, retry for ever - the run finishes and the process hangs.
        # socketio.sleep yields to the hub, which flushes the writes first.
        self.socketio.sleep(1)
        # func = request.environ.get('werkzeug.server.shutdown')
        # if func is None:
        #     self.logger.error('Cannot shut down server. Not running with the Werkzeug Server.')
        #     return
        # func()
        self.logger.info("Shutting down the server.")
        self.socketio.stop()

    # --- SocketIO Event Handlers ---

    def _on_connect(self):
        self.logger.info("Client connected: %s", request.sid)

    def _on_disconnect(self):
        client_id = self.sid_to_client.pop(request.sid, None)
        self.logger.info("Client disconnected: %s (%s)", request.sid, client_id or "unknown")
        self.registered_clients.discard(request.sid)
        # Forget the connection, keep the statistics. `client_stats`
        # describes the client's *data*, not its socket, so a reconnect must not
        # restart the readiness count from scratch - which is what made the old
        # flat buffer double-count.
        if client_id is not None and self.client_sid.get(client_id) == request.sid:
            del self.client_sid[client_id]
        # In a real system, you might need to handle client dropouts during a round.

    def _on_reconnect(self):
        self.logger.info("Client reconnected: %s", request.sid)

    def _on_client_wake_up(self):
        self.logger.info("Client %s is waking up. Sending init signal with TA address.", request.sid)
        # Invece di 'init', inviamo l'indirizzo della TA.
        ta_address = f"http://{self.config['ip_address']}:{self.config['ta_port']}"
        emit('init', {'ta_address': ta_address})

        # federated_server.py

    @staticmethod
    def _client_key(data: Dict) -> str:
        """The stable identifier of the client that sent the current event.

        Clients send `client_id` (the name of their data directory, e.g.
        `client_0`), which survives a reconnect. `request.sid` is the Socket.IO
        session id: it identifies the connection and is regenerated whenever the
        client reconnects. The fallback keeps the server working with a client
        that does not send an id yet.
        """
        return data.get('client_id') or request.sid

    def _on_client_ready(self, data: Dict):
        client_id = self._client_key(data)
        self.logger.info("Client %s (sid %s) is ready and sent data stats.", client_id, request.sid)
        self._note_progress()

        # A reconnecting client comes back under a new sid. Drop the stale one,
        # otherwise `_start_next_training_round` can sample a dead sid and the
        # round waits forever for an update that will never arrive.
        previous_sid = self.client_sid.get(client_id)
        if previous_sid is not None and previous_sid != request.sid:
            self.logger.info("Client %s reconnected: replacing stale sid %s.", client_id, previous_sid)
            self.registered_clients.discard(previous_sid)
            self.sid_to_client.pop(previous_sid, None)

        self.registered_clients.add(request.sid)
        self.client_sid[client_id] = request.sid
        self.sid_to_client[request.sid] = client_id

        # Assignment, not append: a client that reports ready twice overwrites
        # its own entry instead of inflating the count.
        self.client_stats[client_id] = pickle_string_to_object(data['samples_per_class'])

        if not self.training_started and len(self.client_stats) >= self.config['num_clients']:
            self.training_started = True
            self.logger.info("All clients are ready. Finalizing initialization...")
            self._finalize_initialization_and_start_training()

    def _finalize_initialization_and_start_training(self):
        """Calculates and distributes the calibration term, then starts training."""
        # Calcola il termine di calibrazione se l'algoritmo è FedLC
        if self.config.get("aggregation_algorithm") == "FedLC":
            self.logger.info("Calculating static calibration term...")

            # 1. Aggrega i conteggi da tutti i client
            total_samples_per_class = np.sum(list(self.client_stats.values()), axis=0)
            total_samples_per_class[total_samples_per_class == 0] = 1  # Evita divisione per zero

            calibration_val = total_samples_per_class ** (-1 / 4)
            self.static_calibration_term = calibration_val

            # 3. Distribuisce il termine di calibrazione a tutti i client
            self.logger.info("Distributing static calibration term to all clients.")
            data_to_send = {'calibration_val': object_to_pickle_string(self.static_calibration_term)}
            for sid in self.registered_clients:
                emit('distribute_calibration', data_to_send, room=sid)

        # 4. Avvia il primo round di training
        self.logger.info("Initialization complete. Starting federated training process.")
        # Aggiungiamo un piccolo ritardo per assicurarci che i client processino la calibrazione
        # Cooperative sleep for the same reason as in _shutdown_server: a real
        # time.sleep here blocks the event loop, so the calibration broadcast
        # this delay exists to give the clients time to process is not even sent
        # until the delay is over.
        self.socketio.sleep(10)
        self._start_next_training_round()

    def _on_client_update(self, data: Dict):
        with self.lock:
            client_id = self._client_key(data)
            self.logger.info("Received update from client %s for round %d.", client_id, data['round_number'])

            if data['round_number'] != self.current_round:
                self.logger.warning("Received an update for an old round (%d). Current is %d. Ignoring.",
                                    data['round_number'], self.current_round)
                return

            try:
                data['weights'] = pickle_string_to_object(data['weights'])
            except Exception as e:
                self.logger.error("Error unpickling weights from client %s: %s", client_id, e)
                return

            # Stamp the identity onto the update so the aggregator can pair it
            # with the sender's label distribution in `client_stats`. Without
            # this the two can only be matched by list position, which is wrong:
            # updates arrive in whoever-finishes-first order.
            data['client_id'] = client_id
            data['sid'] = request.sid

            self.client_updates_this_round.append(data)
            self._note_progress()

            if len(self.client_updates_this_round) >= self.num_clients_per_round:
                self.logger.info("All %d client updates for round %d received. Aggregating...",
                                 self.num_clients_per_round, self.current_round)
                self._aggregate_updates()

                if self.current_round >= self.config['global_epoch'] - 1:
                    self.logger.info("Maximum number of global rounds reached. Finishing process.")
                    self.is_training_finished = True

                self._trigger_global_evaluation()

    def _on_client_eval(self, data: Dict):
        # Set inside the lock, acted on outside it: _shutdown_server now yields
        # to the event loop so the shutdown packets get written, and yielding
        # while holding this lock would be a deadlock rather than a pause. The
        # lock is an ordinary threading.Lock and eventlet is not monkey patched,
        # so a second handler waiting on it blocks the one OS thread the hub
        # runs on - and the sleeping holder could never be scheduled again.
        shutdown_after_release = False
        with self.lock:
            self.logger.info("Received evaluation from client %s.", request.sid)
            self.client_evaluations_this_round.append(data)
            self._note_progress()

            if len(self.client_evaluations_this_round) >= len(self.registered_clients):
                self.logger.info("All evaluations received for round %d. Aggregating evaluation metrics.",
                                 self.current_round)

                is_early_stopping = self.aggregator.aggregate_evaluation_results(
                    self.client_evaluations_this_round, self.current_round
                )

                if is_early_stopping:
                    self.logger.info("Early stopping condition met. Finishing process.")
                    self.is_training_finished = True

                if self.is_training_finished:
                    self.logger.info("Federated training is complete.")
                    self.aggregator.log_best_model_stats()
                    self.aggregator.save_results()

                    for sid in self.registered_clients:
                        emit("shutdown", room=sid)
                    shutdown_after_release = True
                else:
                    self.logger.info("Proceeding to the next round.")
                    self._start_next_training_round()

        if shutdown_after_release:
            self._shutdown_server()