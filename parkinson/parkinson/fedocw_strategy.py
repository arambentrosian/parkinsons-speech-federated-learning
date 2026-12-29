"""FedOcw: Optimized Client Weights for Federated Learning.

Implementation of the FedOcw algorithm from:
    Quan et al., "FedOcw: optimized federated learning for cross-lingual
    speech-based Parkinson's disease detection", npj Digital Medicine (2025).

FedOcw computes per-client personalized models by solving a quadratic
programming problem that optimizes aggregation weights for each client,
enabling effective cross-lingual knowledge transfer.
"""

from collections import OrderedDict
from collections.abc import Iterable
from logging import INFO, WARNING
from typing import Callable, Optional

import numpy as np
from cvxopt import matrix, solvers

from flwr.common import (
    ArrayRecord,
    Array,
    ConfigRecord,
    Message,
    MessageType,
    MetricRecord,
    RecordDict,
    log,
)
from flwr.server import Grid
from flwr.serverapp.strategy import FedAvg
from flwr.serverapp.strategy.strategy_utils import (
    aggregate_metricrecords,
    sample_nodes,
)


def _solve_qp(c_vec, k_idx, beta, mu, M):
    """Solve the FedOcw quadratic program (Eq. 17) for one client and one layer.

    Minimizes:  v^T · c + μ · ||v - β||²
    Subject to: v >= -α_k,  Σ v_i = 0

    where α_k is a one-hot vector (1 at index k, 0 elsewhere).

    Parameters
    ----------
    c_vec : np.ndarray
        M-dimensional inner product vector: c[m] = grad_k · (θ_m − η·grad_m)
    k_idx : int
        Index of the target client (0-based).
    beta : np.ndarray
        M-dimensional vector: β_k = w*_k − α_k (standard weight minus one-hot).
    mu : float
        Regularization parameter (paper uses 0.05).
    M : int
        Number of participating clients.

    Returns
    -------
    np.ndarray
        M-dimensional weight vector w_k (non-negative, sums to 1).
    """
    # QP form: min 0.5 x^T P x + q^T x
    # Expanding: v^T c + μ ||v - β||² = v^T c + μ (v^T v - 2 β^T v + β^T β)
    #          = μ v^T v + (c - 2μβ)^T v + const
    # So: P = 2μ I,  q = c - 2μβ
    P = matrix(2.0 * mu * np.eye(M, dtype=np.float64))
    q = matrix((c_vec - 2.0 * mu * beta).astype(np.float64))

    # Inequality constraint: v >= -α_k  =>  -v <= α_k  =>  G v <= h
    # where G = -I, h = α_k
    G = matrix(-np.eye(M, dtype=np.float64))
    alpha_k = np.zeros(M, dtype=np.float64)
    alpha_k[k_idx] = 1.0
    h = matrix(alpha_k)

    # Equality constraint: Σ v_i = 0  =>  A v = b
    A = matrix(np.ones((1, M), dtype=np.float64))
    b = matrix(np.zeros(1, dtype=np.float64))

    # Solver settings from paper Table 10
    solvers.options["show_progress"] = False
    solvers.options["maxiters"] = 20
    solvers.options["abstol"] = 1e-3
    solvers.options["reltol"] = 1e-3
    solvers.options["feastol"] = 1e-3

    try:
        sol = solvers.qp(P, q, G, h, A, b)
        if sol["status"] == "optimal" or sol["status"] == "unknown":
            v = np.array(sol["x"]).flatten()
            w = v + alpha_k
            # Clamp negatives from numerical noise and renormalize
            w = np.maximum(w, 0.0)
            w_sum = w.sum()
            if w_sum > 0:
                w /= w_sum
            else:
                w = np.ones(M) / M
            return w
    except Exception as e:
        log(WARNING, "FedOcw QP solver failed: %s. Falling back to uniform weights.", e)

    # Fallback: uniform weights
    return np.ones(M) / M


class FedOcw(FedAvg):
    """FedOcw: Optimized Client Weights for Federated Learning.

    Per-client personalized aggregation via quadratic programming.
    Each client receives a unique model computed as a weighted combination
    of all client updates, with weights dynamically optimized to maximize
    expected local loss reduction.

    Parameters
    ----------
    mu : float (default: 0.05)
        Regularization parameter controlling deviation from standard
        FedAvg-like weighting (paper uses 0.05 consistently).
    eta : float (default: 0.001)
        Learning rate used in the aggregation formula θ_m − η·∇l_m(θ_m).
        Should match the client-side training learning rate.
    fraction_train : float (default: 1.0)
        Fraction of nodes used during training.
    fraction_evaluate : float (default: 1.0)
        Fraction of nodes used during validation.
    """

    def __init__(
        self,
        mu: float = 0.05,
        eta: float = 0.001,
        fraction_train: float = 1.0,
        fraction_evaluate: float = 1.0,
        min_train_nodes: int = 2,
        min_evaluate_nodes: int = 2,
        min_available_nodes: int = 2,
        weighted_by_key: str = "num-examples",
        arrayrecord_key: str = "arrays",
        configrecord_key: str = "config",
        train_metrics_aggr_fn: Optional[
            Callable[[list[RecordDict], str], MetricRecord]
        ] = None,
        evaluate_metrics_aggr_fn: Optional[
            Callable[[list[RecordDict], str], MetricRecord]
        ] = None,
    ) -> None:
        super().__init__(
            fraction_train=fraction_train,
            fraction_evaluate=fraction_evaluate,
            min_train_nodes=min_train_nodes,
            min_evaluate_nodes=min_evaluate_nodes,
            min_available_nodes=min_available_nodes,
            weighted_by_key=weighted_by_key,
            arrayrecord_key=arrayrecord_key,
            configrecord_key=configrecord_key,
            train_metrics_aggr_fn=train_metrics_aggr_fn,
            evaluate_metrics_aggr_fn=evaluate_metrics_aggr_fn,
        )
        self.mu = mu
        self.eta = eta
        # Per-client personalized models: node_id -> ArrayRecord
        self.client_models: dict[int, ArrayRecord] = {}
        # Best-model tracking
        self.best_eval_acc: float = 0.0
        self.best_global_arrays: Optional[ArrayRecord] = None
        self._latest_global_arrays: Optional[ArrayRecord] = None

    def summary(self) -> None:
        """Log summary configuration of FedOcw."""
        super().summary()
        log(INFO, "\t└──> FedOcw parameters:")
        log(INFO, "\t\t├── mu (regularization): %.4f", self.mu)
        log(INFO, "\t\t└── eta (aggregation lr): %.6f", self.eta)

    def configure_train(
        self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid
    ) -> Iterable[Message]:
        """Configure training: send personalized models to each client."""
        if self.fraction_train == 0.0:
            return []

        # Sample nodes
        num_nodes = int(len(list(grid.get_node_ids())) * self.fraction_train)
        sample_size = max(num_nodes, self.min_train_nodes)
        node_ids, num_total = sample_nodes(grid, self.min_available_nodes, sample_size)
        log(
            INFO,
            "configure_train [FedOcw]: Sampled %s nodes (out of %s)",
            len(node_ids),
            len(num_total),
        )

        config["server-round"] = server_round

        messages = []
        for node_id in node_ids:
            # Use personalized model if available, otherwise global model
            client_arrays = self.client_models.get(node_id, arrays)
            record = RecordDict(
                {self.arrayrecord_key: client_arrays, self.configrecord_key: config}
            )
            messages.append(
                Message(
                    content=record,
                    message_type=MessageType.TRAIN,
                    dst_node_id=node_id,
                )
            )
        return messages

    def aggregate_train(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> tuple[Optional[ArrayRecord], Optional[MetricRecord]]:
        """Aggregate using FedOcw: per-client optimized weights via QP.

        For each client k and each named parameter layer:
        1. Compute c[m] = flatten(grad_k) · flatten(θ_m − η·grad_m)
        2. Solve QP for optimal weights w_k
        3. Compute personalized model: θ^{t+1}_k = Σ_m w_k(m)·(θ_m − η·grad_m)
        """
        # Skip default validation since FedOcw replies contain 2 ArrayRecords
        # ("arrays" + "gradients") instead of the expected 1
        valid_replies, _ = self._check_and_log_replies(
            replies, is_train=True, validate=False
        )

        if not valid_replies:
            return None, None

        # Extract data from each reply
        # Map: node_id -> (params_dict, grads_dict, num_examples)
        client_data = {}
        node_ids = []
        for msg in valid_replies:
            node_id = msg.metadata.src_node_id
            node_ids.append(node_id)

            params_record = msg.content[self.arrayrecord_key]
            grads_record = msg.content["gradients"]
            metrics_record = next(iter(msg.content.metric_records.values()))
            num_examples = int(metrics_record[self.weighted_by_key])

            # Convert to numpy dicts
            params_np = OrderedDict(
                {k: v.numpy() for k, v in params_record.items()}
            )
            grads_np = OrderedDict(
                {k: v.numpy() for k, v in grads_record.items()}
            )

            client_data[node_id] = (params_np, grads_np, num_examples)

        M = len(node_ids)
        if M == 0:
            return None, None

        # Build ordered index
        node_id_to_idx = {nid: i for i, nid in enumerate(node_ids)}

        # Compute total N and standard weights w*_k = n_k / N
        total_examples = sum(d[2] for d in client_data.values())
        standard_weights = np.array(
            [client_data[nid][2] / total_examples for nid in node_ids],
            dtype=np.float64,
        )

        # Get parameter names from first client
        param_names = list(client_data[node_ids[0]][0].keys())

        # Precompute (θ_m − η·∇l_m) for all clients and all params
        adjusted_params = {}  # node_id -> {param_name -> np.ndarray}
        for nid in node_ids:
            params_np, grads_np, _ = client_data[nid]
            adjusted_params[nid] = {
                name: params_np[name] - self.eta * grads_np[name]
                for name in param_names
            }

        # For each client k, compute personalized model
        personalized_models = {}  # node_id -> {param_name -> np.ndarray}

        for k_nid in node_ids:
            k_idx = node_id_to_idx[k_nid]
            _, k_grads, _ = client_data[k_nid]

            # α_k: one-hot at k_idx
            alpha_k = np.zeros(M, dtype=np.float64)
            alpha_k[k_idx] = 1.0

            # β_k = w*_k − α_k (Eq. 20)
            beta_k = standard_weights.copy()
            beta_k -= alpha_k

            personalized_params = {}

            for name in param_names:
                grad_k_flat = k_grads[name].flatten().astype(np.float64)

                # Compute inner product vector c[m] for each client m (Eq. 11)
                c_vec = np.zeros(M, dtype=np.float64)
                for m_nid in node_ids:
                    m_idx = node_id_to_idx[m_nid]
                    adj_m_flat = adjusted_params[m_nid][name].flatten().astype(np.float64)
                    c_vec[m_idx] = np.dot(grad_k_flat, adj_m_flat)

                # Solve QP for this client and layer (Eq. 17)
                w_k = _solve_qp(c_vec, k_idx, beta_k, self.mu, M)

                # Compute personalized parameter (Eq. 7):
                # θ^{t+1}_{k,l} = Σ_m w_k(m) * (θ_m_l − η * ∇l_m_l)
                new_param = np.zeros_like(
                    client_data[node_ids[0]][0][name], dtype=np.float64
                )
                for m_nid in node_ids:
                    m_idx = node_id_to_idx[m_nid]
                    new_param += w_k[m_idx] * adjusted_params[m_nid][name].astype(
                        np.float64
                    )

                personalized_params[name] = new_param

            personalized_models[k_nid] = personalized_params

        # Store personalized models as ArrayRecords for next round
        for nid in node_ids:
            self.client_models[nid] = ArrayRecord(
                OrderedDict(
                    {
                        k: Array(np.asarray(v))
                        for k, v in personalized_models[nid].items()
                    }
                )
            )

        # Return average of personalized models as representative global model
        avg_params: dict[str, np.ndarray] = {}
        for name in param_names:
            stacked = np.stack(
                [personalized_models[nid][name] for nid in node_ids]
            )
            avg_params[name] = stacked.mean(axis=0)

        global_arrays = ArrayRecord(
            OrderedDict(
                {k: Array(np.asarray(v)) for k, v in avg_params.items()}
            )
        )

        # Aggregate training metrics
        reply_contents = [msg.content for msg in valid_replies]
        metrics = self.train_metrics_aggr_fn(
            reply_contents,
            self.weighted_by_key,
        )

        log(
            INFO,
            "FedOcw aggregate_train (round %s): "
            "Computed personalized models for %d clients.",
            server_round,
            M,
        )

        # Cache latest global arrays so aggregate_evaluate can reference them
        self._latest_global_arrays = global_arrays

        return global_arrays, metrics

    def configure_evaluate(
        self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid
    ) -> Iterable[Message]:
        """Configure evaluation: send personalized models to each client."""
        if self.fraction_evaluate == 0.0:
            return []

        num_nodes = int(len(list(grid.get_node_ids())) * self.fraction_evaluate)
        sample_size = max(num_nodes, self.min_evaluate_nodes)
        node_ids, num_total = sample_nodes(grid, self.min_available_nodes, sample_size)
        log(
            INFO,
            "configure_evaluate [FedOcw]: Sampled %s nodes (out of %s)",
            len(node_ids),
            len(num_total),
        )

        config["server-round"] = server_round

        messages = []
        for node_id in node_ids:
            # Use personalized model if available, otherwise global model
            client_arrays = self.client_models.get(node_id, arrays)
            record = RecordDict(
                {self.arrayrecord_key: client_arrays, self.configrecord_key: config}
            )
            messages.append(
                Message(
                    content=record,
                    message_type=MessageType.EVALUATE,
                    dst_node_id=node_id,
                )
            )
        return messages

    def aggregate_evaluate(
        self,
        server_round: int,
        replies: Iterable[Message],
    ):
        """Aggregate evaluation results and track the best global model."""
        metrics = super().aggregate_evaluate(server_round, replies)
        if metrics is not None:
            acc = metrics.get("eval_acc", 0.0)
            if acc > self.best_eval_acc and self._latest_global_arrays is not None:
                self.best_eval_acc = acc
                self.best_global_arrays = self._latest_global_arrays
                log(INFO, "New best eval_acc=%.4f at round %s", acc, server_round)
        return metrics
