"""parkinson: A Flower / PyTorch app."""

import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from parkinson.evaluation import count_metrics, evaluate_loader
from parkinson.task import Net, compute_gradients, get_model_dims, load_data, set_seed
from parkinson.task import test as test_fn
from parkinson.task import train as train_fn

# Flower ClientApp
app = ClientApp()


def _build_model(context: Context) -> Net:
    """Build a Net sized for the `model-name` selected in run config.

    Must match the model built in server_app.py's main() for the same run,
    since that determines Net's parameter shapes.
    """
    hidden_size, num_hidden_states = get_model_dims(context.run_config["model-name"])
    return Net(
        hidden_size=hidden_size,
        num_hidden_states=num_hidden_states,
        use_metadata=bool(context.run_config.get("use-metadata", False)),
    )


def _load_model(context: Context, msg: Message) -> tuple:
    """Build a Net, load the received global weights into it, and place it
    on the best available device. Shared by train() and evaluate() since
    both need exactly this before calling load_data().

    (The backbone itself is loaded via get_base_model() inside
    train_fn/test_fn/load_data, not here - Net only holds the classifier
    head's weights.)
    """
    model = _build_model(context)
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[client] using device: {device}")
    model.to(device)
    return model, device


def _partition_args(context: Context) -> tuple:
    """Read this client's (dataset_name, model_name, partition_id,
    num_partitions), as needed by load_data()."""
    return (
        context.run_config["dataset"],
        context.run_config["model-name"],
        context.node_config["partition-id"],
        context.node_config["num-partitions"],
    )


def _data_kwargs(context: Context) -> dict:
    """Metadata/validation options for load_data(). Age/sex are read and
    encoded locally on this client; they never leave it - only model
    weights and aggregate metrics are sent back."""
    return {
        "use_metadata": bool(context.run_config.get("use-metadata", False)),
        "val_size": float(context.run_config.get("val-size", 0.0)),
    }


@app.train()
def train(msg: Message, context: Context):
    """Train the model on local data."""

    model, device = _load_model(context, msg)

    # Load the data (cached backbone embeddings, computed once per process)
    dataset_name, model_name, partition_id, num_partitions = _partition_args(context)
    trainloader, _, _ = load_data(
        dataset_name, model_name, partition_id, num_partitions, device, **_data_kwargs(context)
    )

    # Seeded per-partition (not just once) so DataLoader shuffling and
    # dropout are reproducible run to run instead of drifting by chance.
    set_seed(int(context.run_config.get("seed", 42)) + partition_id)

    # Call the training function
    # (proximal-mu is injected into the config by the FedProx strategy)
    train_loss = train_fn(
        model,
        trainloader,
        context.run_config["local-epochs"],
        msg.content["config"]["lr"],
        device,
        proximal_mu=msg.content["config"].get("proximal-mu", 0.0),
    )

    # Construct and return reply Message
    model_record = ArrayRecord.from_torch_state_dict(model.state_dict())
    metrics = {
        "train_loss": train_loss,
        "num-examples": len(trainloader.dataset),
    }
    metric_record = MetricRecord(metrics)
    content = RecordDict({"arrays": model_record, "metrics": metric_record})

    # FedOcw needs each client's local-loss gradient to solve its per-client
    # aggregation-weight QP; other strategies ignore this extra record.
    if str(msg.content["config"].get("strategy", "")).lower() == "fedocw":
        gradients = compute_gradients(model, trainloader, device)
        content["gradients"] = ArrayRecord.from_torch_state_dict(gradients)

    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context):
    """Evaluate the model on local data."""

    model, device = _load_model(context, msg)

    # Load the data (cached backbone embeddings, computed once per process)
    dataset_name, model_name, partition_id, num_partitions = _partition_args(context)
    _, valloader, testloader = load_data(
        dataset_name, model_name, partition_id, num_partitions, device, **_data_kwargs(context)
    )
    # "val" during rounds (model selection/early stopping); the server sends
    # "test" once at the end with the selected model. Under the legacy
    # protocol (val-size=0) both are the test split, as before.
    loader = testloader if msg.content["config"].get("split", "val") == "test" else valloader

    # Call the evaluation function
    eval_loss, eval_acc = test_fn(
        model,
        loader,
        device,
    )

    # Construct and return reply Message. Confusion counts (recording and
    # speaker level) are summed by the server into exact pooled metrics.
    metrics = {
        "eval_loss": eval_loss,
        "eval_acc": eval_acc,
        "num-examples": len(loader.dataset),
        # Lets the server map node ids to data partitions when it saves
        # per-client (personalized, e.g. FedOcw) models; not a data statistic.
        "partition-id": partition_id,
        **count_metrics(evaluate_loader(model, loader, device)),
    }
    metric_record = MetricRecord(metrics)
    content = RecordDict({"metrics": metric_record})
    return Message(content=content, reply_to=msg)
