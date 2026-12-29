"""Flower client for local classifier training and evaluation."""

import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from parkinson.evaluation import count_metrics, evaluate_loader
from parkinson.task import Net, compute_gradients, get_model_dims, load_data, set_seed
from parkinson.task import test as test_fn
from parkinson.task import train as train_fn

app = ClientApp()


def _build_model(context: Context) -> Net:
    """Match the classifier dimensions to the server's chosen backbone."""
    hidden_size, num_hidden_states = get_model_dims(context.run_config["model-name"])
    return Net(
        hidden_size=hidden_size,
        num_hidden_states=num_hidden_states,
        use_metadata=bool(context.run_config.get("use-metadata", False)),
    )


def _load_model(context: Context, msg: Message) -> tuple:
    """Load the received classifier weights on the client device."""
    model = _build_model(context)
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[client] using device: {device}")
    model.to(device)
    return model, device


def _client_loaders(context: Context, device):
    """Use the same partition and cohort settings for training and evaluation."""
    config = context.run_config
    partition_id = context.node_config["partition-id"]
    loaders = load_data(
        dataset_name=config["dataset"],
        model_name=config["model-name"],
        partition_id=partition_id,
        num_partitions=context.node_config["num-partitions"],
        device=device,
        use_metadata=bool(config.get("use-metadata", False)),
        val_size=float(config.get("val-size", 0.0)),
    )
    return partition_id, loaders


@app.train()
def train(msg: Message, context: Context):
    model, device = _load_model(context, msg)

    partition_id, (train_loader, _, _) = _client_loaders(context, device)

    # Offset the seed by partition for reproducible shuffling and dropout.
    set_seed(int(context.run_config.get("seed", 42)) + partition_id)

    # FedProx supplies proximal-mu through the message config.
    train_loss = train_fn(
        model,
        train_loader,
        context.run_config["local-epochs"],
        msg.content["config"]["lr"],
        device,
        proximal_mu=msg.content["config"].get("proximal-mu", 0.0),
    )

    model_record = ArrayRecord.from_torch_state_dict(model.state_dict())
    metrics = {
        "train_loss": train_loss,
        "num-examples": len(train_loader.dataset),
    }
    metric_record = MetricRecord(metrics)
    content = RecordDict({"arrays": model_record, "metrics": metric_record})

    # FedOcw uses local gradients to optimize aggregation weights.
    if str(msg.content["config"].get("strategy", "")).lower() == "fedocw":
        gradients = compute_gradients(model, train_loader, device)
        content["gradients"] = ArrayRecord.from_torch_state_dict(gradients)

    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context):
    model, device = _load_model(context, msg)

    partition_id, (_, validation_loader, test_loader) = _client_loaders(context, device)
    # Use validation during selection and test once afterward when a validation split exists.
    loader = test_loader if msg.content["config"].get("split", "val") == "test" else validation_loader

    eval_loss, eval_acc = test_fn(model, loader, device)

    # Return confusion counts so the server can compute pooled metrics.
    metrics = {
        "eval_loss": eval_loss,
        "eval_acc": eval_acc,
        "num-examples": len(loader.dataset),
        # Map Flower node IDs to partitions for personalized checkpoints.
        "partition-id": partition_id,
        **count_metrics(evaluate_loader(model, loader, device)),
    }
    metric_record = MetricRecord(metrics)
    content = RecordDict({"metrics": metric_record})
    return Message(content=content, reply_to=msg)
