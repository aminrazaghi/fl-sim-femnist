"""fl-femnist2: A Flower / PyTorch app."""

from flwr.common import Context, ndarrays_to_parameters,  Metrics
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.strategy import FedAvg
from fl_femnist2.task import Net, get_weights
from fl_femnist2.my_strategy import CustomFedAvg
from typing import List, Tuple


def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    """A function that aggregate metrics"""
    total_examples = sum(num_examples for num_examples, _ in metrics)

    # Weighted sums
    acc_sum = sum(num_examples * m["accuracy"] for num_examples, m in metrics)
    prec_sum = sum(num_examples * m["precision"] for num_examples, m in metrics)
    rec_sum = sum(num_examples * m["recall"] for num_examples, m in metrics)

    return {
        "accuracy": acc_sum / total_examples,
        # "precision": prec_sum / total_examples,
        # "recall": rec_sum / total_examples,
    }

def on_fit_config(server_round: int) -> Metrics:
    """Adjusts learning rate based on current round"""
    initial_lr = 0.01
    gamma = 0.98
    lr = initial_lr * (gamma ** (server_round - 1))
    return {"lr": lr}

def server_fn(context: Context):
    # Read from config
    num_rounds = context.run_config["num-server-rounds"]
    fraction_fit = context.run_config["fraction-fit"]

    # Initialize model parameters
    ndarrays = get_weights(Net(), quantize="float16")
    parameters = ndarrays_to_parameters(ndarrays)

    # Define strategy
    strategy = CustomFedAvg(
        fraction_fit=fraction_fit,
        fraction_evaluate=1.0,
        min_available_clients=2,
        # initial_parameters is now omitted to avoid big round-1 payload
        # initial_parameters=parameters,
        evaluate_metrics_aggregation_fn=weighted_average,
        on_fit_config_fn=on_fit_config,
    )
    config = ServerConfig(num_rounds=num_rounds)

    return ServerAppComponents(strategy=strategy, config=config)


# Create ServerApp
app = ServerApp(server_fn=server_fn)
