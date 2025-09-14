"""fl-femnist2: A Flower / PyTorch app."""

import json
import numpy as np
import torch

from flwr.client import ClientApp, NumPyClient
from flwr.common import Context, ArrayRecord, parameters_to_ndarrays
from fl_femnist2.task import Net, get_weights, load_data, set_weights, test, train, get_topk_sparse, params_crc32
from fl_femnist2.task import unflatten_to_layers, numpy_init_state_dict_like_pytorch, numpy_init_state_dict_pure_random  

import pickle
import zlib


K_FRAC = 0.01

# Quantization options: "none", "float16", "int8"
QUANTIZE_MODE = "float16"

def sizeof(obj):
    """Estimate size of a model parameter list."""
    if isinstance(obj, list):
        size = 0
        for p in obj:
            if isinstance(p, tuple) and len(p) == 2:
                # (quantized_array, scale)
                size += len(pickle.dumps(p[0])) + len(pickle.dumps(p[1]))
            else:
                size += len(pickle.dumps(p))
        return size
    return len(pickle.dumps(obj))

def simulate_lorawan_delay(message_bytes: int, transaction: str, bandwidth_kbps: float = 2.4):
    # Convert kbps to KBps and calculate delay
    delay_sec = message_bytes / (bandwidth_kbps * 1024 / 8)
    print(f"[LoRaWAN] Simulated delay for {transaction}: {delay_sec:.2f}s for {message_bytes/1024:.2f}KB")
    # time.sleep(delay_sec)

def simulate_compressed_transfer(weights):
    """Estimate zlib-compressed payload size."""
    payload = pickle.dumps(weights)
    compressed = zlib.compress(payload)
    print(f"[LoRaWAN] Compressed payload size: {len(compressed)/1024:.2f} KB")
    return len(compressed)


# Define Flower Client and client_fn
class FlowerClient(NumPyClient):
    def __init__(self, net, trainloader, valloader, local_epochs, context: Context):
        self.client_state = context.state
        self.net = net
        self.trainloader = trainloader
        self.valloader = valloader
        self.local_epochs = local_epochs
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.net.to(self.device)

        self.layer_shapes = [tuple(t.shape) for t in self.net.state_dict().values()]

        self.client_id = context.node_config.get("partition-id", "unknown")

    def _weights_minmax(self):
        mn, mx = float("inf"), float("-inf")
        with torch.no_grad():
            for t in self.net.state_dict().values():
                # works on CPU or GPU, any dtype (fp16/fp32)
                mn = min(mn, t.min().item())
                mx = max(mx, t.max().item())
        return mn, mx

    def fit(self, parameters, config):
        seed_round = bool(config.get("seed_init", False))
        # downlink_sparse = bool(config.get("downlink_sparse", False))
        fit_no_downlink = bool(config.get("fit_no_downlink", False))

        if seed_round:
            # Round 1: init from seed, cache global_flat baseline
            init_seed = int(config["init_seed"])
            
            init_params = numpy_init_state_dict_like_pytorch(self.net, init_seed)
            # init_params = numpy_init_state_dict_pure_random(self.net, init_seed)
            set_weights(self.net, init_params, quantize=QUANTIZE_MODE)

            start_flat = np.concatenate([a.ravel() for a in init_params]).astype(np.float16)
            self._set_global_flat(start_flat)
            received_params = init_params
            # recv_bytes = 0
            print(f"[InitSeed] Initialized local model from seed={init_seed}")
            # NEW: compute client checksum and compare to server expectation

            client_crc = params_crc32(init_params)
            expected_crc = int(config.get("init_crc32", -1))
            init_match = (client_crc == expected_crc)
            print(f"[InitCheck][Client] client_init_crc32={client_crc} "
                f"expected_crc32={expected_crc} match={init_match}")

        elif fit_no_downlink or len(parameters) == 0:
            # No parameters sent for fit (steady-state rounds)
            prev_flat = self._get_global_flat()
            if prev_flat is None:
                # Extremely unlikely fallback: derive from current model
                cur_layerwise = get_weights(self.net, quantize=QUANTIZE_MODE)
                prev_flat = np.concatenate([a.ravel() for a in cur_layerwise]).astype(np.float16)

            # Ensure model matches cached global before training
            start_layerwise = unflatten_to_layers(prev_flat, self.layer_shapes)
            set_weights(self.net, start_layerwise, quantize=QUANTIZE_MODE)
            
            received_params = start_layerwise
            # recv_bytes = 0
            print("[Fit] No downlink parameters; continuing from cached global snapshot")


        print(config)

        if seed_round:
            pre_mn, pre_mx = self._weights_minmax()
            print(f"[Client {self.client_id}] Weights BEFORE fit: min={pre_mn:.6f}, max={pre_mx:.6f}")

        # Train
        train_loss = train(self.net, self.trainloader, self.local_epochs, config["lr"], self.device)

        post_mn, post_mx = self._weights_minmax()
        print(f"[Client {self.client_id}] Weights AFTER fit:  min={post_mn:.6f}, max={post_mx:.6f}")

        # Compute sparse k1-top delta vs. received baseline
        current_weights = get_weights(self.net, quantize=QUANTIZE_MODE)
        deltas = [curr - recv for curr, recv in zip(current_weights, received_params)]
        flat_delta = np.concatenate([d.ravel() for d in deltas])
        k = max(1, int(K_FRAC * flat_delta.size))
        idx, vals = get_topk_sparse(flat_delta, k)

        # # Also send total param count and shape info for reconstruction (e.g., as a metric or config)
        # param_count = flat_delta.size
        # layer_shapes = [d.shape for d in deltas]  # Needed on server for reshaping
        
        # --- NEW: simulate dense-masked + compression ---
        # Build a dense float16 vector with zeros outside Top-K
        N = flat_delta.size
        dense_masked = np.zeros(N, dtype=np.float16)
        dense_masked[idx] = vals  # idx is uint16; fine for NumPy indexing

        # Measure compressed size (pickle -> zlib), consistent with your current logging
        payload_dense = pickle.dumps(dense_masked)
        compressed_dense = zlib.compress(payload_dense)
        dense_bytes = len(compressed_dense)

        # Compare with your existing sparse payload size
        sparse_bytes = sizeof([idx, vals])  # your helper already used for uplink logging

        print(
            f"[LoRaWAN] Dense-masked compressed: {dense_bytes/1024:.2f} KB "
            f"(vs sparse idx/vals: {sparse_bytes/1024:.2f} KB) "
            f"@ K={k} ({k/N:.4f} of {N})"
        )


        # Update local "prev_weights" for your existing bookkeeping (optional)
        self.client_state["prev_weights"] = ArrayRecord(current_weights)

        # Uplink simulation/logging
        upl = sizeof([idx, vals])
        print(f"[LoRaWAN] Sending sparsed updated weights: {upl/1024:.2f} KB")
        simulate_lorawan_delay(upl, "Sending sparced updated weights")
        simulate_compressed_transfer([idx, vals])

        return (
            [idx, vals],   # <--- list of two arrays
            len(self.trainloader.dataset),
            {"train_loss": train_loss},
        )

    def evaluate(self, parameters, config):
        downlink_sparse_eval = bool(config.get("downlink_sparse_eval", False))

        if downlink_sparse_eval:
            # Received k2-top sparse delta relative to cached global
            idx, vals = parameters
            # idx, vals = parameters_to_ndarrays(parameters)
            
            # Log true on-wire size
            recv_bytes = sizeof([idx, vals])
            print(f"[LoRaWAN] Received sparse eval refresh: {recv_bytes/1024:.2f} KB")
            simulate_lorawan_delay(recv_bytes, "Receiving weights (eval, sparse)")
            
            
            prev_flat = self._get_global_flat()
            if prev_flat is None:
                # Fallback: derive baseline from current model
                cur_layerwise = get_weights(self.net, quantize=QUANTIZE_MODE)
                prev_flat = np.concatenate([a.ravel() for a in cur_layerwise]).astype(np.float16)

            new_flat = prev_flat.copy()
            new_flat[idx] += vals

            # Apply and cache
            new_layerwise = unflatten_to_layers(new_flat, self.layer_shapes)
            set_weights(self.net, new_layerwise, quantize=QUANTIZE_MODE)
            self._set_global_flat(new_flat)

        loss, accuracy, precision, recall = test(self.net, self.valloader, self.device)
        return loss, len(self.valloader.dataset), {
            "accuracy": float(accuracy),
            "precision": precision,
            "recall": recall,
        }

    def _get_global_flat(self):
        rec = self.client_state.get("global_flat", None)
        return ArrayRecord.to_numpy_ndarrays(rec)[0] if rec else None


    def _set_global_flat(self, flat: np.ndarray):
        # Store as an ArrayRecord (list-of-arrays is safest)
        self.client_state["global_flat"] = ArrayRecord([flat.astype(np.float16)])


def client_fn(context: Context):
    # Load model and data
    net = Net()
    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    trainloader, valloader = load_data(partition_id, num_partitions)
    local_epochs = context.run_config["local-epochs"]

    # Return Client instance
    return FlowerClient(net, trainloader, valloader, local_epochs, context).to_client()


# Flower ClientApp
app = ClientApp(
    client_fn,
)
