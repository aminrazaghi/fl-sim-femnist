import os
from flwr.common import Parameters, FitIns
from flwr.common import parameters_to_ndarrays, ndarrays_to_parameters
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg


import numpy as np
import torch
import json
import wandb
from datetime import datetime, UTC

from fl_femnist2.task import Net, set_weights, get_topk_sparse, numpy_init_state_dict_like_pytorch, numpy_init_state_dict_pure_random, params_crc32

from logging import WARNING
from flwr.common.logger import log

import secrets  # for a strong random seed

class CustomFedAvg(FedAvg):
    """A strategy that keeps the core functionality of FedAvg and enables
    additional features such as: Saving global checkpoints, saving metrics to the local
    file system as a JSON, pushing metrics to Weight & Biases.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.init_seed = secrets.randbits(64)  # an integer sent to all clients

        # Downlink sparsification for EVALUATION (k2-top)
        self.eval_k_frac = 0.01

        # Internal caches
        self.layer_shapes = None
        self.param_count = None
        self.current_global_weights = None  # flat float16
        self.prev_broadcast_weights = None  # flat float16

        # A dictionary that will store the metrics generated on each round
        self.results_to_save = {}

        # Log those same metrics to W&B
        name = datetime.now(UTC).strftime("%Y-%m-%d_%H.%M.%S")
        wandb.init(project="flower-simulation-femnist2", name=f"custom-strategy-{name}")
    
        # Create a directory to save global models
        self.output_path = f"output/{name}"
        os.makedirs(self.output_path, exist_ok = True) 

    def initialize_parameters(self, client_manager):
        # Build shapes and identical init weights on the server using the seed
        model = Net()
        init_params = numpy_init_state_dict_like_pytorch(model, seed=int(self.init_seed))
        # init_params = numpy_init_state_dict_pure_random(model, seed=int(self.init_seed))

        # Cache shapes/count and flat vector for aggregation baseline
        self.layer_shapes = [arr.shape for arr in init_params]
        self.param_count = int(sum(int(np.prod(s)) for s in self.layer_shapes))
        self.current_global_weights = np.concatenate([a.ravel() for a in init_params]).astype(np.float16)

        # Before any broadcast, baseline == seed init
        self.prev_broadcast_weights = self.current_global_weights.copy()

        # NEW: compute checksum of server’s init
        self.init_crc32 = params_crc32(init_params)
        print(f"[InitCheck][Server] init_crc32={self.init_crc32}")

        # Send an empty payload in round 1; clients will use the seed to init locally
        return Parameters(tensors=[], tensor_type="")


    def configure_fit(self, server_round, parameters, client_manager):
        client_instructions = super().configure_fit(server_round, parameters, client_manager)

        # Round 1: seed-only (no parameters)
        if server_round == 1:
            for i, (client, ins) in enumerate(client_instructions):
                ins.config["seed_init"] = True
                ins.config["init_seed"] = int(self.init_seed)
                ins.config["init_crc32"] = int(self.init_crc32)
                # Ensure no parameters are sent
                ins.parameters = Parameters(tensors=[], tensor_type="")
                client_instructions[i] = (client, ins)
            return client_instructions

        # Rounds >= 2: no downlink at all (clients continue from cached global)
        for i, (client, ins) in enumerate(client_instructions):
            ins.config["seed_init"] = False
            ins.config["fit_no_downlink"] = True  # explicit signal
            ins.parameters = Parameters(tensors=[], tensor_type="")
            client_instructions[i] = (client, ins)
        return client_instructions
    

    
    def aggregate_fit_OLD(self, server_round, results, failures):
        """Aggregate received model updates and metrics, ave global model checkpoint."""

        # Call the default aggregate_fit method from FedAvg
        parameters_aggregated, metrics_aggregated = super().aggregate_fit(server_round, results, failures)

        ## Save new Global Model as a PyTorch checkpoint
        # Convert parameters to ndarrays
        ndarrays = parameters_to_ndarrays(parameters_aggregated)
        # Instantiate model
        model = Net()
        # Apply paramters to model
        set_weights(model, ndarrays)
        # Save global model in the standard PyTorch way
        torch.save(model.state_dict() , os.path.join(self.output_path,f"global_model_round_{server_round}"))

        # Return the expected outputs for aggregate_fit
        return parameters_aggregated, metrics_aggregated


    def aggregate_fit(self, server_round, results, failures):
        """Aggregate received model updates and metrics, ave global model checkpoint."""
       
        if failures:
            return None, {}

     
        param_count = self.param_count
        layer_shapes = self.layer_shapes

        print(f"param_count = {param_count }")
        print(f"layer_shapes = {layer_shapes}")

        # --- Collect all client deltas and weights ---
        client_num_examples = [fit_res.num_examples for _, fit_res in results]
        total_examples = sum(client_num_examples)

        # Each client sends [idx, vals] as parameters (both np.ndarray)
        all_client_deltas = []
        for _, fit_res in results:
            # Expect [idx, vals]
            idx, vals = parameters_to_ndarrays(fit_res.parameters)
            all_client_deltas.append((idx, vals))

        # FedAvg-style weighted aggregation on sparse vector
        agg_delta = np.zeros(param_count, dtype=np.float16)
        for (idx, vals), num_ex in zip(all_client_deltas, client_num_examples):
            agg_delta[idx] += vals * (num_ex / total_examples)

        # Update global flat
        self.current_global_weights = (self.current_global_weights + agg_delta).astype(np.float16)

        # --- Unflatten to layerwise weights ---
        layerwise_weights = []
        offset = 0
        for shape in layer_shapes:
            size = int(np.prod(shape))
            # layerwise_weights.append(new_flat_weights[offset:offset+size].reshape(shape))
            layerwise_weights.append(self.current_global_weights[offset:offset+size].reshape(shape))
            offset += size

        # --- Convert to Flower Parameters ---
        new_parameters = ndarrays_to_parameters(layerwise_weights)

        # Save model checkpoint
        model = Net()
        set_weights(model, layerwise_weights)
        torch.save(model.state_dict(), os.path.join(self.output_path, f"global_model_round_{server_round}"))

        # Aggregate custom metrics if aggregation fn was provided
        metrics_aggregated = {}
        if self.fit_metrics_aggregation_fn:
            fit_metrics = [(res.num_examples, res.metrics) for _, res in results]
            metrics_aggregated = self.fit_metrics_aggregation_fn(fit_metrics)
        elif server_round == 1:  # Only log this warning once
            log(WARNING, "No fit_metrics_aggregation_fn provided")

        return new_parameters, metrics_aggregated

    def configure_evaluate(self, server_round, parameters, client_manager):
        # return super().configure_evaluate(server_round, parameters, client_manager)

        client_instructions = super().configure_evaluate(server_round, parameters, client_manager)

        # Compute diff relative to last broadcast snapshot
        diff = (self.current_global_weights.astype(np.float32) - self.prev_broadcast_weights.astype(np.float32))
        k = max(1, int(self.eval_k_frac * diff.size))
        idx, vals = get_topk_sparse(diff.astype(np.float32), k)  # uint16 idx, float16 vals
        sparse_params = ndarrays_to_parameters([idx, vals])

        for i, (client, ins) in enumerate(client_instructions):
            ins.config["downlink_sparse_eval"] = True
            ins.parameters = sparse_params
            client_instructions[i] = (client, ins)

        # Advance broadcast baseline (we just “broadcasted” a refresh)
        self.prev_broadcast_weights = self.current_global_weights.copy()
        return client_instructions

    def aggregate_evaluate(self, server_round, results, failures):
        loss_aggregated, metrics_aggregated =  super().aggregate_evaluate(server_round, results, failures)
    
        # Print overall eval loss (and accuracy if present)
        print(f"[Round {server_round}] Eval loss: {loss_aggregated}")
        if "accuracy" in metrics_aggregated:
            print(f"[Round {server_round}] Eval accuracy: {metrics_aggregated['accuracy']}")

        # Store metrics as dictionary
        my_results = {"loss_aggregated": loss_aggregated, **metrics_aggregated}
        # Insert into local dictionary
        self.results_to_save[server_round] = my_results

        # Save metrics as json
        with open(f"{self.output_path}/results.json", "w") as json_file:
            json.dump(self.results_to_save, json_file, indent=4)

        # Log metrics to W&B
        wandb.log(my_results, step=server_round)

        # Return the expected outputs for `evaluate`
        return loss_aggregated, metrics_aggregated
