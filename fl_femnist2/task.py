"""fl-femnist2: A Flower / PyTorch app."""

from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import IidPartitioner
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Normalize, ToTensor

import json
import numpy as np
from torch.utils.data import Dataset
from sklearn.metrics import precision_score, recall_score

import time
import zlib

# Net2
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 5, padding=2)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)    # new
        self.act = nn.ReLU()
        self.pool = nn.MaxPool2d(2, 2)
        self.gap = nn.AdaptiveMaxPool2d((1, 1))
        self.fc = nn.Linear(64, 62)

    def forward(self, x):
        x = x.reshape(-1, 1, 28, 28)
        x = self.pool(self.act(self.conv1(x)))          # 16x14x14
        x = self.pool(self.act(self.conv2(x)))          # 32x7x7
        x = self.pool(self.act(self.conv3(x)))          # 64x3x3
        x = self.gap(x)                                 # 64x1x1
        x = x.view(x.size(0), -1)                       # (batch, 64)
        return self.fc(x)


# class Net(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.conv1 = nn.Conv2d(1, 32, 7, padding=3)
#         self.act = nn.ReLU()
#         self.pool = nn.MaxPool2d(2, 2)
#         self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
#         self.out = nn.Linear(64 * 7 * 7, 62)

#     def forward(self, x):
#         x = x.reshape(-1, 1, 28, 28)
#         x = self.pool(self.act(self.conv1(x)))
#         x = self.pool(self.act(self.conv2(x)))
#         x = x.flatten(1)
#         # return self.dense2(self.act(self.dense1(x)))
#         return self.out(x)


# #  Net1
# class Net1(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.conv1 = nn.Conv2d(1, 16, 5, padding=2)  # was 32
#         self.act = nn.ReLU()
#         self.pool = nn.MaxPool2d(2, 2)
#         self.conv2 = nn.Conv2d(16, 32, 3, padding=1) # was 64
#         self.out = nn.Linear(32 * 7 * 7, 62)          # adjust input size

#     def forward(self, x):
#         x = x.reshape(-1, 1, 28, 28)
#         x = self.pool(self.act(self.conv1(x)))
#         x = self.pool(self.act(self.conv2(x)))
#         x = x.flatten(1)
#         return self.out(x)

#  Net
class OriginalNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 7, padding=3)
        self.act = nn.ReLU()
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.out = nn.Linear(64 * 7 * 7, 62)

    def forward(self, x):
        x = x.reshape(-1, 1, 28, 28)
        x = self.pool(self.act(self.conv1(x)))
        x = self.pool(self.act(self.conv2(x)))
        x = x.flatten(1)
        return self.out(x)
    
fds = None  # Cache FederatedDataset


class FEMNISTDataset(Dataset):
    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx]
        label = self.labels[idx]

        img = np.array(img, dtype=np.float32).reshape(28, 28)
        img = (0.5 - img) / 0.5
        img = np.expand_dims(img, axis=0)  # shape (1,28,28)
        img = torch.tensor(img, dtype=torch.float32)

        return img, label


def load_data(partition_id: int, num_partitions: int):
    """
    Load data for a specific supernode from prepared LEAF FEMNIST JSON files.
    A supernode can aggregate data from multiple users.
    """

    files_per_supernode = 36 // num_partitions

    start_idx = partition_id * files_per_supernode
    end_idx = start_idx + files_per_supernode

    images_train = []
    labels_train = []
    images_test = []
    labels_test = []

    for idx in range(start_idx, end_idx):
        train_json_path = f"data/train/all_data_{idx}_niid_05_keep_0_train_9.json"
        test_json_path = f"data/test/all_data_{idx}_niid_05_keep_0_test_9.json"

        # Load training data
        with open(train_json_path, "r") as f:
            train_data = json.load(f)

        for user in train_data["users"]:
            images_train.extend(train_data["user_data"][user]["x"])
            labels_train.extend(train_data["user_data"][user]["y"])

        # Load test data
        with open(test_json_path, "r") as f:
            test_data = json.load(f)

        for user in test_data["users"]:
            images_test.extend(test_data["user_data"][user]["x"])
            labels_test.extend(test_data["user_data"][user]["y"])

    train_dataset = FEMNISTDataset(images_train, labels_train) #, transform=transform)
    test_dataset = FEMNISTDataset(images_test, labels_test) #, transform=transform)

    trainloader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    testloader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    return trainloader, testloader


def train(net, trainloader, epochs, lr, device):
    """Train the model on the training set."""
    
    start_time = time.time()  # Start timing

    net.to(device)  # move model to GPU if available
    criterion = torch.nn.CrossEntropyLoss().to(device)
    # optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.5)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.98)

    net.train()
    running_loss = 0.0
    for _ in range(epochs):
        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = net(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        scheduler.step()

    end_time = time.time()  # Stop timing
    train_duration = end_time - start_time
    print(f"[Training] Local epochs: {epochs}, Time taken: {train_duration:.2f}s")
    
    avg_trainloss = running_loss / len(trainloader)
    return avg_trainloss


def test(net, testloader, device):
    """Validate the model on the test set."""
    net.to(device)
    criterion = torch.nn.CrossEntropyLoss()
    
    all_preds = []
    all_labels = []
    loss = 0.0

    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(device), labels.to(device)
            outputs = net(images)
            loss += criterion(outputs, labels).item()
            preds = outputs.argmax(dim=1)
            
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())

    all_preds = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()
    
    accuracy = (all_preds == all_labels).mean()
    precision = precision_score(all_labels, all_preds, average="macro", zero_division=0)
    recall = recall_score(all_labels, all_preds, average="macro", zero_division=0)
        
    loss = loss / len(testloader)
    
    return loss, accuracy, precision, recall


def get_weights(net, quantize: str = "float16"):
    # return [val.cpu().numpy() for _, val in net.state_dict().items()] # Default
    return [val.cpu().numpy().astype(np.float16) for _, val in net.state_dict().items()] # Quantize to 16-bit


def set_weights(net, parameters, quantize: str = "float16"):
    params_dict = zip(net.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    net.load_state_dict(state_dict, strict=True)


def get_topk_sparse(flat_delta, k):
    # Find top-K indices and their values
    idx = np.argpartition(np.abs(flat_delta), -k)[-k:]
    idx = idx.astype(np.uint16)    # Save space!
    vals = flat_delta[idx].astype(np.float16)
    return idx, vals

def unflatten_to_layers(flat_params, layer_shapes):
    params = []
    idx = 0
    for shape in layer_shapes:
        n = np.prod(shape)
        params.append(flat_params[idx:idx+n].reshape(shape))
        idx += n
    return params


# --- NumPy-based, PyTorch-like initialization utilities ---

def _calc_fan_in(shape):
    # Conv2d weight: (out_c, in_c, kH, kW); Linear weight: (out_f, in_f)
    if len(shape) == 2:  # Linear
        fan_in = shape[1]
    elif len(shape) == 4:  # Conv2d
        fan_in = shape[1] * shape[2] * shape[3]
    else:
        # Bias or other 1D params
        fan_in = shape[0] if len(shape) > 0 else 1
    return max(1, int(fan_in))

def _kaiming_uniform_numpy(rng, shape, a=np.sqrt(5.0)):
    # Same gain as PyTorch default for ReLU (a=√5 is used to compute bias bound; fan mode=in)
    fan_in = _calc_fan_in(shape)
    # PyTorch kaiming_uniform_: bound = sqrt(6/fan_in) / gain, with gain for ReLU = sqrt(2)
    gain = np.sqrt(2.0)
    bound = np.sqrt(6.0 / fan_in) / gain
    return rng.uniform(low=-bound, high=bound, size=shape).astype(np.float32)

def _bias_uniform_numpy(rng, fan_in):
    bound = 1.0 / np.sqrt(fan_in)
    return lambda shape: rng.uniform(low=-bound, high=bound, size=shape).astype(np.float32)

def numpy_init_state_dict_like_pytorch(net, seed: int):
    """
    Create a list of NumPy arrays (same order/shapes as net.state_dict().items())
    initialized like PyTorch defaults (Conv/Linear weights: kaiming_uniform, biases uniform).
    """
    rng = np.random.default_rng(seed)
    params = []
    for name, tensor in net.state_dict().items():
        shape = tuple(tensor.shape)
        # Heuristic: weights end with ".weight", biases with ".bias"
        if name.endswith(".weight"):
            if len(shape) in (2, 4):
                arr = _kaiming_uniform_numpy(rng, shape)  # Conv/Linear
            else:
                # Fallback for rare cases
                arr = rng.standard_normal(size=shape).astype(np.float32) * 0.01
        elif name.endswith(".bias"):
            fan_in = _calc_fan_in(shape if len(shape) > 0 else (1,))
            arr = _bias_uniform_numpy(rng, fan_in)(shape)
        else:
            # Default: zeros
            arr = np.zeros(shape, dtype=np.float32)
        params.append(arr.astype(np.float16))  # keep your float16 line-up
    return params

def numpy_init_state_dict_pure_random(net, seed: int, dist: str = "uniform", scale: float = 0.05, randomize_bias: bool = False):
    """
    Layer-agnostic init for all weights using a single RNG distribution.
    Biases set to zero (stable). Returns float16 arrays matching state_dict order.
    dist: "normal" => N(0, scale), "uniform" => U(-scale, +scale)
    """
    rng = np.random.default_rng(seed)
    params = []
    for name, tensor in net.state_dict().items():
        shape = tuple(tensor.shape)
        if name.endswith(".bias") and not randomize_bias:
            arr = np.zeros(shape, dtype=np.float32)
        else:
            if dist == "normal":
                arr = rng.standard_normal(size=shape).astype(np.float32) * scale
            elif dist == "uniform":
                arr = rng.uniform(low=-scale, high=scale, size=shape).astype(np.float32)
            else:
                raise ValueError(f"Unknown dist '{dist}'")
        params.append(arr.astype(np.float16))
    return params


def params_crc32(layerwise_params) -> int:
    """CRC32 over float16 bytes of all layerwise arrays (C-order)."""
    c = 0
    for a in layerwise_params:
        arr = np.asarray(a, dtype=np.float16, order="C")
        c = zlib.crc32(arr.tobytes(), c)
    return int(c)
