import copy
import json
import math
import os
import types
import torch
import marshal
from torch import Tensor

PARAMETERS_FILENAME = "parameters.pt"
CONFIG_FILENAME = "config.json"
STATS_FILENAME = "stats.json"
TRAINING_FILENAME = "training_config.json"

def load(path, weights_only, device):
    state_dict = torch.load(path+PARAMETERS_FILENAME, weights_only=weights_only, map_location=torch.device(device))

    config = None
    with open(path+CONFIG_FILENAME, 'r') as f:
        config = json.load(f)

    stats = None
    with open(path+STATS_FILENAME, 'r') as f:
        stats = json.load(f)

    training_config = None
    with open(path+TRAINING_FILENAME, "rb") as f:
        training_config = marshal.load(f)

    return state_dict, config, stats, training_config

def load_stats_and_model(path, weights_only, device):
    state_dict = torch.load(path+PARAMETERS_FILENAME, weights_only=weights_only, map_location=torch.device(device))
    stats = None
    with open(path+STATS_FILENAME, 'r') as f:
        stats = json.load(f)

    return state_dict, stats

def save(model, path: str, config, training_config, stats):
    try:
        os.mkdir(path[:-1])
    except:
        pass
    
    torch.save(model.state_dict(), path+PARAMETERS_FILENAME)

    with open(path+CONFIG_FILENAME, 'w') as f:
        json.dump(config, f, indent=4)

    with open(path+STATS_FILENAME, 'w') as f:
        json.dump(stats, f, indent=4)

    with open(path+TRAINING_FILENAME, 'wb') as f:
        marshal.dump(training_config, f)

    print(f"Saved to {path}/ {PARAMETERS_FILENAME}, {CONFIG_FILENAME}, {STATS_FILENAME}, {TRAINING_FILENAME}")

def build_model_from_config(model_class, state_dict, config, device, substitutions: list[tuple[str, str]], strict=True):
    model = model_class(**config).to(device)

    if state_dict is not None:
        remapped_state_dict = {}
        
        for k, v in state_dict.items():
            new_key = k

            for old, new in substitutions:
                if k.__contains__(old):
                    new_key = k.replace(old, new)

            remapped_state_dict[new_key] = v
        
        model.load_state_dict(remapped_state_dict, strict=strict)
    
    return model

def new_build_training_from_config(config, model, globals):
    instantiated_config = types.FunctionType(config, globals=globals)(model)

    criterion = instantiated_config["criterion"]["class"](**instantiated_config["criterion"]["args"])

    optimizer = instantiated_config["optimizer"]["class"](**instantiated_config["optimizer"]["args"])

    model_loss = None
    if instantiated_config["model_loss"] is not None:
        model_loss = instantiated_config["model_loss"]["class"](**instantiated_config["model_loss"]["args"])

    epochs = instantiated_config["epochs"]
    make_labels_one_hot = instantiated_config["make_labels_one_hot"]

    return {"criterion": criterion, "optimizer": optimizer, "model_loss": model_loss, "epochs": epochs, "make_labels_one_hot": make_labels_one_hot}

def build_training_from_config(config, model, globals):
    opt_args = copy.deepcopy(config["optimizer"]["args"])
    param_groups_builder = types.FunctionType(opt_args["param_groups_builder"]["func"], globals=globals)
    args = opt_args["param_groups_builder"]["args"]

    opt_args["params"] = param_groups_builder(model, **args)
    del opt_args["param_groups_builder"]

    criterion_builder = types.FunctionType(config["criterion"]["func"], globals=globals)()
    criterion = criterion_builder(**config["criterion"]["args"])

    optimizer_builder = types.FunctionType(config["optimizer"]["func"], globals=globals)()
    optimizer = optimizer_builder(**opt_args)

    model_loss_class = types.FunctionType(config["model_loss"]["func"], globals=globals)
    model_loss = None
    if model_loss_class is not None:
        model_loss = model_loss_class(**config["model_loss"]["args"])

    epochs = config["epochs"]
    make_labels_one_hot = config["make_labels_one_hot"]

    return criterion, optimizer, model_loss, epochs, make_labels_one_hot

def get_best_accelerator():
  device = None
  if torch.accelerator.is_available():
    device = torch.accelerator.current_accelerator()
  if device == None:
    device = torch.device("cpu")
  return device

def get_dft_basis(N: int, device: str | torch.device ='cpu', dtype=torch.complex64) -> Tensor:
    """
    Returns the N x N unitary DFT matrix.
    """
    # Create indices from 0 to N-1
    n = torch.arange(N, device=device) 
    
    # Create a 2D grid of indices (N, N) using outer product
    j, k = torch.meshgrid(n, n, indexing='ij')
    
    # Compute the complex exponential
    # Note: In PyTorch, '1j' is the imaginary unit
    W = torch.exp(-2j * torch.pi * j * k / N)
    
    # Normalize to make it unitary (so that W @ W.conj().T == I)
    W = W / torch.sqrt(torch.tensor(float(N), device=device))

    return W.to(dtype)

def get_dht_basis(N: int, device: str | torch.device ='cpu', dtype=torch.float32, unnormalized=False) -> Tensor:
    """
    Returns the N x N orthogonal DHT (Discrete Hartley Transform) matrix.
    
    The DHT is a real-valued transform closely related to the DFT.
    The kernel function is cas(x) = cos(x) + sin(x), and the resulting
    matrix is symmetric (H = H.T) and orthogonal (H @ H.T = I).
    """
    # Create indices from 0 to N-1
    n = torch.arange(N, device=device)

    # Create a 2D grid of indices (N, N) using outer product
    j, k = torch.meshgrid(n, n, indexing='ij')

    # Compute the cas function: cas(θ) = cos(θ) + sin(θ)
    # cas(2π·j·k/N)
    theta = 2 * torch.pi * j * k / N
    W = torch.cos(theta) + torch.sin(theta)

    if not unnormalized:
        # Normalize to make it orthogonal (so that W @ W.T == I)
        W = W / torch.sqrt(torch.tensor(float(N), device=device))

    return W.to(dtype)

def find_primitive_root(p):
        # Factor p-1
        phi = p - 1
        factors = set()
        n = phi
        d = 2
        while d * d <= n:
            while n % d == 0:
                factors.add(d)
                n //= d
            d += 1
        if n > 1:
            factors.add(n)
        # Find smallest g such that g^(phi/q) != 1 mod p for all prime factors q of phi
        for g in range(2, p):
            if all(pow(g, phi // q, p) != 1 for q in factors):
                return g
        raise Exception(f"Could not find a primitive root of {p}")

def get_ln_dht_basis(N: int, device: str | torch.device ='cpu', dtype=torch.float32, unnormalized=False) -> Tensor:
    # Step 1: Find a primitive root g of GF(p)
    p=N
    g = find_primitive_root(113)
    print(g, N)

    dlog = torch.zeros(N, device=device, dtype=torch.float64)
    power = 1
    for d in range(p - 1):
        dlog[power] = d
        power = (power * g) % p
    if N > p:
        dlog[p:] = dlog[:N - p] 

    n = torch.arange(N, device=device)

    j, k = torch.meshgrid(n, n, indexing='ij')
    theta = 2 * torch.pi * dlog[j] * k / (p - 1)

    W = torch.cos(theta) # cas = cos + sin
    W[0] = 0
    W[:,0] = 0
    W[0,0] = 1.0

    if not unnormalized:
        #W = W / torch.sqrt(torch.tensor(float(p-1), device=device))
        W, _ = torch.linalg.qr(W, mode='reduced')

    return W.to(dtype)

def get_ln_dht_mixed_dht_basis(N: int, device: str | torch.device ='cpu', dtype=torch.float32) -> Tensor:
    #mult = (get_dht_basis(N, device, dtype, True) * get_ln_dht_basis(N, device, dtype, True)) / torch.sqrt(torch.tensor(float(N), device=device))
    sum = (get_dht_basis(N, device, dtype) + get_ln_dht_basis(N, device, dtype))
    #concatenated = torch.cat([get_dht_basis(N, device, dtype), get_ln_dht_basis(N, device, dtype)], dim=1)
    Q, _ = torch.linalg.qr(sum, mode='reduced')
    return Q

def get_canonical_basis(N: int, device: str | torch.device ='cpu', dtype=torch.float32) -> Tensor:
   return torch.eye(N, device=device, dtype=dtype)

def complex_sign(z):
    """Element-wise sign function for complex tensors (phase extraction)."""
    abs_z = torch.abs(z)
    # Avoid division by zero
    return torch.where(abs_z > 0, z / abs_z, torch.zeros_like(z))