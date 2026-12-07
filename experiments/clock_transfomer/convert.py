import sys

from lib.dataset import CustomDataset, createBinaryModularData, createBinaryModularData, randomSplit
import torch
from torch.utils.data import DataLoader
from torchinfo import summary
from torch.nn import CrossEntropyLoss, MSELoss
from torch.optim import AdamW
from lib.train import train
from lib.utility import build_model_from_config, load, new_build_training_from_config, get_best_accelerator, load_stats_and_model, save
import json
from model import Transformer

device = get_best_accelerator()
print(device)

module = 113

# Model

DIR_NAME = "transformer_clock_1"

state_dict, stats = load_stats_and_model(path=f"{sys.path[0]}/data/{DIR_NAME}/", device=device, weights_only=True)

config = {
    "d_model": 128,
    "n_heads": 4,
    "mlp_dim_multiplier": 4,
    "vocab_size": module,
    "n_layers": 1,
    "constant_attn": False
}

model = build_model_from_config(Transformer, state_dict, config, device, 
                                substitutions=[('.in_proj_weight', '.in_proj.weight'), ('.in_proj_bias', '.in_proj.bias'), ('blocks.0.mlp.0.weight', 'blocks.0.mlp_linear_in.weight'), ('blocks.0.mlp.0.bias', 'blocks.0.mlp_linear_in.bias'), ('blocks.0.mlp.2.weight', 'blocks.0.mlp_linear_out.weight'), ('blocks.0.mlp.2.bias', 'blocks.0.mlp_linear_out.bias')], 
                                strict=True).to(device)

# Training

training_config = (lambda model: {
    "criterion": { "class": CrossEntropyLoss, "args": {} },
    "optimizer": {
        "class": AdamW,
        "args": {
            "lr": 0.001,
            "params": model.parameters(),
            "weight_decay": 1.0
        }
    },
    "model_loss": None,
    "epochs": 10000,
    "make_labels_one_hot": False
}).__code__

choice = input(f"wish to save as '{DIR_NAME}'? y for yes, r for rename, default no: ").strip().lower()

if choice == "y":
    save(model, f"{sys.path[0]}/data/{DIR_NAME}/", config, training_config, stats={"loss_train": stats["loss_train"], "acc_train": stats["acc_train"], "loss_val": stats["loss_val"], "acc_val": stats["acc_val"], "norm": stats["norm"], "grad_norm": stats["grad_norm"]})
elif choice == 'r':
    DIR_NAME = input(f"input the path, relative to the file location: ").strip().lower()

    if DIR_NAME != "":
        save(model, f"{sys.path[0]}/data/{DIR_NAME}/", config, training_config, stats={"loss_train": stats["loss_train"], "acc_train": stats["acc_train"], "loss_val": stats["loss_val"], "acc_val": stats["acc_val"], "norm": stats["norm"], "grad_norm": stats["grad_norm"]})
    else:
        print("Empty Path provided: Not saving")
else:
    print("Not saved")