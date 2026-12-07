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
from model import MLP

device = get_best_accelerator()
print(device)

module = 113

# Model

DIR_NAME = "multiplication_stack_mult"

state_dict, config, stats, training_config = load(path=f"{sys.path[0]}/data/{DIR_NAME}/", device=device, weights_only=True)

model = build_model_from_config(MLP, state_dict, config, device, substitutions=[], strict=True).to(device)

# Training

training_config = (lambda model: {
    "criterion": { "class": MSELoss, "args": {} },
    "optimizer": {
        "class": AdamW,
        "args": {
            "lr": 0.001,
            "params": model.parameters(),
            "weight_decay": 1.0
        }
    },
    "model_loss": None,
    "epochs": 20000,
    "make_labels_one_hot": True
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