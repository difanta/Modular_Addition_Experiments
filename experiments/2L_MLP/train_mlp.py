import sys

from lib.dataset import CustomDataset, createBinaryModularData, createBinaryModularData, randomSplit
import torch
from torch.utils.data import DataLoader
from torchinfo import summary
from torch.nn import MSELoss
from torch.optim import AdamW
from lib.train import train
from lib.utility import build_model_from_config, get_best_accelerator, new_build_training_from_config, save
import json
from model import MLP

device = get_best_accelerator()
print(device)

module = 113

# Dataset

data = createBinaryModularData(module, lambda i,j: i*j)
alpha = 0.3
train_dataset, val_dataset, test_dataset = (CustomDataset(data, indices) for indices in randomSplit(data.size(0), fractions=(alpha, 1-alpha, 0.0), device=data.device))

train_loader = DataLoader(train_dataset, batch_size=len(train_dataset), shuffle=True, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=len(val_dataset), shuffle=False, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=len(test_dataset)+1, shuffle=False, pin_memory=True)

# Model

DIR_NAME = "multiplication_stack_mult"

config = {
    "input_mode": "stack",
    "sizes": [113, 113, 113],
    "activations": ["multiplication", "identity"]
}

model = build_model_from_config(MLP, None, config, device, substitutions=[], strict=True)

inputs, label = next(iter(train_loader))
inputs, label = [inpt.to(device) for inpt in inputs], label.to(device)
model(inputs)
summary(model, input_data=[inputs])

# Training

training_config_func = (lambda model: {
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

training_config = new_build_training_from_config(training_config_func, model, globals())

loss_train, loss_val, acc_train, acc_val, norm, grad_norm = train(model=model, optimizer=training_config["optimizer"], criterion=training_config["criterion"], dataloader_train=train_loader, dataloader_val=val_loader, epochs=training_config["epochs"], device=device, output_stats_every=1, make_labels_one_hot=training_config["make_labels_one_hot"])

choice = input(f"wish to save as '{DIR_NAME}'? y for yes, r for rename, default no: ").strip().lower()

if choice == "y":
    save(model, f"{sys.path[0]}/data/{DIR_NAME}/", config, training_config_func, stats={"loss_train": loss_train, "acc_train": acc_train, "loss_val": loss_val, "acc_val": acc_val, "norm": norm, "grad_norm": grad_norm})
elif choice == 'r':
    DIR_NAME = input(f"input the name under which to save: ").strip().lower()

    if DIR_NAME != "":
        save(model, f"{sys.path[0]}/data/{DIR_NAME}/", config, training_config_func, stats={"loss_train": loss_train, "acc_train": acc_train, "loss_val": loss_val, "acc_val": acc_val, "norm": norm, "grad_norm": grad_norm})
    else:
        print("Empty name provided: Not saving")
else:
    print("Not saved")