import marshal
import sys

from lib.dataset import CustomDataset, createBinaryModularData, createBinaryModularData, randomSplit, CustomDataset
import torch
from torch.utils.data import DataLoader
from torchinfo import summary
from torch.nn import MSELoss
from torch.optim import AdamW
from lib.optimizer import AdamWWithL1
from lib.train import train
from lib.utility import build_training_from_config, get_best_accelerator, save, load, build_model_from_config
from experiments.multi_activation.model import MultipleActivationMLP

def row_entropy_loss(logits, scores):
    logp  = torch.nn.functional.log_softmax(logits, dim=-1)
    p     = scores
    H     = -(p * logp).sum(dim=-1) # over the activation dimension
    return H.mean() # over the neuron and batch dimensions

def activation_weights_loss(factor):
    return lambda model: factor*sum([row_entropy_loss(logits, scores) for logits, scores in model.scores])

device = get_best_accelerator()
print(device)

module = 113

# Dataset

data = createBinaryModularData(module, lambda i,j: i*j)
alpha = 0.4
train_dataset, val_dataset, test_dataset = (CustomDataset(data, indices) for indices in randomSplit(data.size(0), fractions=(alpha, 1-alpha, 0.0), device=data.device))

train_loader = DataLoader(train_dataset, batch_size=len(train_dataset), shuffle=True, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=len(val_dataset), shuffle=False, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=len(test_dataset)+1, shuffle=False, pin_memory=True)

# Model

DIR_NAME = "multiplication_multi-mlp_softmax"
#state_dict, config, stats, training_config = load(path=f"{sys.path[0]}/data/{DIR_NAME}/", weights_only=True, device=device)

config = {
  "num_tokens": 2,
  "sizes": [113, 113, 113],
  "activations": ["relu", "quadratic", "tanh", "identity"]
}

model = build_model_from_config(MultipleActivationMLP, None, config, device, substitutions=[], strict=True)

inputs, label = next(iter(train_loader))
inputs, label = [inpt.to(device) for inpt in inputs], label.to(device)
model(inputs)
summary(model, input_data=[inputs])

# Training

def param_groups_builder(model, weight_decay):
    l2 = [param for name, param in model.named_parameters() if not name.__contains__("activation_weights")]
    entropy = [param for name, param in model.named_parameters() if name.__contains__("activation_weights")]

    return [{ "params": l2, "weight_decay": weight_decay }, { "params": entropy, "weight_decay": 0.0 }]

training_config = {
    "criterion": { "func": (lambda: MSELoss).__code__, "args": {} },
    "optimizer": {
        "func": (lambda: AdamW).__code__,
        "args": {
            "lr": 0.001,
            "param_groups_builder": { "func": param_groups_builder.__code__, "args": { "weight_decay": 1.0} }
        }
    },
    "model_loss": { "func": activation_weights_loss.__code__, "args": { "factor": 1e-3 } },
    "epochs": 20000,
    "make_labels_one_hot": True
}

criterion, optimizer, model_loss, epochs, make_labels_one_hot = build_training_from_config(training_config, model, globals())

loss_train, loss_val, acc_train, acc_val, norm, grad_norm = train(model=model, optimizer=optimizer, criterion=criterion, dataloader_train=train_loader, dataloader_val=val_loader, epochs=epochs, device=device, output_stats_every=1, make_labels_one_hot=make_labels_one_hot, model_loss=model_loss)

choice = input(f"wish to save as '{DIR_NAME}'? y for yes, r for rename, default no: ").strip().lower()

if choice == "y":
    save(model, f"{sys.path[0]}/data/{DIR_NAME}/", config, training_config, stats={"loss_train": loss_train, "acc_train": acc_train, "loss_val": loss_val, "acc_val": acc_val, "norm": norm, "grad_norm": grad_norm})
elif choice == 'r':
    DIR_NAME = input(f"input the path, relative to the file location: ").strip().lower()

    if DIR_NAME != "":
        save(model, f"{sys.path[0]}/data/{DIR_NAME}/", config, training_config, stats={"loss_train": loss_train, "acc_train": acc_train, "loss_val": loss_val, "acc_val": acc_val, "norm": norm, "grad_norm": grad_norm})
    else:
        print("Empty Path provided: Not saving")
else:
    print("Not saved")