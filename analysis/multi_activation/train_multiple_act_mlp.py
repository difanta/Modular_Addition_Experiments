import sys

from lib.dataset import CustomDataset, createBinaryModularData, createBinaryModularData, randomSplit, CustomBinaryDataset
import torch
from torch.utils.data import DataLoader
from torchinfo import summary
from torch.nn import MSELoss, CrossEntropyLoss
from torch.optim import AdamW
from lib.train import train, cross_entropy_high_precision
from lib.utility import get_best_accelerator
import json
from analysis.multi_activation.model import MultipleActivationMLP

device = get_best_accelerator()
print(device)

module = 113

# Dataset

data = createBinaryModularData(module, lambda i,j: i+j)
alpha = 0.3
train_dataset, val_dataset, test_dataset = (CustomDataset(data, indices) for indices in randomSplit(data.size(0), fractions=(alpha, 1-alpha, 0.0), device=data.device))

train_loader = DataLoader(train_dataset, batch_size=len(train_dataset), shuffle=True, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=len(val_dataset), shuffle=False, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=len(test_dataset)+1, shuffle=False, pin_memory=True)

# Model

model = MultipleActivationMLP(num_tokens=2, sizes=[113, 113, 113], activations=["quadratic"]).to(device)

inputs, label = next(iter(train_loader))
inputs, label = [inpt.to(device) for inpt in inputs], label.to(device)
model(inputs)
summary(model, input_data=[inputs])

# Training

criterion = MSELoss()
optimizer = AdamW(lr=0.001, params=model.parameters(), weight_decay=1.0)
epochs = 20000

loss_train, loss_val, acc_train, acc_val, norm, grad_norm = train(model=model, optimizer=optimizer, criterion=criterion, dataloader_train=train_loader, dataloader_val=val_loader, epochs=epochs, device=device, output_stats_every=1, make_labels_onehot=True)

PATH = "/data/mlp_multi_mse"
choice = input(f"wish to save to '{PATH}'? y for yes, r for rename, default no: ").strip().lower()
PATH = sys.path[0] + PATH

if choice == "y":
    torch.save(model.state_dict(), PATH+".pt")

    with open(PATH+".json", 'w') as f:
        json.dump({"loss_train": loss_train, "acc_train": acc_train, "loss_val": loss_val, "acc_val": acc_val, "norm": norm, "grad_norm": grad_norm}, f, indent=4)

    print(f"Saved to {PATH+".pt"} and {PATH+".json"}")
elif choice == 'r':
    PATH = input(f"input the path: ").strip().lower()
    PATH = sys.path[0] + PATH

    if PATH != "":
        torch.save(model.state_dict(), PATH+".pt")
        with open(PATH+".json", 'w') as f:
            json.dump({"loss_train": loss_train, "acc_train": acc_train, "loss_val": loss_val, "acc_val": acc_val, "norm": norm, "grad_norm": grad_norm}, f, indent=4)
        print(f"Saved to {PATH+".pt"} and {PATH+".json"}")
    else:
        print("Empty Path provided: Not saving")
else:
    print("Not saved")