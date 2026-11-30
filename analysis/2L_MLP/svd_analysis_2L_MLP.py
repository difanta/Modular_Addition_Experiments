import json
import math
from typing import Callable, Tuple
import torch
from torch.utils.data import DataLoader
from lib.dataset import CustomBinaryDataset, createBinaryModularData, randomSplit
from lib.svd_and_pk import lowrank_svd, match_and_calc_PK
from lib.utility import get_best_accelerator, get_canonical_basis, get_ln_dft_basis
from lib.visualization import visualize_2D_matrix
import matplotlib.pyplot as plt
from lib.utility import get_dft_basis, get_dht_basis
from model import MLP
import sys

device = get_best_accelerator()
print(device)

module = 113

# Model Load saved

model = MLP("stack", [113, 113, 113], ["multiplication", "identity"])

PATH = sys.path[0] + "/data/multiplication_mlp_stack_mult_mse"
model.load_state_dict(torch.load(PATH + '.pt', weights_only=True, map_location=torch.device(device)), strict=True)

model.eval()

results = None
with open(PATH+".json", 'r') as f:
    results = json.load(f)

W_E = model.get_parameter("blocks.0.weight").data
W_U = model.get_parameter("blocks.2.weight").data

U_we,S_we,Vh_we,k_we, fract_we = lowrank_svd(W_E)
U_wu,S_wu,Vh_wu,k_wu, fract_wu = lowrank_svd(W_U)

print("\nSingular values - matrix, effective rank k, fve, first k singular values:")
print("\nW_E", k_we, fract_we, S_we)
print("\nW_U", k_wu, fract_wu, S_wu)

match_and_calc_PK(U_we, Vh_we, "W_E", [(get_ln_dft_basis, "DLFT", torch.complex64, False), (get_dft_basis, "DFT", torch.complex64, False), (get_dht_basis, "DHT", torch.float, False), (get_canonical_basis, "Canonical", torch.float, False)])
match_and_calc_PK(U_wu, Vh_wu, "W_U", [(get_ln_dft_basis, "DLFT", torch.complex64, False), (get_dft_basis, "DFT", torch.complex64, False), (get_dht_basis, "DHT", torch.float, False), (get_canonical_basis, "Canonical", torch.float, False)])

plt.show()