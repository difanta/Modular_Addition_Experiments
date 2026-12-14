import json
import torch
from lib.svd_and_pk import lowrank_svd, match_and_calc_PK
from lib.utility import build_model_from_config, get_best_accelerator, get_canonical_basis, get_ln_dht_basis, load
from lib.visualization import visualize_2D_matrix
import matplotlib.pyplot as plt
from lib.utility import get_dft_basis, get_dht_basis
from model import MLP
import sys

device = get_best_accelerator()
print(device)

module = 113

# Model Load saved

DIR_NAME = "multiplication_stack_mult"

state_dict, config, stats, training_config = load(path=f"{sys.path[0]}/data/{DIR_NAME}/", device=device, weights_only=True)
model = build_model_from_config(MLP, state_dict, config, device, substitutions=[], strict=True)

model.eval()

W_E = model.get_parameter("blocks.0.weight").data
W_U = model.get_parameter("blocks.2.weight").data

if config["input_mode"] == "cat":
    assert 2*module == W_E.size(1)
    W_E1, W_E2 = W_E[:, 0:module], W_E[:, module:2*module]
    print(W_E.shape, W_E1.shape, W_E2.shape)
    U_we1,S_we1,Vh_we1,k_we1, fract_we1 = lowrank_svd(W_E1)
    U_we2,S_we2,Vh_we2,k_we2, fract_we2 = lowrank_svd(W_E2)
    U_wu,S_wu,Vh_wu,k_wu, fract_wu = lowrank_svd(W_U)

    print("\nSingular values - matrix, effective rank k, fve, first k singular values:")
    print("\nW_E token 1", k_we1, fract_we1, S_we1)
    print("\nW_E token 2", k_we2, fract_we2, S_we2)
    print("\nW_U", k_wu, fract_wu, S_wu)

    match_and_calc_PK(U_we1, Vh_we1, S_we1, "W_E token 1", [(get_ln_dht_basis, "DLHT", torch.complex64, False), (get_dft_basis, "DFT", torch.complex64, False), (get_dht_basis, "DHT", torch.float, False), (get_canonical_basis, "Canonical", torch.float, False)])
    match_and_calc_PK(U_we2, Vh_we2, S_we2, "W_E token 2", [(get_ln_dht_basis, "DLHT", torch.complex64, False), (get_dft_basis, "DFT", torch.complex64, False), (get_dht_basis, "DHT", torch.float, False), (get_canonical_basis, "Canonical", torch.float, False)])
    match_and_calc_PK(U_wu, Vh_wu, S_wu, "W_U", [(get_ln_dht_basis, "DLHT", torch.complex64, False), (get_dft_basis, "DFT", torch.complex64, False), (get_dht_basis, "DHT", torch.float, False), (get_canonical_basis, "Canonical", torch.float, False)])
else:
    U_we,S_we,Vh_we,k_we, fract_we = lowrank_svd(W_E)
    U_wu,S_wu,Vh_wu,k_wu, fract_wu = lowrank_svd(W_U)

    print("\nSingular values - matrix, effective rank k, fve, first k singular values:")
    print("\nW_E", k_we, fract_we, S_we)
    print("\nW_U", k_wu, fract_wu, S_wu)

    match_and_calc_PK(U_we, Vh_we, S_we, "W_E", [(get_ln_dht_basis, "DLHT", torch.complex64, False), (get_dft_basis, "DFT", torch.complex64, False), (get_dht_basis, "DHT", torch.float, False), (get_canonical_basis, "Canonical", torch.float, False)])
    match_and_calc_PK(U_wu, Vh_wu, S_wu, "W_U", [(get_ln_dht_basis, "DLHT", torch.complex64, False), (get_dft_basis, "DFT", torch.complex64, False), (get_dht_basis, "DHT", torch.float, False), (get_canonical_basis, "Canonical", torch.float, False)])

plt.show()