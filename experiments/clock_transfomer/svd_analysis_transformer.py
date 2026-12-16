import json
import sys
from typing import Callable, Tuple
import torch
from lib.svd_and_pk import calc_pk_and_adjust_range, lowrank_svd, match_and_calc_PK
from lib.utility import build_model_from_config, get_best_accelerator, get_canonical_basis, get_ln_dht_basis, load
from experiments.clock_transfomer.model import Transformer, remap_and_load_state_dict
from lib.visualization import visualize_2D_matrix
import matplotlib.pyplot as plt
from lib.utility import get_dft_basis, get_dht_basis

device = get_best_accelerator()
print(device)

module = 113

# Model Load saved

DIR_NAME = "i+j_transformer"

state_dict, config, stats, training_config = load(path=f"{sys.path[0]}/data/{DIR_NAME}/", device=device, weights_only=True)
model = build_model_from_config(Transformer, state_dict, config, device, substitutions=[], strict=True)

model.eval()

W_E = model.get_parameter("embedding.weight").data.T
W_U = model.get_parameter("unembed.weight").data
attn_in_proj = model.blocks.get_parameter("0.mha.in_proj.weight").data
q, k, v = attn_in_proj[:128], attn_in_proj[128:256], attn_in_proj[256:384]
attn_out_proj = model.blocks.get_parameter("0.mha.out_proj.weight").data

U_we,S_we,Vh_we,k_we, fract_we = lowrank_svd(W_E)
U_q,S_q,Vh_q,k_q, fract_q = lowrank_svd(q)
U_k,S_k,Vh_k,k_k, fract_k = lowrank_svd(k)
U_v,S_v,Vh_v,k_v, fract_v = lowrank_svd(v)
U_o,S_o,Vh_o,k_o, fract_o = lowrank_svd(attn_out_proj)
U_wu,S_wu,Vh_wu,k_wu, fract_wu = lowrank_svd(W_U)

print("\nSingular values - matrix, effective rank k, fve, first k singular values:")
print("\nW_E", k_we, fract_we, S_we)
print("\nQuery", k_q, fract_q, S_q)
print("\nKey", k_k, fract_k, S_k)
print("\nValue", k_v, fract_v, S_v)
print("\nOut Proj", k_o, fract_o, S_o)
print("\nW_U", k_wu, fract_wu, S_wu)

match_and_calc_PK(U_we, Vh_we, S_we, "W_E", [(get_ln_dht_basis, "DLHT", torch.float64, False), (get_dft_basis, "DFT", torch.complex64, False), (get_dht_basis, "DHT", torch.float, False), (get_canonical_basis, "Canonical", torch.float, False)])
match_and_calc_PK(U_wu, Vh_wu, S_wu, "W_U", [(get_ln_dht_basis, "DLHT", torch.float64, False), (get_dft_basis, "DFT", torch.complex64, False), (get_dht_basis, "DHT", torch.float, False), (get_canonical_basis, "Canonical", torch.float, False)])

print("\nPK(W_E, q) ->", calc_pk_and_adjust_range(U_we, Vh_q.mH, S_q))
print("PK(W_E, k) ->", calc_pk_and_adjust_range(U_we, Vh_k.mH, S_k))
print("PK(W_E, v) ->", calc_pk_and_adjust_range(U_we, Vh_v.mH, S_v))

print("\nPK(q, k) ->", calc_pk_and_adjust_range(Vh_q.mH, Vh_k.mH, S_k))
print("PK(q, v) ->", calc_pk_and_adjust_range(Vh_q.mH, Vh_v.mH, S_v))
print("PK(k, v) ->", calc_pk_and_adjust_range(Vh_k.mH, Vh_v.mH, S_v))

print("\nPK(W_E, o) ->", calc_pk_and_adjust_range(U_we, Vh_o.mH, S_o))
print("PK(o, W_U) ->", calc_pk_and_adjust_range(U_o, Vh_wu.mH, S_wu))
print("PK(W_E input, W_U output (token space) ->", calc_pk_and_adjust_range(Vh_we.mH, U_wu, S_wu))
print("PK(W_E output, W_U input) (model space) ->", calc_pk_and_adjust_range(U_we, Vh_wu.mH, S_wu))

plt.show()