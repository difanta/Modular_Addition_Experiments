import json
import sys
from typing import Callable, Tuple
import torch
from lib.utility import get_best_accelerator, get_canonical_basis, get_ln_dft_basis
from experiments.clock_transfomer.model import Transformer, remap_and_load_state_dict
from lib.visualization import visualize_2D_matrix
import matplotlib.pyplot as plt
from lib.utility import get_dft_basis, get_dht_basis

def match_lowrank_disordered_basis_with_known_ordered_one(known, lowrank, name=None):
    Q_k, _ = torch.linalg.qr(known, mode='reduced')
    Q_l, _ = torch.linalg.qr(lowrank, mode='reduced')

    rows_energy = torch.linalg.vector_norm(Q_k.mH @ Q_l, dim=1, ord=2) ** 2
    ordered_indices = torch.argsort(rows_energy, descending=True)

    k = lowrank.size(1)
    if name is not None:
        print(f"\n{name} basis top-{k} matched components index and energy: \n\t", ordered_indices[:k], rows_energy[ordered_indices[:k]])
    return known[:, ordered_indices[:k]]

def calc_fraction_variance_explained(S, k):
    return torch.sum((S[:k]**2) / torch.sum(S**2)).item()

def k_from_energy_ratio(S, min_fraction_energy_explained=0.95):
    N = S.size(0)
    cumulated_energy = torch.tensor(0.0, device=S.device, dtype=S.dtype)
    total_energy = torch.sum(S**2)

    for i in range(N):
        cumulated_energy += (S[i] ** 2) / total_energy
        if cumulated_energy >= min_fraction_energy_explained:
            return i+1, cumulated_energy.item()
    return N, cumulated_energy.item()

def effective_rank(S):
    probs = (S**2)/torch.sum(S**2)
    entropy = torch.distributions.Categorical(probs=probs).entropy()
    eff_rank = torch.exp(entropy)
    return torch.ceil(eff_rank).to(dtype=torch.long).item()

def print_singular_values(S, k, all=False):
    N = S.size(0)
    for i in range(N if all else min(k+1, N)):
        print(f"{i}: {S[i]:.4f}")
        if i==k-1:
            print("---")

def select_lowrank(U,S,Vh,k):
    return U[:, :k], S[:k], Vh[:k, :]

def calc_pk(left, right):
    k = float(min(left.size(1), right.size(1)))

    Q_l, _ = torch.linalg.qr(left, mode='reduced')
    Q_r, _ = torch.linalg.qr(right, mode='reduced')

    return ((torch.linalg.matrix_norm(Q_l.mH @ Q_r, ord='fro') ** 2) / k).item()

def lowrank_svd(matrix):
    U,S,Vh = torch.linalg.svd(matrix)
    k = effective_rank(S)

    U_k,S_k,Vh_k = select_lowrank(U,S,Vh,k)
    return U_k, S_k, Vh_k, k, calc_fraction_variance_explained(S, k)

def match_and_calc_PK(U,V, name, bases: list[Tuple[Callable[[int, str, torch.dtype], torch.Tensor], str, torch.dtype, bool]]):
    for lowrank_basis, lowrank_name in [(U, "U"), (V.mH, "Vh")]:
        for basis_builder, basis_name, dtype, show in bases:
            basis = basis_builder(lowrank_basis.size(0), lowrank_basis.device, dtype)
            matched = match_lowrank_disordered_basis_with_known_ordered_one(basis, lowrank_basis.to(dtype=basis.dtype))#, name=basis_name)
            pk = calc_pk(matched, lowrank_basis.to(dtype=basis.dtype))
            print(f"PK: {basis_name} basis, {lowrank_name} of {name}: {pk}")

            rand_matrix_lowerbound = lowrank_basis.size(1)/lowrank_basis.size(0)
            adjusted_pk = (pk-rand_matrix_lowerbound)/(1.0-rand_matrix_lowerbound)
            print(f"adjusted pk in range [max=1.0, min=PK({lowrank_name}, rand({lowrank_basis.size(0)}))={rand_matrix_lowerbound:.2f}]: {adjusted_pk}")

            if show:
                visualize_2D_matrix(lowrank_basis.cpu().numpy(), f"{lowrank_name} of {name}")
                visualize_2D_matrix(matched.cpu().numpy(), f"{basis_name} matched with {lowrank_name} of {name}")
            print("\n")

device = get_best_accelerator()
print(device)

module = 113

# Model Load saved

model = Transformer(d_model=128, n_heads=4, mlp_dim_multiplier=4, vocab_size=module, n_layers=1, constant_attn=False).to(device)

PATH = sys.path[0] + "/data/multiplication_mlp_stack_mult_mse"

remap_and_load_state_dict(model, PATH+".pt", device, weights_only=True, strict=True)
model.eval()

results = None
with open(PATH+".json", 'r') as f:
    results = json.load(f)

W_E = model.get_parameter("blocks.0.weight").data
W_U = model.get_parameter("blocks.2.weight").data
#print(W_E.shape, W_U.shape)
#attn_in_proj = model.blocks.get_submodule("0.mha").in_proj.weight.data # type: ignore
#q, k, v = attn_in_proj[:128], attn_in_proj[128:256], attn_in_proj[256:384] # type: ignore

#attn_out_proj = model.blocks.get_submodule("0.mha").out_proj.weight.data # type: ignore

U_we,S_we,Vh_we,k_we, fract_we = lowrank_svd(W_E)
#U_q,S_q,Vh_q,k_q, fract_q = lowrank_svd(q)
#U_k,S_k,Vh_k,k_k, fract_k = lowrank_svd(k)
#U_v,S_v,Vh_v,k_v, fract_v = lowrank_svd(v)
#U_o,S_o,Vh_o,k_o, fract_o = lowrank_svd(attn_out_proj)
U_wu,S_wu,Vh_wu,k_wu, fract_wu = lowrank_svd(W_U)

print("\nSingular values - matrix, effective rank k, fve, first k singular values:")
print("\nW_E", k_we, fract_we, S_we)
#print("\nQuery", k_q, fract_q, S_q)
#print("\nKey", k_k, fract_k, S_k)
#print("\nValue", k_v, fract_v, S_v)
#print("\nOut Proj", k_o, fract_o, S_o)
print("\nW_U", k_wu, fract_wu, S_wu)

print(torch.linalg.matrix_norm(get_ln_dft_basis(module).mH @ get_ln_dft_basis(module)).item())
print(torch.linalg.matrix_norm(get_dht_basis(module).mH @ get_dht_basis(module)).item())
print(torch.linalg.matrix_norm(get_dft_basis(module).mH @ get_dft_basis(module)).item())

print(get_ln_dft_basis(module).shape)
Q, _ = torch.linalg.qr(get_ln_dft_basis(module), mode='reduced')
print(torch.linalg.matrix_rank(Q))

match_and_calc_PK(U_we, Vh_we, "W_E", [(get_ln_dft_basis, "DLFT", torch.complex64, False), (get_dft_basis, "DFT", torch.complex64, False), (get_dht_basis, "DHT", torch.float, False), (get_canonical_basis, "Canonical", torch.float, False)])
match_and_calc_PK(U_wu, Vh_wu, "W_U", [(get_ln_dft_basis, "DLFT", torch.complex64, False), (get_dft_basis, "DFT", torch.complex64, False), (get_dht_basis, "DHT", torch.float, False), (get_canonical_basis, "Canonical", torch.float, False)])

# print("\nSimilarity: W_E, q", pk(U_we, Vh_q.mH))
# print("Similarity: W_E, k", pk(U_we, Vh_k.mH))
# print("Similarity: W_E, v", pk(U_we, Vh_v.mH))

# print("\nSimilarity: q, k", pk(Vh_q.mH, Vh_k.mH))
# print("Similarity: q, v", pk(Vh_q.mH, Vh_v.mH))
# print("Similarity: k, v", pk(Vh_k.mH, Vh_v.mH))

# print("\nSimilarity: W_E, o", pk(U_we, Vh_o.mH))
# print("Similarity: o, W_U", pk(U_o, Vh_wu.mH))
#print("Similarity: W_E, W_U input vs output", pk(Vh_we.mH, U_wu))
#print("Similarity: W_E, W_U output vs input", pk(U_we, Vh_wu.mH))

plt.show()