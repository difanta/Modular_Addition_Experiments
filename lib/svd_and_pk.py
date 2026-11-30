import math
from typing import Callable, Tuple
import torch
from lib.visualization import visualize_2D_matrix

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

def lowrank_svd(matrix: torch.Tensor):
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
            if not math.isclose(rand_matrix_lowerbound, 1.0):
                adjusted_pk = (pk-rand_matrix_lowerbound)/(1.0-rand_matrix_lowerbound)
                print(f"adjusted pk in range [max=1.0, min=PK({lowrank_name}, rand({lowrank_basis.size(0)}))={rand_matrix_lowerbound:.2f}]: {adjusted_pk}")
            else:
                print(f"{lowrank_name} is full-size, if it is also full column rank the PK will always be 1.0")

            if show:
                visualize_2D_matrix(lowrank_basis.cpu().numpy(), f"{lowrank_name} of {name}")
                visualize_2D_matrix(matched.cpu().numpy(), f"{basis_name} matched with {lowrank_name} of {name}")
            print("\n")