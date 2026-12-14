import math
from typing import Callable, Tuple
import torch
from lib.visualization import visualize_2D_matrix

def match_and_calc_PK_vs_known(known, lowrank, S, name=None):
    #known, _ = torch.linalg.qr(known, mode='reduced')
    k = lowrank.size(1)

    rows_energy = (torch.linalg.vector_norm(known.mH @ lowrank @ torch.diag(S), dim=1, ord=2) ** 2)/(torch.linalg.vector_norm(S, ord=2) ** 2)
    ordered_indices = torch.argsort(rows_energy, descending=True)

    if name is not None:
        print(f"\n{name} basis top-{k} matched components index and energy: \n\t", ordered_indices[:k], rows_energy[ordered_indices[:k]])
    return known[:, ordered_indices[:k]], rows_energy[ordered_indices[:k]].sum().item()

def calc_fraction_variance_explained(S, k):
    return torch.sum((S[:k]**2) / torch.sum(S**2)).item()

def k_from_energy_ratio(S, min_fraction_energy_explained=0.95):
    N = S.size(0)
    cumulated_energy = torch.tensor(0.0, device=S.device, dtype=S.dtype)
    total_energy = torch.sum(S**2)

    for i in range(N):
        cumulated_energy += (S[i] ** 2) / total_energy
        if cumulated_energy >= min_fraction_energy_explained:
            return i+1
    return N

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

def calc_pk(left, right, S):
    k = float(min(left.size(1), right.size(1)))

    #left, _ = torch.linalg.qr(left, mode='reduced')

    return ((torch.linalg.matrix_norm(left.mH @ right @ torch.diag(S), ord='fro') ** 2) / (torch.linalg.vector_norm(S, ord=2) ** 2)).item()

def adjust_pk_range(pk, lowrank_basis, S, mode='lowerbound'):
    adjusted_pk, _ = adjust_pk_range_returns_lowerbound(pk, lowrank_basis, S, mode)
    return adjusted_pk

def adjust_pk_range_returns_lowerbound(pk, lowrank_basis, S, mode='lowerbound'):
    rand_matrix_lowerbound = 0.0
    if mode == 'lowerbound':
        rand_matrix_lowerbound = lowrank_basis.size(1)/lowrank_basis.size(0)
    elif mode == 'expected':
        rand_Q, _ = torch.linalg.qr(torch.randn((lowrank_basis.size(0),lowrank_basis.size(0)), device=lowrank_basis.device, dtype=lowrank_basis.dtype))
        _, rand_matrix_lowerbound = match_and_calc_PK_vs_known(rand_Q, lowrank_basis, S) 
    else:
        raise Exception(f"Mode '{mode}' not implemented")
    if not math.isclose(rand_matrix_lowerbound, 1.0):
        return (pk-rand_matrix_lowerbound)/(1.0-rand_matrix_lowerbound), rand_matrix_lowerbound
    else:
        print(f"basis is full-size, if it is also full column rank the PK will always be 1.0")
        return pk, 0.0

def lowrank_svd(matrix: torch.Tensor, use_effective_rank=True):
    U,S,Vh = torch.linalg.svd(matrix)

    k = 0
    if use_effective_rank:
        k = effective_rank(S)
    else:
        k = k_from_energy_ratio(S, 0.95)

    U_k,S_k,Vh_k = select_lowrank(U,S,Vh,k)
    return U_k, S_k, Vh_k, k, calc_fraction_variance_explained(S, k)

def match_and_calc_PK(U,V,S, name, bases: list[Tuple[Callable[[int, str, torch.dtype], torch.Tensor], str, torch.dtype, bool]]):
    for lowrank_basis, lowrank_name in [(U, "U"), (V.mH, "Vh")]:
        for basis_builder, basis_name, dtype, show in bases:
            basis = basis_builder(lowrank_basis.size(0), lowrank_basis.device, dtype)
            matched, pk = match_and_calc_PK_vs_known(basis, lowrank_basis.to(dtype=basis.dtype), S.to(dtype=basis.dtype))#, name=basis_name)
            print(f"PK: {basis_name} basis, {lowrank_name} of {name}: {pk}")

            adjusted_pk, rand_matrix_lowerbound = adjust_pk_range_returns_lowerbound(pk, lowrank_basis.to(dtype=basis.dtype), S.to(dtype=basis.dtype), mode='lowerbound')
            print(f"adjusted pk in range [max=1.0, min=PK({lowrank_name}, rand({lowrank_basis.size(0)}))={rand_matrix_lowerbound:.2f}]: {adjusted_pk}")                

            if show:
                visualize_2D_matrix(lowrank_basis.cpu().numpy(), f"{lowrank_name} of {name}")
                visualize_2D_matrix(matched.cpu().numpy(), f"{basis_name} matched with {lowrank_name} of {name}")
            print("\n")