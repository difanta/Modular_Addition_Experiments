import math
from typing import Callable, Tuple
import torch
from lib.visualization import visualize_2D_matrix
from torch import Tensor

def match_and_calc_PK_vs_known(known: Tensor, lowrank: Tensor, S: Tensor, name: str | None = None):
    k = lowrank.size(1)

    rows_energy = (torch.linalg.vector_norm(known.mH @ lowrank @ torch.diag(S), dim=1, ord=2) ** 2)/(torch.linalg.vector_norm(S, ord=2) ** 2)
    ordered_indices = torch.argsort(rows_energy, descending=True)

    if name is not None:
        print(f"\n{name} basis top-{k} matched components index and energy: \n\t", ordered_indices[:k], rows_energy[ordered_indices[:k]])
    return known[:, ordered_indices[:k]], rows_energy[ordered_indices[:k]].sum().item()

def calc_fraction_variance_explained(S: Tensor, k: int) -> float:
    return torch.sum((S[:k]**2) / torch.sum(S**2)).item()

def k_from_energy_ratio(S: Tensor, min_fraction_energy_explained=0.95) -> int:
    N = S.size(0)
    cumulated_energy = torch.tensor(0.0, device=S.device, dtype=S.dtype)
    total_energy = torch.sum(S**2)

    for i in range(N):
        cumulated_energy += (S[i] ** 2) / total_energy
        if cumulated_energy >= min_fraction_energy_explained:
            return i+1
    return N

def effective_rank(S: Tensor) -> int:
    probs = (S**2)/torch.sum(S**2)
    entropy = torch.distributions.Categorical(probs=probs).entropy()
    eff_rank = torch.exp(entropy)
    return int(torch.ceil(eff_rank).to(dtype=torch.long).item())

def print_singular_values(S: Tensor, k: int, all=False):
    N = S.size(0)
    for i in range(N if all else min(k+1, N)):
        print(f"{i}: {S[i]:.4f}")
        if i==k-1:
            print("---")

def select_lowrank(U: Tensor, S: Tensor, Vh: Tensor, k: int) -> Tuple[Tensor, Tensor, Tensor]:
    return U[:, :k], S[:k], Vh[:k, :]

def calc_pk(left: Tensor, right: Tensor, S: Tensor) -> float:
    k = float(min(left.size(1), right.size(1)))
    return ((torch.linalg.matrix_norm(left.mH @ right @ torch.diag(S), ord='fro') ** 2) / (torch.linalg.vector_norm(S, ord=2) ** 2)).item()

def calc_pk_and_adjust_range(left: Tensor, right: Tensor, S: Tensor, mode='lowerbound') -> Tuple[float, float]:
    k = float(min(left.size(1), right.size(1)))
    N = right.size(1)
    pk = calc_pk(left, right, S)

    rand_matrix_lowerbound = 0.0
    if mode == 'lowerbound':
        rand_matrix_lowerbound = k/N
    elif mode == 'expected':
        rand_Q, _ = torch.linalg.qr(torch.randn((N,N), device=right.device, dtype=right.dtype))
        _, rand_matrix_lowerbound = match_and_calc_PK_vs_known(rand_Q, right, S) 
    else:
        raise Exception(f"Mode '{mode}' not implemented")

    if not math.isclose(rand_matrix_lowerbound, 1.0):
        return (pk-rand_matrix_lowerbound)/(1.0-rand_matrix_lowerbound), rand_matrix_lowerbound
    else:
        print(f"basis is full-size, if it is also full column rank the PK will always be 1.0")
        return pk, 0.0

def lowrank_svd(matrix: Tensor, use_effective_rank=True) -> Tuple[Tensor, Tensor, Tensor, float, float]:
    U,S,Vh = torch.linalg.svd(matrix)

    k: int = 0
    if use_effective_rank:
        k = effective_rank(S)
    else:
        k = k_from_energy_ratio(S, 0.95)

    U_k,S_k,Vh_k = select_lowrank(U,S,Vh,k)
    return U_k, S_k, Vh_k, k, calc_fraction_variance_explained(S, k)

def match_and_calc_PK(U: Tensor, V: Tensor, S: Tensor, name, bases: list[Tuple[Callable[[int, str | torch.device, torch.dtype], Tensor], str, torch.dtype, bool]]):
    for lowrank_basis, lowrank_name in [(U, "U"), (V.mH, "Vh")]:
        for basis_builder, basis_name, dtype, show in bases:
            basis = basis_builder(lowrank_basis.size(0), lowrank_basis.device, dtype)
            matched, pk = match_and_calc_PK_vs_known(basis, lowrank_basis.to(dtype=basis.dtype), S.to(dtype=basis.dtype))#, name=basis_name)
            print(f"PK: {basis_name} basis, {lowrank_name} of {name}: {pk}")

            adjusted_pk, rand_matrix_lowerbound = calc_pk_and_adjust_range(matched, lowrank_basis.to(dtype=matched.dtype), S.to(dtype=matched.dtype), mode='lowerbound')
            print(f"adjusted pk in range [max=1.0, min=PK({lowrank_name}, rand({lowrank_basis.size(0)}))={rand_matrix_lowerbound:.2f}]: {adjusted_pk}")                

            if show:
                visualize_2D_matrix(lowrank_basis.cpu().numpy(), f"{lowrank_name} of {name}")
                visualize_2D_matrix(matched.cpu().numpy(), f"{basis_name} matched with {lowrank_name} of {name}")
            print("\n")