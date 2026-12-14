import json
import math
import sys
import torch
from lib.svd_and_pk import calc_pk, lowrank_svd, match_and_calc_PK, match_and_calc_PK_vs_known
from lib.utility import get_best_accelerator, get_canonical_basis, get_ln_dht_mixed_dht_basis
import matplotlib.pyplot as plt
from lib.utility import get_dft_basis, get_dht_basis, get_ln_dht_basis
from experiments.multi_activation.model import MultipleActivationMLP
from lib.visualization import visualize_2D_matrix
from lib.utility import load, build_model_from_config

torch.set_printoptions(precision=2, sci_mode=False)

device = get_best_accelerator()
print(device)

module = 113

# Model Load saved

DIR_NAME = "ij_multi-mlp_softmax"

state_dict, config, stats, training_config = load(path=f"{sys.path[0]}/data/{DIR_NAME}/", device=device, weights_only=True)
model = build_model_from_config(MultipleActivationMLP, state_dict, config, device, substitutions=[], strict=True)

model.eval()

print(f"Validation accuracy: {stats["acc_val"][-1]:.2f}%")

print(config)
activations = config["activations"]
num_tokens = config["num_tokens"]

projection_weights = [proj.weight.detach() for proj in model.projections] # type: ignore
activation_scores = [torch.nn.functional.softmax(model.activation_weights[idx].detach(), dim=-1) for idx in range(len(projection_weights))]

for idx, projection_weight in enumerate(projection_weights):
    print(f"Projection {idx}")
    per_activation_size = int(projection_weight.size(0) / len(activations)) # type: ignore
    per_activation_projection_weight = projection_weight.reshape(len(activations), per_activation_size, projection_weight.size(1)) # type: ignore
    per_activation_per_token_projection_weight = projection_weight.reshape(len(activations), per_activation_size, num_tokens, -1) # type: ignore

    act_scores = activation_scores[idx]

    #print(f"Activation scores: {act_scores}")
    print(f"Activation scores mean: {act_scores.mean(dim=0)}")
    print(f"Activation scores std dev: {act_scores.std(dim=0)}")
    print(f"Activation scores: {act_scores}")
    #print(f"Activation entropy: {torch.distributions.Categorical(probs=act_scores).entropy()}")

    activations_n_winning = [0 for _ in activations]
    for idx in torch.argmax(act_scores, dim=-1):
        activations_n_winning[idx] += 1
    print(f"Winning Activation #: {[(activations[idx], activations_n_winning[idx]) for idx in range(len(activations))]}")

    for act_idx in range(len(activations)):
        act_name = activations[act_idx]
        print(f"Activation {act_idx}: {act_name}")
        for tok_idx in range(num_tokens):
            weight = per_activation_per_token_projection_weight[act_idx, :, tok_idx]

            U,S,Vh,k,fve = lowrank_svd(weight, use_effective_rank=False)
            print(f"\nSingular values for {act_name} token {tok_idx+1}: \nrank k: {k} ({weight.size(0)}x{weight.size(1)}); fve: {fve}; first k singular values: {S}")

            match_and_calc_PK(U, Vh, S, f"{act_name} token {tok_idx+1}", [(get_ln_dht_basis, "LNDHT", torch.float64, True), (get_dht_basis, "DHT", torch.float, False), (get_canonical_basis, "Canonical", torch.float, False)])

output_proj_weight = model.output_projection.weight.detach()
print(f"Output Projection")
U,S,Vh,k,fve = lowrank_svd(output_proj_weight)
print(f"\nSingular values for output proj: \neffective rank k: {k} ({output_proj_weight.size(0)}x{output_proj_weight.size(1)}); fve: {fve}; first k singular values: {S}")
match_and_calc_PK(U, Vh, S, "output proj", [(get_ln_dht_basis, "LNDHT", torch.float64, True), (get_dht_basis, "DHT", torch.float, False), (get_canonical_basis, "Canonical", torch.float, False)])

#print(torch.linalg.matrix_norm(get_ln_dht_basis(module).mH @ get_ln_dht_basis(module), ord='fro').item() / math.sqrt(module))
#print(torch.linalg.matrix_norm(get_ln_dht_mixed_dht_basis(module).mH @ get_ln_dht_mixed_dht_basis(module), ord='fro').item() / math.sqrt(module))

plt.show()