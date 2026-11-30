import json
import sys
import torch
from lib.svd_and_pk import lowrank_svd, match_and_calc_PK
from lib.utility import get_best_accelerator, get_canonical_basis
import matplotlib.pyplot as plt
from lib.utility import get_dft_basis, get_dht_basis
from analysis.multi_activation.model import MultipleActivationMLP

device = get_best_accelerator()
print(device)

module = 113

# Model Load saved

activations = ["quadratic"]
model = MultipleActivationMLP(num_tokens=2, sizes=[113, 113, 113], activations=activations).to(device)

PATH = sys.path[0] + "/data/multi_activation/mlp_multiplication_only_mse"
model.load_state_dict(torch.load(PATH, weights_only=True, map_location=torch.device(device)), strict=True)

model.eval()

results = None
with open(PATH+".json", 'r') as f:
    results = json.load(f)

projection_weights = [proj.weight for proj in model.projections]
activation_scores = [torch.nn.functional.softmax(model.activation_weights[idx] + model.activation_biases[idx], dim=-1) for idx in range(len(projection_weights))]

for idx, projection_weight in enumerate(projection_weights):
    print(f"Projection {idx}")
    per_activation_size = int(projection_weight.size(1) / len(activations)) # type: ignore
    per_activation_projection_weight = projection_weight.reshape(len(activations), -1, projection_weight.size(1)) # type: ignore

    act_scores = activation_scores[idx]

    #print(f"Activation scores: {act_scores}")
    print(f"Activation scores mean: {act_scores.mean(dim=0)}")
    print(f"Activation scores std dev: {act_scores.std(dim=0)}")
    #print(f"Activation entropy: {torch.distributions.Categorical(probs=act_scores).entropy()}")

    for act_idx in range(len(activations)):
        weight = per_activation_projection_weight[idx]
        act_name = activations[act_idx]
        print(f"Activation {act_idx}: {act_name}")

        U,S,Vh,k,fve = lowrank_svd(weight)
        print(f"\nSingular values for {act_name}: \neffective rank k: {k} ({weight.size(0)}x{weight.size(1)}); fve: {fve}; first k singular values: {S}")

        match_and_calc_PK(U, Vh, act_name, [(get_dft_basis, "DFT", torch.complex64, False), (get_dht_basis, "DHT", torch.float, False), (get_canonical_basis, "Canonical", torch.float, False)])

output_proj_weight = model.output_projection.weight
print(f"Output Projection")
U,S,Vh,k,fve = lowrank_svd(output_proj_weight)
print(f"\nSingular values for output proj: \neffective rank k: {k} ({output_proj_weight.size(0)}x{output_proj_weight.size(1)}); fve: {fve}; first k singular values: {S}")
match_and_calc_PK(U, Vh, "output proj", [(get_dft_basis, "DFT", torch.complex64, False), (get_dht_basis, "DHT", torch.float, False), (get_canonical_basis, "Canonical", torch.float, False)])

plt.show()