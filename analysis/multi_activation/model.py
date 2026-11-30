import torch
from torch.nn import Module, Linear
from torch.nn.functional import one_hot
from lib.activations import resolve_activation_name

class MultipleActivationMLP(Module):
    def __init__(self, num_tokens: int, sizes: list[int], activations: list[str]):
        super().__init__()
        self.activations = [resolve_activation_name(act) for act in activations]
        self.num_activations = len(activations)
        self.num_tokens = num_tokens
        self.input_size = sizes[0]
        self.output_size = sizes[-1]

        self.projection_input_sizes = [size * self.num_tokens for size in sizes[:-2]]
        self.projection_output_sizes = [size * self.num_tokens * self.num_activations for size in sizes[1:-1]]

        self.projections = torch.nn.ModuleList([Linear(self.projection_input_sizes[idx-1], size) for idx, size in enumerate(self.projection_output_sizes)])
        
        self.activation_weights = torch.nn.ParameterList([torch.nn.Parameter(torch.randn((size, self.num_activations))) for size in self.projection_input_sizes])

        # one bias per neuron, maybe consider adding also a bias per activation (1, num_activations)
        self.activation_biases = torch.nn.ParameterList([torch.nn.Parameter(torch.randn((size, 1))) for size in self.projection_input_sizes])

        self.output_projection = Linear(int(self.projection_output_sizes[-1] / self.num_activations), self.output_size)

    def forward(self, tokens: list[torch.Tensor]):
        x = torch.cat([one_hot(token, num_classes=self.input_size).to(dtype=torch.float) for token in tokens], dim=-1)
        B, _ = x.shape

        for idx, projection in enumerate(self.projections):
            x = projection(x)
            x = x.reshape(B, self.num_activations, -1)

            activation_weight = self.activation_weights[idx]
            activation_bias = self.activation_biases[idx]
            scores = torch.nn.functional.softmax(activation_weight + activation_bias, dim=-1)

            size = int(self.projection_output_sizes[idx] / self.num_activations)
            output = torch.empty((B, self.num_activations, size), device=x.device)

            for idx, activation in enumerate(self.activations):
                output[:, idx] = activation(x[:, idx])

            x = (scores.T * output).sum(dim=1)

        return self.output_projection(x)