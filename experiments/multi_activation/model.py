from typing import Any

import torch
from torch.nn import Module, Linear
from torch.nn.functional import one_hot
from lib.activations import resolve_activation_name

def gumbel_softmax(
    logits: torch.Tensor,
    tau: float = 1,
    hard: bool = False,
    dim: int = -1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

    gumbels = (
        -torch.empty_like(logits, memory_format=torch.legacy_contiguous_format)
        .exponential_()
        .log()
    )  # ~Gumbel(0,1)
    gumbels = (logits + gumbels) / tau  # ~Gumbel(logits,tau)
    y_soft = gumbels.softmax(dim)

    if hard:
        # Straight through.
        index = y_soft.max(dim, keepdim=True)[1]
        y_hard = torch.zeros_like(
            logits, memory_format=torch.legacy_contiguous_format
        ).scatter_(dim, index, 1.0)
        ret = y_hard - y_soft.detach() + y_soft
    else:
        # Reparameterization trick.
        ret = y_soft
    return ret, y_soft, gumbels

class MultipleActivationMLP(Module):
    def __init__(self, num_tokens: int, sizes: list[int], activations: list[str], gumbel_softmax: dict[str, Any] | None = None):
        super().__init__()

        assert len(sizes) >= 3, "sizes must contain at least [input, hidden, output]"

        self.activations = [resolve_activation_name(act) for act in activations]
        self.num_activations = len(activations)
        self.num_tokens = num_tokens
        self.input_size = sizes[0]
        self.output_size = sizes[-1]

        self.projection_input_sizes = [size * self.num_tokens for size in sizes[:-2]]
        self.projection_output_sizes = [size * self.num_tokens * self.num_activations for size in sizes[1:-1]]

        self.projections = torch.nn.ModuleList([Linear(self.projection_input_sizes[idx], size) for idx, size in enumerate(self.projection_output_sizes)])
        
        self.activation_weights = torch.nn.ParameterList([torch.nn.Parameter(torch.randn((size // self.num_activations, self.num_activations))) for size in self.projection_output_sizes])

        self.output_projection = Linear(int(self.projection_output_sizes[-1] / self.num_activations), self.output_size)

        self.gumbel_softmax = gumbel_softmax
        if gumbel_softmax is not None:
            self.softmax_args = {**gumbel_softmax, "tau": 1.0}
            self.softmax = gumbel_softmax

    def forward(self, tokens: list[torch.Tensor]):
        x = torch.cat([one_hot(token, num_classes=self.input_size).to(dtype=torch.float) for token in tokens], dim=-1)
        B, _ = x.shape

        self.scores: list[tuple[torch.Tensor, torch.Tensor]] = []

        for p_idx, projection in enumerate(self.projections):
            x = projection(x)
            x = x.reshape(B, self.num_activations, -1)

            scores = None
            soft_scores = None
            logits = None
            if self.gumbel_softmax is not None:
                scores, soft_scores, logits = gumbel_softmax(self.activation_weights[p_idx].unsqueeze(0).expand(B, -1, -1), dim=-1, **self.gumbel_softmax)
            else:
                logits = self.activation_weights[p_idx].unsqueeze(0).expand(B, -1, -1)
                scores = soft_scores = torch.nn.functional.softmax(self.activation_weights[p_idx], dim=-1).unsqueeze(0).expand(B, -1, -1)

            self.scores.append((logits, soft_scores))

            output = torch.stack([activation(x[:, a_idx]) for a_idx, activation in enumerate(self.activations)], dim=1)

            x = (scores.transpose(-2, -1) * output).sum(dim=1)

        return self.output_projection(x)