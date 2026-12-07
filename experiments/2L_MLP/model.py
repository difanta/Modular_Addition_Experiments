import torch
from torch.nn import Sequential, Linear, Module
from torch.nn.functional import one_hot

from lib.activations import resolve_activation_name

class MLP(Module):
    def __init__(self, input_mode: str, sizes: list[int], activations: list[str]):
        super().__init__()
        self.blocks = Sequential()
        self.input_mode = input_mode
        hidden_multiplier = 2 if input_mode == "cat" else 1

        self.input_size = sizes[0]
        assert len(sizes) == (len(activations)+1), f"activations should be 1 less than sizes. Currently: activations {len(activations)} and sizes {len(sizes)}"

        previous_size = 0
        for idx, size in enumerate(sizes):
            if idx > 0:
                next_size = hidden_multiplier*size if idx != len(sizes)-1 else size
                self.blocks.append(Linear(previous_size, next_size))
                self.blocks.append(resolve_activation_name(activations[idx-1]))
            previous_size = hidden_multiplier*size

    def forward(self, tokens: list[torch.Tensor]):
        a,b = tokens
        if self.input_mode == "stack":
            x = torch.stack([one_hot(a, self.input_size).to(dtype=torch.float),one_hot(b, self.input_size).to(dtype=torch.float)], dim=1)
        elif self.input_mode == "cat":
            x = torch.cat([one_hot(a, self.input_size).to(dtype=torch.float),one_hot(b, self.input_size).to(dtype=torch.float)], dim=-1)
        else:
            raise Exception(f"input_mode '{self.input_mode}' not supported")
        return self.blocks(x)