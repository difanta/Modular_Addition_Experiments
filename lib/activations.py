from torch.nn import Module
import torch
from torch.nn.modules import Identity, ReLU, Sigmoid, Tanh

class Quadratic(Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x ** 2

class ThirdPow(Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x ** 3

class Quartic(Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x ** 4

class Multiplication(Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        assert len(x.shape) >= 3, "for the multiplication non-linearity there must exist a token dimension as the second one (B, T, ...)"
        return x[:, 0] * x[:, 1]

class Addition(Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        assert len(x.shape) >= 3, "for the addition non-linearity there must exist a token dimension as the second one (B, T, ...)"
        return x[:, 0] + x[:, 1]

def resolve_activation_name(s: str) -> Module:
    if s=="relu":
        return ReLU()
    elif s=="sigmoid":
        return Sigmoid()
    elif s=="tanh":
        return Tanh()
    elif s=="quadratic":
        return Quadratic()
    elif s=="third-pow":
        return Quadratic()
    elif s=="quartic":
        return Quadratic()
    elif s=="multiplication":
        return Multiplication()
    elif s=="addition":
        return Multiplication()
    elif s=="identity":
        return Identity()
    else:
        raise Exception(f"activation '{s}' not currently supported")