import torch
from torch.optim import AdamW

class AdamWWithL1(AdamW):
    def __init__(self, params, l1_decay=0.0, **kwargs):
        super().__init__(params, **kwargs)
        for g in self.param_groups:
            g.setdefault("l1_decay", l1_decay)

    @torch.no_grad()
    def step(self, *args, **kwargs):
        # normal AdamW step
        loss = super().step(*args, **kwargs)

        # decoupled L1 decay: w <- w - lr * l1_decay * sign(w)
        for group in self.param_groups:
            l1 = group["l1_decay"]
            if l1 == 0.0:
                continue
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                p.mul_(1.0)
                p.add_(p.sign(), alpha=-lr * l1)
        return loss