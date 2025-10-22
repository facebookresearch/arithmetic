import torch
from torch import nn
from torch.func import stack_module_state, vmap, functional_call
from torch.optim import SGD
import math
import copy

import time

torch.cuda.set_device("cuda:1")


class MLP(nn.Module):
    def __init__(self, d, dim):
        super().__init__()
        self.a = nn.Linear(d, dim, bias=False)
        self.ln = nn.LayerNorm(dim)
        self.b = nn.Linear(dim, dim, bias=False)
        self.ln1 = nn.LayerNorm(dim)
        self.c = nn.Linear(dim, 1, bias=False)

    def forward(self, x, y):
        x = self.a(x)
        x = self.ln(x)
        x = self.b(x)
        x = self.ln1(x)
        x = self.c(x)
        train_loss = nn.MSELoss()(x, y)
        return train_loss


dim = 1500
compile = False

print(f"With vmap and compile={compile}")
steps = 1010
B = 64
d = 256
parallel_models = 2
x = torch.rand((B, d)).cuda()
y = torch.rand((B, 1)).cuda()
models = [MLP(d, dim).cuda() for _ in range(parallel_models)]
print(f"Parameters per model: {sum([p.numel() for p in models[0].parameters() if p.requires_grad])}")

model_params, buffers = stack_module_state(models)
optim = SGD(model_params.values(), lr=1e-4)
base_model = copy.deepcopy(models[0])
base_model = base_model.to("meta")


def fmodel(model_params, buffers, x, y):
    return functional_call(base_model, (model_params, buffers), (x, y))


for j in range(steps):
    with torch.amp.autocast("cuda", enabled=True):
        optim.zero_grad()
        # with torch.profiler.record_function("blablabla"):
        loss = torch.compile(vmap(fmodel, in_dims=(0, 0, None, None)), disable=not compile)(model_params, buffers, x, y)
        # with torch.profiler.record_function("backward"):
        loss.sum().backward()
        # with torch.profiler.record_function("optim"):
        optim.step()
        # prof.step()
        if j == 10:
            now = time.time()

print(f"Training time: {time.time() - now:.2f}s")
