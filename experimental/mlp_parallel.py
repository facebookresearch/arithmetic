import torch
import torch.nn as nn
import torch.optim as optim
import time


def generate_data(B, d, device):
    X = torch.randn(B, d, device=device)
    y = torch.randn(B, 1, device=device)
    return X, y


B = 64
d = 256
K = 2
compile = False
device = "cuda" if torch.cuda.is_available() else "cpu"


class ParallelLinear(nn.Module):
    def __init__(self, num_models, in_features, out_features, bias=False):
        super().__init__()
        self.num_models = num_models
        self.weights = nn.Parameter(torch.randn(num_models, in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(num_models, out_features))
        else:
            self.bias = None

    def forward(self, x):
        x = torch.bmm(x, self.weights)
        if self.bias:
            x = x + self.bias.unsqueeze(1)
        return x


class ParallelLayerNorm(nn.Module):
    def __init__(self, num_models, hidden_dim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_models, 1, hidden_dim))
        self.bias = nn.Parameter(torch.zeros(num_models, 1, hidden_dim))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return x * self.weight + self.bias


class ParallelMLP(nn.Module):
    def __init__(self, num_models, d, dim):
        super().__init__()
        self.a = ParallelLinear(num_models, d, dim)
        self.ln = ParallelLayerNorm(num_models, dim)
        self.b = ParallelLinear(num_models, dim, dim)
        self.ln1 = ParallelLayerNorm(num_models, dim)
        self.c = ParallelLinear(num_models, dim, 1)

    def forward(self, x):
        x = self.a(x)
        x = self.ln(x)
        x = self.b(x)
        x = self.ln1(x)
        x = self.c(x)
        return x


print(f"With parallel and compile={compile}")
model = torch.compile(ParallelMLP(K, d, 1500).cuda(), disable=not compile)
optimizer = optim.SGD(model.parameters(), lr=1e-3)
total_params = sum(p.numel() for p in model.parameters()) // K
print(f"Parameters per model: {total_params}")

X, y = generate_data(B, d, device)
X = X.unsqueeze(0).expand(K, -1, -1)

for step in range(2000):
    with torch.amp.autocast("cuda", enabled=True):
        optimizer.zero_grad()
        pred = model(X)
        loss_per_model = ((pred - y.unsqueeze(0)) ** 2).mean(dim=1).squeeze()
        loss_per_model.sum().backward()
        optimizer.step()
        if step == 1000:
            now = time.time()

print(f"Training time: {time.time() - now:.2f}s")
