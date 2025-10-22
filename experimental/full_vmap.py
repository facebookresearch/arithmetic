import torch
from torch import nn
from torch.func import stack_module_state, vmap, functional_call
from torch.optim import SGD
import math
import copy

import time
from argparse import Namespace


def new_gelu(x):
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))


class SelfAttention(nn.Module):
    def __init__(self, hidden_dim, n_enc_heads, attention_dropout, mlp_dropout):
        super().__init__()
        assert hidden_dim % n_enc_heads == 0
        self.c_attn = nn.Linear(hidden_dim, 3 * hidden_dim, bias=False)
        self.c_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.resid_dropout = nn.Dropout(mlp_dropout)
        self.n_enc_heads = n_enc_heads
        self.hidden_dim = hidden_dim
        self.attention_dropout = attention_dropout

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.hidden_dim, dim=-1)
        k = k.view(B, T, self.n_enc_heads, C // self.n_enc_heads).transpose(1, 2).contiguous()
        q = q.view(B, T, self.n_enc_heads, C // self.n_enc_heads).transpose(1, 2).contiguous()
        v = v.view(B, T, self.n_enc_heads, C // self.n_enc_heads).transpose(1, 2).contiguous()

        if False:
            y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=self.attention_dropout, is_causal=False)
        else:
            attn_weight = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
            attn_weight = torch.softmax(attn_weight, dim=-1)
            attn_weight = torch.dropout(attn_weight, p=self.attention_dropout, train=self.training)
            y = attn_weight @ v

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))
        return y


class MLP(nn.Module):
    def __init__(self, dim, factor=4, mlp_dropout=0.0):
        super().__init__()
        inner_dim = int(factor * dim)
        self.c_fc = nn.Linear(dim, inner_dim, bias=False)
        self.c_proj = nn.Linear(inner_dim, dim, bias=False)
        self.mlp_dropout = nn.Dropout(mlp_dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = new_gelu(x)
        x = self.c_proj(x)
        x = self.mlp_dropout(x)
        return x


class Block(nn.Module):
    def __init__(self, hidden_dim, n_enc_heads, attention_dropout, mlp_dropout):
        super().__init__()
        self.ln_1 = nn.LayerNorm(hidden_dim, bias=False)
        self.attn = SelfAttention(hidden_dim, n_enc_heads, attention_dropout, mlp_dropout)
        self.ln_2 = nn.LayerNorm(hidden_dim, bias=False)
        self.mlp = MLP(hidden_dim, mlp_dropout=mlp_dropout)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class Transformer(nn.Module):
    def __init__(self, params):
        super().__init__()
        hidden_dim = params.hidden_dim
        n_enc_layers = params.n_enc_layers
        n_enc_heads = params.n_enc_heads
        attention_dropout = params.attention_dropout
        mlp_dropout = params.mlp_dropout
        self.Q = params.Q
        self.N = params.N

        self.xy_lookup = torch.stack(
            (
                torch.cos(2 * torch.pi * torch.arange(params.Q, dtype=torch.float) / params.Q),
                torch.sin(2 * torch.pi * torch.arange(params.Q, dtype=torch.float) / params.Q),
            ),
            dim=-1,
        ).cuda()

        self.emb = nn.Linear(2, hidden_dim)
        self.pos_emb = nn.Embedding(params.N, hidden_dim)

        self.register_buffer("position_ids", torch.arange(params.N, dtype=torch.long).unsqueeze(0))

        # self.secret_emb = nn.Embedding(2, hidden_dim)  # one for s1 and one for hard_secret
        self.layers = nn.ModuleList([Block(hidden_dim, n_enc_heads, attention_dropout, mlp_dropout) for _ in range(n_enc_layers)])
        self.ln_f = nn.LayerNorm(hidden_dim, bias=False)
        self.head = nn.Linear(hidden_dim, 2, bias=False)

    def forward(self, x, secret_keys, y=None):
        x = self.xy_lookup[x]
        x = self.emb(x)
        x += self.pos_emb(self.position_ids)

        # x = torch.cat([x, self.secret_emb(secret_keys)], dim=1)

        for layer in self.layers:
            x = layer(x)

        x = self.ln_f(x)
        pooled = torch.max(x, dim=-2)[0]
        logits = self.head(pooled)

        if y is not None:
            y = self.xy_lookup[y]
            train_loss = nn.MSELoss()(logits, y)
        else:
            train_loss = None
        return logits, train_loss


hidden_dim = 256
n_enc_layers = 4
parallel_models = 2
steps = 1010
params = Namespace(
    **{"N": 256, "Q": 842779, "hidden_dim": hidden_dim, "n_enc_layers": n_enc_layers, "n_enc_heads": 4, "attention_dropout": 0.0, "mlp_dropout": 0.0}
)

x = torch.randint(low=0, high=params.Q, size=(32, params.N)).cuda()
y = x.sum(axis=1) % params.Q
secret_keys = torch.zeros_like(y).reshape(-1, 1)
models = [Transformer(params).cuda() for _ in range(parallel_models)]
print(f"Number of parameters: {sum([p.numel() for p in models[0].parameters() if p.requires_grad]) * parallel_models}")

model_params, buffers = stack_module_state(models)
optim = SGD(model_params.values(), lr=1e-4)
base_model = copy.deepcopy(models[0])
base_model = base_model.to("meta")


def fmodel(model_params, buffers, x, secret_keys, y):
    return functional_call(base_model, (model_params, buffers), (x, secret_keys, y))


for j in range(steps):
    with torch.amp.autocast("cuda", enabled=True):
        optim.zero_grad()
        _, loss = torch.compile(vmap(fmodel, in_dims=(0, 0, None, None, None)), disable=False)(model_params, buffers, x, secret_keys, y)
        loss.sum().backward()
        optim.step()
        if j == 10:
            total = time.time()

print(f"GPU Memory Allocated: {torch.cuda.memory_allocated(0) / 1024**2:.2f} MB")
print(f"GPU Memory Cached: {torch.cuda.memory_reserved(0) / 1024**2:.2f} MB")
print("time", time.time() - total, "layers", n_enc_layers, "models", parallel_models)
