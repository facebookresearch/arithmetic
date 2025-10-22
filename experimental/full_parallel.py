import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def new_gelu(x):
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))


class ParallelLinear(nn.Module):
    def __init__(self, parallel_models, in_features, out_features, bias=True):
        super().__init__()
        self.parallel_models = parallel_models
        self.in_features = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(torch.Tensor(parallel_models, in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(parallel_models, out_features))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self):
        pass
        # for parallel_models in range(self.parallel_models):
        #     nn.init.kaiming_uniform_(self.weight[parallel_models], a=math.sqrt(5))
        #     if self.bias is not None:
        #         fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight[parallel_models])
        #         bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
        #         nn.init.uniform_(self.bias[parallel_models], -bound, bound)

    def forward(self, x):
        if x.ndim == 4:
            K, B, T, D = x.size()
            x_reshaped = x.view(K, B * T, D)
            output = torch.bmm(x_reshaped, self.weight)
            if self.bias is not None:
                output += self.bias.unsqueeze(1)
            output = output.view(K, B, T, -1)
        elif x.ndim == 3:
            K, B, D = x.size()
            x_reshaped = x.view(K, B, D)
            output = torch.bmm(x_reshaped, self.weight)
            if self.bias is not None:
                output += self.bias.unsqueeze(1)
            output = output.view(K, B, -1)
        return output


class ParallelSelfAttention(nn.Module):
    def __init__(self, parallel_models, hidden_dim, n_enc_heads, attention_dropout, mlp_dropout):
        super().__init__()
        assert hidden_dim % n_enc_heads == 0
        self.c_attn = ParallelLinear(parallel_models, hidden_dim, 3 * hidden_dim, bias=False)
        self.c_proj = ParallelLinear(parallel_models, hidden_dim, hidden_dim, bias=False)
        self.resid_dropout = nn.Dropout(mlp_dropout)
        self.n_enc_heads = n_enc_heads
        self.hidden_dim = hidden_dim
        self.attention_dropout = attention_dropout

    def forward(self, x):
        K, B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.hidden_dim, dim=-1)
        k = k.view(K, B, T, self.n_enc_heads, C // self.n_enc_heads).transpose(2, 3)
        q = q.view(K, B, T, self.n_enc_heads, C // self.n_enc_heads).transpose(2, 3)
        v = v.view(K, B, T, self.n_enc_heads, C // self.n_enc_heads).transpose(2, 3)

        y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=self.attention_dropout, is_causal=False)
        y = y.transpose(2, 3).contiguous().view(K, B, T, C)
        y = self.resid_dropout(self.c_proj(y))
        return y


class ParallelMLP(nn.Module):
    def __init__(self, parallel_models, dim, factor=4, mlp_dropout=0.0):
        super().__init__()
        inner_dim = int(factor * dim)
        self.c_fc = ParallelLinear(parallel_models, dim, inner_dim, bias=False)
        self.c_proj = ParallelLinear(parallel_models, inner_dim, dim, bias=False)
        self.mlp_dropout = nn.Dropout(mlp_dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = new_gelu(x)
        x = self.c_proj(x)
        x = self.mlp_dropout(x)
        return x


class ParallelLayerNorm(nn.Module):
    def __init__(self, parallel_models, dim, bias=False, eps=1e-5):
        super().__init__()
        self.parallel_models = parallel_models
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(parallel_models, dim))
        if bias:
            self.bias = nn.Parameter(torch.zeros(parallel_models, dim))
        else:
            self.register_parameter("bias", None)

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        weight = self.weight.view(self.parallel_models, 1, 1, self.dim)
        out = x_norm * weight
        if self.bias is not None:
            bias = self.bias.view(self.parallel_models, 1, 1, self.dim)
            out = out + bias
        return out


class ParallelEmbedding(nn.Module):
    def __init__(self, parallel_models, num_embeddings, embedding_dim):
        super().__init__()
        self.parallel_models = parallel_models
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.reset_parameters()

    def reset_parameters(self):
        pass
        # nn.init.normal_(self.weight, mean=0.0, std=1.0)

    def forward(self, x):
        K, B, T = x.shape
        x_flat = x.view(-1)
        offsets = torch.arange(K, device=x.device).view(-1, 1, 1).repeat(1, B, T).view(-1) * self.num_embeddings
        x_offset = x_flat + offsets
        weight_flat = self.weight.view(K * self.num_embeddings, self.embedding_dim)
        embedded_flat = F.embedding(x_offset, weight_flat)
        embedded = embedded_flat.view(K, B, T, self.embedding_dim)
        return embedded


class ParallelBlock(nn.Module):
    def __init__(self, parallel_models, hidden_dim, n_enc_heads, attention_dropout, mlp_dropout):
        super().__init__()
        self.ln_1 = ParallelLayerNorm(parallel_models, hidden_dim, bias=False)
        self.attn = ParallelSelfAttention(parallel_models, hidden_dim, n_enc_heads, attention_dropout, mlp_dropout)
        self.ln_2 = ParallelLayerNorm(parallel_models, hidden_dim, bias=False)
        self.mlp = ParallelMLP(parallel_models, hidden_dim, mlp_dropout=mlp_dropout)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class ParallelTransformer(nn.Module):
    def __init__(self, params):
        super().__init__()
        self.params = params
        parallel_models = params.parallel_models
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

        self.emb = ParallelLinear(parallel_models, 2, hidden_dim)
        self.pos_emb = ParallelEmbedding(parallel_models, params.N, hidden_dim)

        self.register_buffer("position_ids", torch.arange(params.N, dtype=torch.long).unsqueeze(0))

        self.secret_emb = ParallelEmbedding(parallel_models, 2, hidden_dim)  # one for s1 and one for hard_secret
        self.layers = nn.ModuleList(
            [ParallelBlock(parallel_models, hidden_dim, n_enc_heads, attention_dropout, mlp_dropout) for _ in range(n_enc_layers)]
        )
        self.ln_f = ParallelLayerNorm(parallel_models, hidden_dim, bias=False)
        self.head = ParallelLinear(parallel_models, hidden_dim, 2, bias=False)

    def forward(self, x, secret_keys, y=None):
        x = x.unsqueeze(0).expand(self.params.parallel_models, -1, -1)
        x = self.xy_lookup[x]
        x = self.emb(x)

        # KEEP IT COMMENTED FOR NOW!
        # x += self.pos_emb(self.position_ids)
        # x = torch.cat([x, self.secret_emb(secret_keys)], dim=1)

        for layer in self.layers:
            x = layer(x)

        x = self.ln_f(x)
        pooled = torch.max(x, dim=-2)[0]
        logits = self.head(pooled)

        if y is not None:
            y = self.xy_lookup[y]
            y = y.unsqueeze(0).expand(self.params.parallel_models, -1, -1)
            train_loss = nn.MSELoss()(logits, y)
        else:
            train_loss = None
        return logits, train_loss


from argparse import Namespace
import time
from torch.optim import SGD

hidden_dim = 256
n_enc_layers = 2
parallel_models = 2
steps = 110
params = Namespace(
    **{
        "N": 256,
        "Q": 257,
        "hidden_dim": hidden_dim,
        "n_enc_layers": n_enc_layers,
        "n_enc_heads": 4,
        "attention_dropout": 0.0,
        "mlp_dropout": 0.0,
        "parallel_models": parallel_models,
    }
)

x = torch.randint(low=0, high=params.Q, size=(64, params.N)).cuda()
y = x.sum(axis=1) % params.Q
models = ParallelTransformer(params).cuda()
models = torch.compile(models, disable=False)
print(f"Number of parameters: {sum([p.numel() for p in models.parameters() if p.requires_grad])}")

optim = SGD(models.parameters(), lr=1e-4)

for j in range(steps):
    with torch.amp.autocast("cuda", enabled=True):
        _, loss = models(x, None, y)
        loss.backward()
        optim.step()
        if j == 10:
            total = time.time()

print(f"Training time: {time.time() - total:.2f}s")
