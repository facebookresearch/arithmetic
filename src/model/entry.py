import math
import torch
from torch import nn
from torch.nn import functional as F
from src.model.loss import CustomLoss, CustomLoss2, AngleLoss, MSELoss
from logging import getLogger


logger = getLogger()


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
        q, k, v = self.c_attn(x).split(self.hidden_dim, dim=2)
        k = k.view(B, T, self.n_enc_heads, C // self.n_enc_heads).transpose(1, 2)
        q = q.view(B, T, self.n_enc_heads, C // self.n_enc_heads).transpose(1, 2)
        v = v.view(B, T, self.n_enc_heads, C // self.n_enc_heads).transpose(1, 2)

        if True:
            # TODO: we cannot support flash attention when training with parallel models
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=self.attention_dropout, is_causal=False)
            attn_weight = torch.tensor(0.0)  # useless for now
        else:
            attn_weight = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
            attn_weight = torch.softmax(attn_weight, dim=-1)
            attn_weight = torch.dropout(attn_weight, p=self.attention_dropout, train=self.training)
            y = attn_weight @ v

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))
        return y, attn_weight


class SelfAttentionFlippedBlock(nn.Module):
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
        q, k, v, qt, kt, vt = self.c_attn(x).split(self.hidden_dim // 2, dim=2)
        k = k.view(B, T, self.n_enc_heads // 2, C // self.n_enc_heads).transpose(1, 2)
        q = q.view(B, T, self.n_enc_heads // 2, C // self.n_enc_heads).transpose(1, 2)
        v = v.view(B, T, self.n_enc_heads // 2, C // self.n_enc_heads).transpose(1, 2)
        kt = kt.transpose(0, 1).contiguous().view(T, B, self.n_enc_heads // 2, C // self.n_enc_heads).transpose(1, 2)
        qt = qt.transpose(0, 1).contiguous().view(T, B, self.n_enc_heads // 2, C // self.n_enc_heads).transpose(1, 2)
        vt = vt.transpose(0, 1).contiguous().view(T, B, self.n_enc_heads // 2, C // self.n_enc_heads).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=self.attention_dropout, is_causal=False)
        yt = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=None, dropout_p=self.attention_dropout, is_causal=False)
        y = y.transpose(1, 2).contiguous().view(B, T, C // 2)
        yt = yt.transpose(0, 1).transpose(1, 2).contiguous().view(B, T, C // 2)
        y = torch.cat((y, yt), axis=-1)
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
    def __init__(self, hidden_dim, n_enc_heads, attention_dropout, mlp_dropout, flipped_block=False):
        super().__init__()
        self.ln_1 = nn.LayerNorm(hidden_dim, bias=False)
        if flipped_block:
            self.attn = SelfAttentionFlippedBlock(hidden_dim, n_enc_heads, attention_dropout, mlp_dropout)
        else:
            self.attn = SelfAttention(hidden_dim, n_enc_heads, attention_dropout, mlp_dropout)
        self.ln_2 = nn.LayerNorm(hidden_dim, bias=False)
        self.mlp = MLP(hidden_dim, mlp_dropout=mlp_dropout)

    def forward(self, x):
        x_norm = self.ln_1(x)
        x_attn, attention_weights = self.attn(x_norm)
        x = x + x_attn
        # x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x, attention_weights


class NormRegularization(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        norm_x = torch.norm(x, dim=1, keepdim=True)
        return x / norm_x


class Transformer(nn.Module):
    def __init__(self, params):
        super().__init__()
        self.params = params

        if self.params.emb_input == "angular":
            self.emb = nn.Linear(2, self.params.hidden_dim)
        else:
            self.emb = nn.Embedding(self.params.Q, self.params.hidden_dim)

        self.pos_emb = nn.Embedding(self.params.N, self.params.hidden_dim)
        if self.params.add_cool_cruel_embedding:
            self.cool_cruel_emb = nn.Embedding(2, self.params.hidden_dim)
        # do not add it as a buffer!
        self.position_ids = torch.arange(self.params.N, dtype=torch.long).to(device=f"cuda:{self.params.rank}")
        if self.params.backbone == "flipped_sequential_transformer" or self.params.backbone == "flipped_block_transformer":
            self.pos_emb_batch = nn.Embedding(self.params.batch_size, self.params.hidden_dim)
        # self.secret_emb = nn.Embedding(2, self.params.hidden_dim)  # disable until we don't mix different secrets

        self.layers = nn.ModuleList(
            [
                Block(
                    self.params.hidden_dim,
                    self.params.n_enc_heads,
                    self.params.attention_dropout,
                    self.params.mlp_dropout,
                    flipped_block=self.params.backbone == "flipped_block_transformer",
                )
                for _ in range(self.params.n_enc_layers)
            ]
        )
        if self.params.loss_type != "CE":
            self.head = nn.Linear(self.params.hidden_dim, 2, bias=False)
        else:
            self.head = nn.Linear(self.params.hidden_dim * (self.params.N + 1), self.params.Q, bias=False)
        if self.params.regularize:
            self.regularization = NormRegularization()

        if self.params.loss_type == "MSE":
            self.criterion = MSELoss(reduction="none")
        elif self.params.loss_type == "CE":
            self.criterion = nn.CrossEntropyLoss(reduction="none")
        elif self.params.loss_type == "angle":
            self.criterion = AngleLoss(reduction="none")
        elif self.params.loss_type.startswith("custom;"):
            self.criterion = CustomLoss(alpha=float(self.params.loss_type.split(";")[1]), reduction="none")
        elif self.params.loss_type.startswith("custom2;"):
            self.criterion = CustomLoss2(alpha=float(self.params.loss_type.split(";")[1]), reduction="none")

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, inputs, secret_keys=None, y=None):
        if self.params.emb_input == "angular":
            x = torch.stack((torch.cos(2 * torch.pi * inputs / self.params.Q), torch.sin(2 * torch.pi * inputs / self.params.Q)), dim=-1)
            x = self.emb(x)
        elif self.params.emb_input == "token":
            x = self.emb(inputs)

        x += self.pos_emb(self.position_ids).unsqueeze(0)
        if self.params.add_cool_cruel_embedding:
            cool_cruel = torch.tensor(self.params.cruel_indices, dtype=torch.long, device=x.device)
            x += self.cool_cruel_emb(cool_cruel).unsqueeze(0)
        # x = torch.cat([x, self.secret_emb(secret_keys)], dim=1)  # disable until we don't mix different secrets
        if self.params.backbone == "flipped_sequential_transformer" or self.params.backbone == "flipped_block_transformer":
            # do not add it as a buffer!
            position_ids_batch = torch.arange(x.shape[0], dtype=torch.long, device=x.device)
            x += self.pos_emb_batch(position_ids_batch).unsqueeze(1)

        attn_weights_list = []
        for layer in self.layers:
            x, attn_weights = layer(x)
            attn_weights_list.append(attn_weights)
            if self.params.backbone == "flipped_sequential_transformer":
                x = x.transpose(0, 1).contiguous()

        embeddings = x.clone()
        if self.params.backbone == "flipped_sequential_transformer" and self.params.n_enc_layers % 2 == 1:
            x = x.transpose(0, 1).contiguous()
        if self.params.loss_type != "CE":
            if self.params.pooling:
                pooled = torch.max(x, dim=1)[0]
            else:
                pooled = x[:, 0]
            logits = self.head(pooled)
            if self.params.regularize:
                logits = self.regularization(logits)
        else:
            logits = self.head(x.reshape(-1, x.shape[1] * x.shape[2]))

        if y is not None:
            if self.params.loss_type == "CE":
                train_loss = self.criterion(logits, y)
                eval_loss = train_loss.mean()
            else:
                y = torch.stack((torch.cos(2 * torch.pi * y / self.params.Q), torch.sin(2 * torch.pi * y / self.params.Q)), dim=-1)
                train_loss = self.criterion(logits, y) - self.params.variance_penalty * torch.var(logits, dim=0).sum()
                eval_loss = torch.nn.functional.mse_loss(logits, y, reduction="none").sum(dim=1)
        else:
            train_loss = torch.Tensor()
            eval_loss = torch.Tensor()
        return logits, train_loss, eval_loss, attn_weights_list, embeddings
