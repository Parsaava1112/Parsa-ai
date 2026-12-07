import math
import torch
from torch import nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        normed = x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return normed.to(dtype=x.dtype) * self.weight


def rotate_half(x):
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def apply_rope(q, k, positions, theta=10000.0):
    head_dim = q.shape[-1]
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=q.device, dtype=torch.float32) / head_dim)
    )
    freqs = torch.outer(positions.to(torch.float32), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)[None, None, :, :]
    cos, sin = emb.cos().to(q.dtype), emb.sin().to(q.dtype)
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d_model = int(cfg["d_model"])
        n_heads = int(cfg["n_heads"])
        n_kv_heads = int(cfg["n_kv_heads"])
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if n_heads % n_kv_heads:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        if self.head_dim % 2:
            raise ValueError("head_dim must be even for RoPE")
        self.rope_theta = float(cfg.get("rope_theta", 10000.0))
        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        batch, seq_len, _ = x.shape
        q = self.q_proj(x).view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        positions = torch.arange(seq_len, device=x.device)
        q, k = apply_rope(q, k, positions, self.rope_theta)
        repeat_factor = self.n_heads // self.n_kv_heads
        if repeat_factor != 1:
            k = k.repeat_interleave(repeat_factor, dim=1)
            v = v.repeat_interleave(repeat_factor, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(batch, seq_len, -1)
        return self.o_proj(out)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = int(cfg["d_model"])
        self.attn_norm = RMSNorm(d)
        self.attention = Attention(cfg)
        self.ffn_norm = RMSNorm(d)
        self.mlp = SwiGLU(d, int(cfg["d_ff"]))
        self.dropout = nn.Dropout(float(cfg.get("dropout", 0.0)))

    def forward(self, x):
        x = x + self.dropout(self.attention(self.attn_norm(x)))
        x = x + self.dropout(self.mlp(self.ffn_norm(x)))
        return x


class DanoryGPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = dict(cfg)
        self._validate_config()
        vocab = int(cfg["vocab_size"])
        d = int(cfg["d_model"])
        self.token_embeddings = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(int(cfg["n_layers"]))])
        self.final_norm = RMSNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        if cfg.get("tie_embeddings", True):
            self.lm_head.weight = self.token_embeddings.weight
        self.apply(self._init_weights)
        scale = 1.0 / math.sqrt(2.0 * int(cfg["n_layers"]))
        for layer in self.layers:
            nn.init.normal_(layer.attention.o_proj.weight, mean=0.0, std=0.02 * scale)
            nn.init.normal_(layer.mlp.down_proj.weight, mean=0.0, std=0.02 * scale)

    def _validate_config(self):
        c = self.cfg
        required = ("vocab_size", "d_model", "n_layers", "n_heads", "n_kv_heads", "d_ff")
        missing = [k for k in required if k not in c]
        if missing:
            raise ValueError(f"Missing model config keys: {missing}")
        if int(c["vocab_size"]) < 16 or int(c["n_layers"]) < 1 or int(c["d_ff"]) < 1:
            raise ValueError("Invalid vocabulary, layer, or FFN size")
        if int(c["d_model"]) % int(c["n_heads"]):
            raise ValueError("d_model must be divisible by n_heads")
        if int(c["n_heads"]) % int(c["n_kv_heads"]):
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if (int(c["d_model"]) // int(c["n_heads"])) % 2:
            raise ValueError("Attention head dimension must be even")

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, targets=None):
        x = self.token_embeddings(input_ids)
        for layer in self.layers:
            x = layer(x)
        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
        return logits, loss

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())


def parameter_count_from_config(cfg):
    """Exact parameter count for this implementation, including tied/untied embeddings."""
    v = int(cfg["vocab_size"])
    d = int(cfg["d_model"])
    layers = int(cfg["n_layers"])
    heads = int(cfg["n_heads"])
    kv_heads = int(cfg["n_kv_heads"])
    ff = int(cfg["d_ff"])
    if d % heads or heads % kv_heads:
        raise ValueError("Invalid attention dimensions")
    head_dim = d // heads
    kv_dim = kv_heads * head_dim
    embedding_and_head = v * d if cfg.get("tie_embeddings", True) else 2 * v * d
    per_layer = (2 * d * d) + (2 * d * kv_dim) + (3 * d * ff) + (2 * d)
    return embedding_and_head + layers * per_layer + d
