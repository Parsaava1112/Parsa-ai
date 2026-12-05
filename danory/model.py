import torch
from torch import nn
import torch.nn.functional as F

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.weight

def rotate_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)

def apply_rope(q, k, positions, theta=10000.0):
    dim = q.shape[-1]
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, device=q.device).float() / dim))
    freq = torch.outer(positions.float(), inv)
    emb = torch.cat((freq, freq), dim=-1)[None, None, :, :]
    cos, sin = emb.cos().to(q.dtype), emb.sin().to(q.dtype)
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin

class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, h, kv = cfg["d_model"], cfg["n_heads"], cfg["n_kv_heads"]
        if h % kv: raise ValueError("n_heads must be divisible by n_kv_heads")
        self.h, self.kv, self.hd = h, kv, d // h
        if d % h or self.hd % 2: raise ValueError("d_model/n_heads must be even")
        self.q = nn.Linear(d, h*self.hd, bias=False)
        self.k = nn.Linear(d, kv*self.hd, bias=False)
        self.v = nn.Linear(d, kv*self.hd, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x):
        b,t,_ = x.shape
        q = self.q(x).view(b,t,self.h,self.hd).transpose(1,2)
        k = self.k(x).view(b,t,self.kv,self.hd).transpose(1,2)
        v = self.v(x).view(b,t,self.kv,self.hd).transpose(1,2)
        q,k = apply_rope(q,k,torch.arange(t,device=x.device))
        rep = self.h // self.kv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        return self.o(y.transpose(1,2).contiguous().view(b,t,-1))

class SwiGLU(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        d,ff=cfg["d_model"],cfg["d_ff"]
        self.g=nn.Linear(d,ff,bias=False); self.u=nn.Linear(d,ff,bias=False); self.d=nn.Linear(ff,d,bias=False)
    def forward(self,x): return self.d(F.silu(self.g(x))*self.u(x))

class Block(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.n1=RMSNorm(cfg["d_model"]); self.attn=Attention(cfg)
        self.n2=RMSNorm(cfg["d_model"]); self.mlp=SwiGLU(cfg)
        self.drop=nn.Dropout(cfg.get("dropout",0.0))
    def forward(self,x):
        x=x+self.drop(self.attn(self.n1(x)))
        return x+self.drop(self.mlp(self.n2(x)))

class DanoryGPT(nn.Module):
    def __init__(self,cfg):
        super().__init__(); self.cfg=dict(cfg)
        self.embed=nn.Embedding(cfg["vocab_size"],cfg["d_model"])
        self.blocks=nn.ModuleList([Block(cfg) for _ in range(cfg["n_layers"])])
        self.norm=RMSNorm(cfg["d_model"])
        self.head=nn.Linear(cfg["d_model"],cfg["vocab_size"],bias=False)
        if cfg.get("tie_embeddings",True): self.head.weight=self.embed.weight
        self.apply(self._init)
    def _init(self,m):
        if isinstance(m,(nn.Linear,nn.Embedding)):
            nn.init.normal_(m.weight,mean=0.0,std=0.02)
    def forward(self,input_ids,targets=None):
        x=self.embed(input_ids)
        for block in self.blocks: x=block(x)
        logits=self.head(self.norm(x))
        loss=None
        if targets is not None:
            loss=F.cross_entropy(logits.reshape(-1,logits.size(-1)),targets.reshape(-1),ignore_index=-100)
        return logits,loss
    def parameter_count(self): return sum(p.numel() for p in self.parameters())
