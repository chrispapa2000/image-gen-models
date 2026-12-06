import torch
import torch.nn as nn
from einops import rearrange
from einops import einsum
import math
from abc import abstractmethod, ABC
import os
import yaml

from models.vq_vae import DiscreteVAE
from utils import exists, build_model

def compute_negative_log_likelihood(logits, ids, mask_id=None):
    logits, ids = [rearrange(x, 'b l ... -> (b l) ...') for x in (logits, ids)]
    nll = -(logits - torch.logsumexp(logits, dim=-1, keepdim=True)) # - log( exp(logits) / sum(exp(logits)) ) = - (logits - log(sum(exp(logits))))  
    rows = torch.arange(logits.shape[0], device=logits.device)
    cols = ids
    nll = nll[rows, cols]

    if exists(mask_id):
        # mask out positions where ids == mask_id
        nll = torch.where(ids==mask_id, 0.0, nll)

    return nll.mean()

class Attention(nn.Module):
    def __init__(self, dim, n_heads):
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads = n_heads
        self.w_q, self.w_k, self.w_v = [nn.Linear(dim, dim) for _ in range(3)]
        self.w_o = nn.Linear(dim, dim)
        self.sqrt_dim = math.sqrt(dim//n_heads)

    def forward(self, x, mask=None):
        """
        x : [B, l, D]
        """
        q, k, v = [layer(x) for layer in [self.w_q, self.w_k, self.w_v]]
        q, k, v = [rearrange(a, 'b l (n_heads d) -> (b n_heads) l d', n_heads=self.n_heads) for a in [q,k,v]]

        attn = einsum(q, k, 'b l1 d, b l2 d -> b l1 l2') / self.sqrt_dim
        if mask is not None:
            mask = torch.repeat_interleave(mask, repeats=self.n_heads, dim=0)
            attn = torch.where(mask, attn, -float('inf'))
        attn = attn.softmax(dim=-1)

        out = einsum(attn, v, 'b l1 l2, b l2 d -> b l1 d')
        out = rearrange(out, '(b n_heads) l d -> b l (n_heads d)', n_heads=self.n_heads)
        out = self.w_o(out)
    
        return out

class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, dim))
    
    def forward(self, x):
        return self.net(x)

class TransformerBlock(nn.Module):
    def __init__(self, dim, hidden_dim, n_heads):
        super().__init__()
        self.attention = Attention(dim, n_heads)
        self.ff = FeedForward(dim, hidden_dim)
        self.norm1 = nn.LayerNorm((dim,))
        self.norm2 = nn.LayerNorm((dim,))

    def forward(self, x, mask=None):
        residual = x
        x = self.attention(x, mask)
        x = self.norm1(x + residual)

        residual = x
        x = self.ff(x)
        x = self.norm2(x + residual)
        return x

class Transformer(nn.Module, ABC):
    def __init__(self, n_embeds, dim, hidden_dim, n_heads, n_layers, seq_len, num_classes):
        super().__init__()
        self.layers = nn.ModuleList([TransformerBlock(dim, hidden_dim, n_heads) for _ in range(n_layers)])
        self.emb = nn.Embedding(n_embeds, dim)
        self.posemb = nn.Embedding(seq_len, dim)
        self.condemb = nn.Embedding(num_classes, dim)
        self.to_logits = nn.Linear(dim, n_embeds)
        self.num_classes = num_classes
        self.seq_len = seq_len

    def apply_positional_encoding(self, x):
        _, l, _ = x.shape
        pos = torch.arange(l, device=x.device)
        posemb = self.posemb(pos)
        x = x + posemb
        return x

    @abstractmethod
    def compute_loss(self, logits, ids):
        pass

    @ abstractmethod
    def forward(self, ids):
        pass

class TransformerPrior(Transformer):
    def __init__(self, n_embeds, dim, hidden_dim, n_heads, n_layers, seq_len, dvae_dir, num_classes):
        super().__init__(n_embeds, dim, hidden_dim, n_heads, n_layers, seq_len, num_classes)
        self.dvae = self._load_dvae(dvae_dir)

    def _load_dvae(self, load_dir) -> DiscreteVAE:
        with open(os.path.join(load_dir, 'config.yaml'), 'r') as f:
            cfg = yaml.safe_load(f)["model"]
        dvae = build_model(cfg)
        # kwargs = dict(cfg)
        # del kwargs["class"]
        # vqvae = VQVAE(**kwargs)
        ckpt = torch.load(os.path.join(load_dir, 'ckpt.pt'))
        dvae.load_state_dict(ckpt['model'])
        for p in dvae.parameters():
            p.requires_grad = False
        return dvae
    
class CausalTransformer(TransformerPrior):
    def __init__(self, n_embeds, dim, hidden_dim, n_heads, n_layers, seq_len, dvae_dir, num_classes):
        super().__init__(n_embeds, dim, hidden_dim, n_heads, n_layers, seq_len, dvae_dir, num_classes)
        self.bos = nn.Parameter(torch.randn((dim,)))

    def prepare_mask(self, x):
        """
        create lower triangular mask for causal transformer training
        """
        B, l, _ = x.shape
        mask = torch.tril(torch.ones((l,l), device=x.device, dtype=torch.bool))[None,:,:].expand(B,l,l)
        return mask

    def sample(self, n, label=None, temp=0.5):
        device = next(self.parameters()).device
        if not exists(label):
            label = torch.randint(0, self.num_classes, (n,), device=device)

        bos = self.bos[None, None,:].expand(n,1,-1)
        cond = self.condemb(label)
        x = bos
        ids = []
        for _ in range(self.seq_len):
            x = x + cond[:,None,:].expand(x.shape) # add label conditioning

            mask = self.prepare_mask(x)
            for layer in self.layers:
                x = layer(x, mask)

            # make current step prediction
            logits = self.to_logits(x)[:, -1, :]
            # pred = logits.argmax(dim=-1)[:,None]
            pred = torch.multinomial((logits / temp).softmax(dim=-1), 1)
            ids.append(pred)
            x = self.emb(torch.cat(ids, dim=-1))
            x = self.apply_positional_encoding(x)
            x = torch.cat([bos, x], dim=1)

        ids = rearrange(torch.cat(ids, dim=-1), 'B ... -> (B ...)')
        out = self.dvae.construct_from_ids(ids)
        return out, label
    
    def compute_loss(self, logits, ids):
        loss = compute_negative_log_likelihood(logits, ids)
        return {"loss": loss}

    def forward(self, x=None, label=None, ids=None):
        assert exists(x) or exists(ids)
        if not exists(ids):
            self.dvae.eval()
            ids = self.dvae.get_indices(x)
            ids = rearrange(ids, '(B l) -> B l', B=x.shape[0])

        # ============= EMBED IDS =============
        x = self.emb(ids)
        B, l, d = x.shape

        # ===== APPLY POSITIONAL ENCODINGS ====
        x = self.apply_positional_encoding(x)

        bos = self.bos[None,None,...].expand((B,1,d)) 
        x = torch.cat([bos, x],dim=1) # prepend [BOS] token
        
        cond = self.condemb(label)
        x = x + cond[:,None,:].expand(x.shape) # add label conditioning
        
        mask = self.prepare_mask(x) # prepare mask
        
        # ========= APPLY TRANSFORMER =========
        for layer in self.layers:
            x = layer(x, mask)

        logits = self.to_logits(x)[:, :-1, :] 

        # compute loss
        return self.compute_loss(logits, ids)

