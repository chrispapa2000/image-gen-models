import torch.nn as nn
import torch
from einops import rearrange

from models.vae import Encoder, Decoder

class VQLayer(nn.Module):
    def __init__(self, emb_dim, num_embeddings, in_channels, out_channels, commitment_cost=0.25):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.emb_dim = emb_dim

        self.in_proj = nn.Conv2d(in_channels, emb_dim, 1,1)
        self.out_proj = nn.Conv2d(emb_dim, out_channels, 1,1)
        self.embeds = nn.Embedding(num_embeddings, emb_dim)
        self.embeds.weight.data.uniform_(-1/num_embeddings, 1/num_embeddings)

        self.commitment_cost = commitment_cost

    @torch.no_grad()
    def get_indices(self, x):
        B, C, N, M = x.shape
        
        x = self.in_proj(x) # [B, dim, N, M]
        x_flat = rearrange(x, 'B C N M -> (B N M) C') # [(B N M) dim]

        # distances and indices
        dist = ((x_flat[:, None, :] - self.embeds.weight[None, :, :]) ** 2).sum(dim=-1)
        min_index = dist.argmin(dim=-1)
        return min_index
    
    @torch.no_grad()
    def get_quant(self, index, n, m):
        vectors = self.embeds(index)
        x_q = rearrange(vectors, '(B N M) C -> B C N M', N=n, M=m) 
        return self.out_proj(x_q)

    def compute_loss(self, x, x_q):
        vq_loss = ((x.detach() - x_q) ** 2).sum(dim=(1,2,3)).mean()
        commitment_loss = ((x - x_q.detach()) ** 2).sum(dim=(1,2,3)).mean()
        loss = vq_loss + self.commitment_cost * commitment_loss
        return loss, vq_loss, commitment_loss

    def forward(self, x):
        B, C, N, M = x.shape
        
        x = self.in_proj(x) # [B, dim, N, M]
        x_flat = rearrange(x, 'B C N M -> (B N M) C') # [(B N M) dim]

        # distances and indices
        dist = ((x_flat[:, None, :] - self.embeds.weight[None, :, :]) ** 2).sum(dim=-1)
        min_index = dist.argmin(dim=-1)

        # quantized representation
        vectors = self.embeds(min_index)
        x_q = rearrange(vectors, '(B N M) C -> B C N M', N=N, M=M)

        loss, vq_loss, commitment_loss = self.compute_loss(x, x_q)
        
        # copy-gradient trick
        x_q_forward = x + (x_q - x).detach()
        x_q_forward = self.out_proj(x_q_forward)
        return x_q_forward, loss, vq_loss, commitment_loss

class FSQLayer(nn.Module):
    def __init__(self, in_channels, out_channels, dim=3, levels=3):
        super().__init__()
        assert levels % 2 == 1
        self.levels = levels
        self.proj_down = nn.Linear(in_channels, dim)
        self.proj_up = nn.Linear(dim, out_channels)
        self.dim = dim
        self.half = levels // 2
        self.register_buffer('basis', levels ** torch.arange(dim))
        self.eps = 1e-3

    @torch.no_grad()
    def get_quant(self, index, n, m):
        q = (index[:, None] // self.basis) % self.levels
        q = q.float() - self.half
        q = self.proj_up(q)
        x_q = rearrange(q, '(B n m) d -> B d n m', n=n, m=m)
        return x_q

    @torch.no_grad()
    def get_indices(self, x):
        x = rearrange(x, 'b c n m -> (b n m) c')
        x = self.proj_down(x) # [b, dim]
        x_q = self.quantize(x)
        shifted = (torch.round(x_q) + self.half).to(torch.long)
        indices = (shifted * self.basis[None,:]).sum(dim=-1)
        return indices
    
    def quantize(self, x):
        x_bound = ((self.levels // 2) - self.eps) * nn.functional.tanh(x) # within [-levels//2 + eps, levels//2 - eps]
        x_q = torch.round(x_bound) # quantized to levels [-levels//2, -levels//2 + 1, ..., levels//2 - 1, levels//2] 
        return x_bound + (x_q - x_bound).detach()
    
    def forward(self, x):
        b, c, n, m = x.shape
        x = rearrange(x, 'b c n m -> (b n m) c')
        x = self.proj_down(x) # [b, dim]
        x_q = self.quantize(x)
        out = self.proj_up(x_q)
        out = rearrange(out, '(b n m) c -> b c n m', n=n, m=m)
        return out

class DiscreteVAE(nn.Module):
    def __init__(self, encoder_layers, decoder_layers, l2_weight, l1_weight):
        super().__init__()
        self.weights = {"l2": l2_weight, "l1": l1_weight}
        self.encoder = Encoder(layers_args=encoder_layers)
        self.decoder = Decoder(layers_args=decoder_layers)

    def compute_loss(self, x, recon):
        l2_recon_loss = ((recon - x)**2).sum(dim=(1,2,3)).mean() # SUM over spatial dims and MEAN over batch 
        l1_recon_loss = torch.abs(recon-x).sum(dim=(1,2,3)).mean() # SUM over spatial dims and MEAN over batch 
        w = self.weights
        loss = w["l2"]*l2_recon_loss + w["l1"]*l1_recon_loss 
        output_dict = {"loss" : loss, 'l2_loss':l2_recon_loss, 'l1_loss':l1_recon_loss} 
        return output_dict

class VQVAE(DiscreteVAE):
    def __init__(self, encoder_layers, decoder_layers, vq_dim, num_vq_embeddings, l2_weight, l1_weight, commitment_cost=0.25):
        super().__init__(encoder_layers=encoder_layers, decoder_layers=decoder_layers, l1_weight=l1_weight, l2_weight=l2_weight)
        c = encoder_layers[-1]['out_channels']
        self.vq = VQLayer(emb_dim=vq_dim, num_embeddings=num_vq_embeddings, in_channels=c, out_channels=c, commitment_cost=commitment_cost)
    
    @torch.no_grad()
    def get_indices(self, x):
        x_enc = self.encoder(x)
        return self.vq.get_indices(x_enc)

    @torch.no_grad()
    def construct_from_ids(self, ids):
        x_q = self.vq.get_quant(ids, n=7, m=7)
        recon = torch.sigmoid(self.decoder(x_q))
        return recon
    
    def forward(self, x, *args, **kwargs):
        x_enc = self.encoder(x)
        x_q, total_vq_loss, vq_loss, commitment_loss = self.vq(x_enc)
        recon = torch.sigmoid(self.decoder(x_q))
        
        loss = self.compute_loss(x, recon)
        loss["loss"] = loss["loss"] + total_vq_loss
        loss["vq_loss"] = vq_loss
        loss["commitment_loss"] = commitment_loss
        return loss

class FSQVAE(DiscreteVAE):
    def __init__(self, encoder_layers, decoder_layers, fsq_dim, fsq_levels, l2_weight, l1_weight):
        super().__init__(encoder_layers=encoder_layers, decoder_layers=decoder_layers, l1_weight=l1_weight, l2_weight=l2_weight)

        c = encoder_layers[-1]['out_channels']
        self.fsq = FSQLayer(in_channels=c, out_channels=c, dim=fsq_dim, levels=fsq_levels)

    def get_indices(self, x):
        x_enc = self.encoder(x)
        return self.fsq.get_indices(x_enc)

    def construct_from_ids(self, ids):
        x_q = self.fsq.get_quant(ids, n=7, m=7)
        recon = torch.sigmoid(self.decoder(x_q))
        return recon
    
    def forward(self, x, *args, **kwargs):
        x_enc = self.encoder(x)
        x_q = self.fsq(x_enc)
        recon = torch.sigmoid(self.decoder(x_q))
        return self.compute_loss(x, recon)
        


# if __name__=="__main__":
#     # model = VQVAE(encoder_layers=[{"in_channels": 32, "out_channels": 64, "downsample": True}], 
#     #               decoder_layers=[{"in_channels": 64, "out_channels": 64, "upsample": True}], vq_dim=32, num_vq_embeddings=32, l1_weight=1.0, l2_weight=1.0)
#     # x = torch.randn([10,1, 28,28])
#     # out = model(x)
#     fsq = FSQLayer(in_channels=128, out_channels=128, dim=3, levels=3)
#     x = torch.randn([2,128,7,7])
#     out = fsq(x)

#     pass