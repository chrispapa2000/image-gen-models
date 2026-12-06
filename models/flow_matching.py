import torch
import torch.nn as nn
import math
from einops import rearrange

# ============================================================ LAYERS ============================================================ #

class ResidualLayer(nn.Module):
    """
    Residual Layer with GROUPNORM, since BATCHNORM will share statistics from samples with different time scales, during training
    """
    def __init__(self, in_channels, out_channels, downsample=False):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, stride=2 if downsample else 1, padding=1),
            nn.GroupNorm(num_groups=1, num_channels=out_channels), nn.ReLU()
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(num_groups=1, num_channels=out_channels)
        )
        self.shortcut = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=1, stride=2 if downsample else 1) \
            if downsample or in_channels!=out_channels else nn.Identity()
        self.final_act = nn.ReLU()
        self.downsample = downsample
        
    def forward(self, x):
        residual = self.shortcut(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.final_act(x + residual)
        return x

class TimestepEmbedding(nn.Module):
    def __init__(self, dim, max_period=10000):
        super().__init__()
        freq = max_period ** (-torch.arange(dim) / dim)
        self.register_buffer('freq', freq)
        self.proj = nn.Sequential(nn.Linear(2*dim, dim), nn.ReLU(), nn.Linear(dim, dim))

    def forward(self, t : torch.Tensor):
        if len(t.shape) != 1:
            t = t.view((-1,))
        t = t * 1000.0
        arg = torch.outer(t, self.freq)
        cos = torch.cos(arg)
        sin = torch.sin(arg)
        return self.proj(torch.cat([cos, sin], dim=-1))

class AdaLN(nn.Module):
    def __init__(self, input_dim, dim, eps=1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.proj = nn.Linear(input_dim, 2*dim)

    def forward(self, x : torch.Tensor, cond : torch.Tensor):
        _final_dims = tuple([i for i in range(2,x.ndim)]) # final dim or final two dims for 3d and 4d input respectively
        mean = x.mean(dim=_final_dims, keepdim=True)
        var = x.var(dim=_final_dims, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)

        gamma, beta = self.proj(cond).chunk(2, dim=-1)

        _expanded_dims = (...,) + (None,) * (x.ndim-gamma.ndim)
        out = x * (1 + gamma[_expanded_dims]) + beta[_expanded_dims]
        return out

class Patchifier(nn.Module):
    def __init__(self, img_size, patch_size, in_channels, out_channels):
        super().__init__()
        assert img_size % patch_size == 0
        self.output_size = img_size // patch_size 
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels=in_channels * (patch_size**2), out_channels=out_channels, kernel_size=1, stride=1),
            nn.GroupNorm(num_groups=1, num_channels=out_channels),
            nn.ReLU(),
            nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=1, stride=1)
        )
        
    def forward(self, x):
        x = rearrange(x, 'B c (n1 k1) (n2 k2) -> B (k1 k2 c) n1 n2', n1=self.output_size, n2=self.output_size)
        x = self.proj(x)
        return x

class UnPatchifier(nn.Module):
    def __init__(self, img_size, patch_size, in_channels, out_channels):
        super().__init__()
        assert img_size % patch_size == 0
        self.patch_size = patch_size
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.GroupNorm(1, in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels * patch_size**2, kernel_size=1),
        )

    def forward(self, x):
        x = self.proj(x)  # B, (k1 k2 c), n1, n2
        return rearrange(x, 'B (k1 k2 c) n1 n2 -> B c (n1 k1) (n2 k2)',
                         k1=self.patch_size, k2=self.patch_size)
    
class ConditionalLayer(nn.Module):
    def __init__(self, layer, cond_dim, dim):
        super().__init__()
        self.layer = layer
        self.adaln = AdaLN(input_dim=cond_dim, dim=dim)

    def forward(self, x, t):
        x = self.layer(x)
        x = self.adaln(x, t)
        return x


# ========================================================== MODELS ========================================================== #

class ConditionalConvNet(nn.Module):
    def __init__(self, dim, n_layers=3):
        super().__init__()
        layers = []
        for i in range(n_layers):
            layer = nn.Sequential(nn.Conv2d(dim,dim,1,1), nn.GroupNorm(num_groups=1, num_channels=dim), nn.ReLU())
            layers.append(ConditionalLayer(layer, cond_dim=dim, dim=dim))
        self.layers = nn.ModuleList(layers)

    def forward(self, x, t):
        for layer in self.layers:
            x = layer(x, t)
        return x

class ConditionalResnet(nn.Module):
    def __init__(self, dim, n_layers=6):
        super().__init__()
        layers = []
        for _ in range(n_layers):
            layer = ResidualLayer(in_channels=dim, out_channels=dim, downsample=False)
            layers.append(ConditionalLayer(layer, cond_dim=dim, dim=dim))
        self.layers = nn.ModuleList(layers)

    def forward(self, x, t):
        for layer in self.layers:
            x = layer(x, t)
        return x

# ========================================================== FM MODEL CLASS ========================================================== #

class FlowMatchingModel(nn.Module):
    def __init__(self, net, dim, n_layers, num_classes, img_size, patch_size, n_steps):
        super().__init__()
        self.num_classes = num_classes
        self.img_size = img_size
        self.patch_size = patch_size
        self.n_steps = n_steps
        self.img_to_patch = Patchifier(img_size=img_size, patch_size=patch_size, in_channels=1, out_channels=dim)
        self.patch_to_img = UnPatchifier(img_size=img_size, patch_size=patch_size, in_channels=dim, out_channels=1)
        
        self.net = {"resnet": ConditionalResnet, "convnet": ConditionalConvNet}[net](dim, n_layers)

        self.timestep_emb = TimestepEmbedding(dim=dim)
        self.emb = nn.Embedding(num_classes, dim)
        self.emb_mixer = nn.Sequential(nn.Linear(2*dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def compute_loss(self, u_pred, u_t):
        fm_loss = ((u_pred-u_t)**2).sum(dim=(1,2,3)).mean()
        return {"loss": fm_loss}

    @torch.no_grad()
    def sample(self, n, n_steps=None, label=None):
        self.eval()
        device=next(self.parameters()).device

        n_steps = n_steps or self.n_steps
        x_t = torch.randn((n,1,self.img_size,self.img_size), device=device)
        dt = 1/n_steps

        if label is None:
            label = torch.randint(0, self.num_classes, (n,), device=device)
        
        for t in torch.linspace(0,1-dt,n_steps,device=device):
            cond = self.pack_cond(t.repeat(n), label)
            x_pred = self.patch_to_img(self.net(self.img_to_patch(x_t), cond))
            u_pred = self.u_from_x_pred(x_pred, x_t, t, eps=1e-5)
            x_t = x_t + u_pred * dt

        x_t = (x_t + 1) / 2 # [-1,1] -> [0,1]
        return torch.clamp(x_t, 0.0, 1.0), label

    def u_from_x_pred(self, x_pred, x_t, t, eps=0.05):
        u_pred = (x_pred - x_t) / (1-t).clamp(min=eps)
        return u_pred

    def pack_cond(self, t, label):
        t_emb = self.timestep_emb(t.view((-1,)))
        emb = self.emb(label)
        return self.emb_mixer(torch.cat([t_emb, emb], dim=-1))
    
    def forward(self, x, label):
        x = x * 2 - 1 # [0,1] -> [-1,1]
        b, _,_,_ = x.shape

        # sample gaussian noise
        noise = torch.randn_like(x)
        # sample timesteps t
        t = torch.rand((b,), device=x.device)[:,None,None,None]
        # compute x_t sampled from the probability path
        x_t = x * t + noise * (1-t)
        # compute gt vector field
        u_t = x - noise

        # predict vf:
        cond = self.pack_cond(t, label)
        # u_pred = self.output_layer(self.net(self.input_layer(x_t), cond))
        x_pred = self.patch_to_img(self.net(self.img_to_patch(x_t), cond))
        u_pred = self.u_from_x_pred(x_pred, x_t, t)

        # compute loss
        loss = self.compute_loss(u_pred, u_t)
        return loss