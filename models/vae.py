import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class ResidualLayer(nn.Module):
    def __init__(self, in_channels, out_channels, downsample=False):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, stride=2 if downsample else 1, padding=1),
            nn.BatchNorm2d(num_features=out_channels), nn.ReLU()
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=out_channels)
        )
        self.shortcut = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=1, stride=2 if downsample else 1) if downsample or in_channels!=out_channels else nn.Identity()
        self.final_act = nn.ReLU()
        self.downsample = downsample
        
    def forward(self, x):
        residual = self.shortcut(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.final_act(x + residual)
        return x

class UpsamplingResidualLayer(ResidualLayer):
    def __init__(self, in_channels, out_channels, upsample=False):
        super().__init__(in_channels, out_channels, downsample=False)
        self.upsample = upsample
        self.final_conv = nn.Sequential(nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=1, stride=1), nn.BatchNorm2d(num_features=out_channels), nn.ReLU()) if upsample else None

    def forward(self, x):
        x = super().forward(x)
        if self.upsample:
            x = nn.functional.interpolate(x, scale_factor=2, mode='nearest')
            x = self.final_conv(x)
        return x


class Encoder(nn.Module):
    def __init__(
            self, 
            in_channels=1, 
            layers_args=[
                {'in_channels':32, 'out_channels':64, 'downsample':False},
                {'in_channels':64, 'out_channels':128, 'downsample':True},
                {'in_channels':128, 'out_channels':256, 'downsample':True},
            ]
        ):
        super().__init__()
        # convolutional layers
        self.first_conv = nn.Conv2d(in_channels=in_channels, out_channels=layers_args[0]['in_channels'], kernel_size=1, stride=1)
        layer_list = []
        for args in layers_args:
            layer_list.append(ResidualLayer(**args))
        self.layers = nn.ModuleList(layer_list)


    def forward(self, x):
        x = self.first_conv(x)
        
        for layer in self.layers:
            x = layer(x)
        return x

class ConditionalEncoder(Encoder):
    def __init__(
            self, 
            in_channels=1, 
            num_classes=10, 
            emb_dim=32, 
            layers_args=[{ 'in_channels': 32,'out_channels': 64,'downsample': False }, { 'in_channels': 64,'out_channels': 128,'downsample': True }, { 'in_channels': 128,'out_channels': 256,'downsample': True }]):
        super().__init__(in_channels, layers_args)
        # embedding layer
        self.emb = nn.Embedding(num_embeddings=num_classes, embedding_dim=emb_dim)
        self.second_conv = nn.Conv2d(in_channels=layers_args[0]['in_channels'] + emb_dim, out_channels=layers_args[0]['in_channels'], kernel_size=1, stride=1)

    def forward(self, x, label):
        x = self.first_conv(x)
        emb = self.emb(label)[:,:,None,None].expand(-1,-1, x.shape[2], x.shape[3])
        x = torch.cat([x, emb], dim=1)
        x = self.second_conv(x)

        for layer in self.layers:
            x = layer(x)
        return x


class Decoder(nn.Module):
    def __init__(
            self,
            out_channels=1,
            layers_args=[
                {'in_channels':256, 'out_channels':128, 'upsample':True},
                {'in_channels':128, 'out_channels':64, 'upsample':True},
                {'in_channels':64, 'out_channels':64, 'upsample':False},
            ]
        ):
        super().__init__()
        layer_list = []
        for args in layers_args:
            layer_list.append(UpsamplingResidualLayer(**args))
        self.layers = nn.ModuleList(layer_list)
        
        self.final_conv = nn.Conv2d(in_channels=layers_args[-1]['out_channels'], out_channels=out_channels, kernel_size=1, stride=1)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        out = self.final_conv(x)
        return out

class ConditionalDecoder(Decoder):
    def __init__(
            self, 
            out_channels=1, 
            num_classes=10, 
            emb_dim=32, 
            layers_args=[{ 'in_channels': 256,'out_channels': 128,'upsample': True }, { 'in_channels': 128,'out_channels': 64,'upsample': True }, { 'in_channels': 64,'out_channels': 64,'upsample': False }]):
        super().__init__(out_channels, layers_args)
        
        self.emb = nn.Embedding(num_embeddings=num_classes, embedding_dim=emb_dim)
        self.first_conv = nn.Conv2d(in_channels=layers_args[0]['in_channels']+emb_dim, out_channels=layers_args[0]['in_channels'], kernel_size=1, stride=1)
    
    def forward(self, x, label):
        emb = self.emb(label)[:,:,None,None].expand(-1,-1,x.shape[2], x.shape[3])
        x = self.first_conv(torch.cat([x,emb], dim=1))
        return super().forward(x)


class VAE(nn.Module):
    def __init__(self, z_dim, num_classes, emb_dim, encoder_layers, decoder_layers, l2_weight, l1_weight, kl_weight):
        super().__init__()
        self.z_dim = z_dim
        self.num_classes = num_classes
        self.weights = {"l2": l2_weight, "l1": l1_weight, "kl": kl_weight}
        self.encoder = ConditionalEncoder(num_classes=num_classes, emb_dim=emb_dim, layers_args=encoder_layers)
        self.decoder = ConditionalDecoder(num_classes=num_classes, emb_dim=emb_dim, layers_args=decoder_layers)
        # latent grid shape follows from the encoder: last channels, 28 / 2^(number of downsamples)
        c = encoder_layers[-1]['out_channels']
        self.grid = 28 // 2 ** sum(l['downsample'] for l in encoder_layers)
        self.to_latent = nn.Linear(c*self.grid*self.grid, 2*z_dim)
        self.from_latent = nn.Linear(z_dim, c*self.grid*self.grid)

    def compute_kl_loss(self, mu, logvar):
        kl = (-0.5 * (1 + logvar - mu**2 - logvar.exp())).sum(dim=1).mean()
        return kl
    
    def compute_loss(self, recon, mu, logvar, gt):
        l2_recon_loss = ((recon - gt)**2).sum(dim=(1,2,3)).mean() # SUM over spatial dims and MEAN over batch 
        l1_recon_loss = torch.abs(recon-gt).sum(dim=(1,2,3)).mean() # SUM over spatial dims and MEAN over batch 
        kl_loss = self.compute_kl_loss(mu, logvar)
        w = self.weights
        loss = w["l2"]*l2_recon_loss + w["l1"]*l1_recon_loss + w["kl"]*kl_loss
        return {"loss" : loss, 'l2_loss':l2_recon_loss, 'l1_loss':l1_recon_loss, 'kl_loss':kl_loss}

    def map_to_latent(self, x):
        x_flat = rearrange(x, 'B C N M -> B (N M C)')
        mu, logvar = self.to_latent(x_flat).chunk(2,dim=1)
        z_flat = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        z = rearrange(self.from_latent(z_flat), 'B (N M C) -> B C N M', N=self.grid, M=self.grid)
        return z, mu, logvar
    
    def forward(self, x, label):
        # encode
        enc = self.encoder(x, label)

        z, mu, logvar = self.map_to_latent(enc)
        
        # decode
        recon = torch.sigmoid(self.decoder(z, label))

        # compute loss
        loss = self.compute_loss(recon, mu, logvar, x)
        return loss


    def sample(self, n, label=None):
        device = next(self.parameters()).device
        z_flat = torch.randn(n, self.z_dim, device=device)
        if label is None:
            label = torch.randint(0, self.num_classes, (n,), device=device)
        z = rearrange(self.from_latent(z_flat), 'B (N M C) -> B C N M', N=self.grid, M=self.grid)
        samples = torch.sigmoid(self.decoder(z, label))
        return samples, label