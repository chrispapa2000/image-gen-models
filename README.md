# image-gen-models

This repo is an attempt to implement different generative algorithms in PyTorch from scratch - for practive and deeper understanding. For the sake of simplicity and speed, I am applying the models to conditional digit-image generation, using mnist. 

Model implementations live under `models/`. Model configs are under `configs/`. You can start a training run with `python train.py configs/{some_config}.yaml`.

Model checkpoints and configs are saved automatically under `config.out_dir/config.name`, by default `runs/{model_name}` (you can change these defaults from the config). The trainer class take care of tensorboard logging, so you can monitor an experiment by running `tensorboard --logdir runs/`. In tensorboard you can also see how sample generation progresses throughout training.

## Implemented Models
### Variational Autoencoder (VAE)

The Architecture consists of a ResNet Encoder and a ResNet Decoder. The Encoder downsamples the spatial dimensions of the input image, while increasing the channels of the representation: 
```
input: x, label # x: [B, 1, 28, 28], label: [B]
enc = Encoder(x, label) # [B, 256, 7, 7]
```
In between the encoder and the decoder, there is a projection layer that produces `mu` and `sigma` parameters of a Gaussian distribution, from the encoder's output. A latent `z` is them sampled from the Gaussian, mentioned above.

Finally, the Decoder reconstructs the image, using the latent and the label:
```
recon = Decoder(z, label)
```

In python you can use the model as shown below:
```py
import torch
from models.vae import VAE

model = VAE(
    z_dim=16, 
    num_classes=10, 
    emb_dim=128, 
    encoder_layers=..., 
    decoder_layers=...,
    l2_weight=1.0, 
    l1_weight=1.0, 
    kl_weight=0.9
)

# training 
for x in dloader: # x : [B, 1, 28, 28] (mnist images)
    loss_dict = model(x)
    ...

# sampling
samples, labels = model.sample(n=10) # samples: [10, 1, 28, 28] (sampled images)
```