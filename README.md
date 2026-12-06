# image-gen-models

This repo is an attempt to implement different generative algorithms in PyTorch from scratch - for practive and deeper understanding. For the sake of simplicity and speed, I am applying the models to conditional digit-image generation, using mnist. 

Model implementations live under `models/`. Model configs are under `configs/`. You can start a training run with `python train.py configs/{some_config}.yaml`.

Model checkpoints and configs are saved automatically under `config.out_dir/config.name`, by default `runs/{model_name}` (you can change these defaults from the config). The trainer class takes care of tensorboard logging, so you can monitor an experiment by running `tensorboard --logdir runs/`. In tensorboard you can also see how sample generation progresses throughout training.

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
samples, labels = model.sample(n=100) # samples: [100, 1, 28, 28] (sampled images)
```

### Flow-Matching Model

A ResNet-based Flow-Matching Model that operates directly on image patches. 

During training, given an image $x$, we sample a time variable $t \in [0,1]$ and noise $z \sim N(0,1)$. We calculate $x_t = x * t + z * (1-t) $. The model is trained to predict $x$ conditioned on $x_t$, $t$ and the label $\in[0,9]$. The Network consists of ResNet layers, each one of which is followed by Adaptive Layer normalization to apply conditioning on $t$ and the label. Having predicted $\hat x$ we can estimate the velocity at $t$ as $u_t = \frac{\hat x - x_t}{1-t}$. This is a velocity field that converts noise into data

During sampling, we start with pure Gaussian noise and a predifined number of steps $n$. We split the interval between 0 and 1 into $n$ evenly spaced steps $t_i$. Then, we iteratively compute $u_t$ using the network and then $x_{t+1} = x_t + u_t \Delta t $, where $\Delta t = \frac{1}{n}$. This sampling procedure converts the initial noise into a sample from the training data distribution, so at the final step, $x_1$ is an image of the desired digit.

In python the model can be used like this:

```py
from models.flow_matching import FlowMatchingModel

fm_model = FlowMatchingModel(
    net='resnet', 
    dim=256, 
    n_layers=4, 
    num_classes=10, # mnist classes 
    img_size=28, 
    patch_size=4, # images are spatially from [28,28] -> [28/4, 28/4] = [7,7]
    n_steps=10 # number of steps during generation 
)

# training 
for x in dloader: # x : [B, 1, 28, 28] (mnist images)
    loss_dict = model(x)
    ...

# sampling
samples, labels = model.sample(n=100, n_steps=5) # samples: [100, 1, 28, 28] (sampled images), n_steps overrides fm_model.n_steps
```

### Discrete VAEs
A Discrete VAE creates a mapping between Pixel Space (the space of natural images) and a discrete codebook. Thus, using it, we can represent an image $x \in R^{1 \times N \times N}$ as a flat sequence of indices $ C \in \{0, K\}^{m * m}$. N is the spatial dimension of the (square) images, K is the size of the codebook and m is the downsampled spatial dimension of the image latent representation. Discrete VAEs don't constitute generative models on their own, but their flat, compact, discete representation provides a nice interface, to model image generation through discrete priors, like transformers. A discrete VAE's operation can be summarized, in high-level as follows:

```
input x # [B, 1, 28, 28]
enc = Encoder(x) # [B, 128, 7, 7]
quantized, codes = Quantizer(enc) # quantized: [B, 128, 7, 7], codes: [B, 7*7, 1]
recon = Decoder(quantized) # [B, 1, 28, 28]
```

I have implemented two popular alternatives of this model family, the VQ-VAE (Vector Quantization VAE) and the FSQ-VAE (Finite Scalar Quantization VAE). The two model classes are in `models.vq_vae.VQVAE` and `models.vq_vae.FSQVAE` respectively. You can train them with:
`python train.py --config configs/{vq_vae.yaml or fsq_vae.yaml}`.