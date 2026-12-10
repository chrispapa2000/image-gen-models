# image-gen-models

This repo is an attempt to implement different generative architectures and algorithms, from scratch, only using basic PyTorch layers, for practive and deeper understanding. For the sake of simplicity and speed, I am applying the models to conditional digit-image generation, using mnist. 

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

model = FlowMatchingModel(
    net='resnet', 
    dim=256, 
    n_layers=4, 
    num_classes=10, # mnist classes 
    img_size=28, 
    patch_size=4, # images are downsampled spatially from [28,28] -> [28/4, 28/4] = [7,7]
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

### Causal Transformer

A Causal Transformer can be applied to predict a discrete sequence autoregressively; most commonly text streams in modern LLMs. However we can use a Discrete VAE to convert an image to a sequence of discrete symbols and then apply Causal Transformers to image generation as well. This works as follows:

- An image $x \in R^{1 \times N \times N}$ is converted to a sequence of codes through the Discrete VAE: $C = Quantize(x) \in \{0,K\}^l, l=m*m$, where $p_{\theta}$ represents the 
Transformer.
- The Transformer is applied to model $C$ through next-token-prediction: $\hat c \sim p_{\theta}(C_i |C_{j<i}, label)$.
- A code sequence produced through the transformer can be decoded into an image, with the discrete VAE's decoder: $\hat x = Decoder(q_{\hat c})$, where $q_{\hat c}$ is the quantized latent that corresponds to the sampled code sequence $\hat c$.

To use this method, you need to train a discrete VAE first (either a VQ-VAE or an FSQ-VAE). having trained one, for example under `runs/fsq_vae`, you can use a causal transformer as follows:

```py
from models.transformers import CausalTransformer

model = CausalTransformer(
    n_embeds=27, # must match the codebook size of the discrete vae 
    dim=128, # transformer dimension 
    hidden_dim=256, # feed-forward layer hidden dim 
    n_heads=4, # attention heads 
    n_layers=6, # transformer layers 
    seq_len=49, # 7 * 7  
    dvae_dir='runs/fsq_vae', # output dir of the discrete vae training  
    num_classes=10 # mnist classes
)

# training 
for x in dloader: # x : [B, 1, 28, 28] (mnist images)
    loss_dict = model(x)
    ...

# sampling
samples, labels = model.sample(n=100, temp=0.5) # samples: [100, 1, 28, 28] (sampled images), temp is the temperature parameter to use when converting logits to probabilities -> probs = (logits / temp).softmax(dim=-1) 
```

### Masked Generative Transformer

A Masked Generative Transformer models image synthesis as a discrete sequence generation, like the Causal Transformer. However the sequence is generated in a non-causal manner. As in the case of the Causal Transformer, it predict the image codes $C$ produced by a Discrete VAE.

During training, given the image codes $C = \{C_i, i=1,...,l\}$ and a random mask $M = \{0,1\}^l$, we create $C_M$, by masking out positions $C_i$ where $M_i=1$. The Masked Generative Transformer $p_{\theta}$ is trained to predict the masked codes, given the unmasked ones. Mathematically, we optimize to find $p* = argmax_{\theta}\{logp_{\theta}(C_i | C_M, M_i=1 )\}$.

At inference, we start with all codes masked out and a predifined number of timesteps. Then, at each timestep, we predict a token $\hat C_i$ at all masked positions. Each one of this tokens is sampled with a probability $P_i$ according to the output distribution of the model, at this position. We treat the probabilities as confidence scores, we keep the most confident tokens unmasked and remask the remaining ones, to predict in a future timestep. The number of tokens to unmask at each timestep can be fixed (uniformely split between timesteps) or defined by some schedule. In this project I am using  a cosine schedule, that unmasks fewer tokens at the beginning of generation and increases the rate of unmasking at the end. 

The above algorithm closely follows the techniques proposed in [MaskGIT](https://arxiv.org/pdf/2202.04200).

As in the case of the Causal Transformer, to use this model, you need to train a discrete VAE first (either a VQ-VAE or an FSQ-VAE). having trained one, for example under `runs/fsq_vae`, you can use the Masked Generative Transformer as follows:

```py
from models.transformers import MaskedTransformer

model = MaskedTransformer(
    n_embeds=27, # must match the codebook size of the discrete vae 
    dim=128, # transformer dimension 
    hidden_dim=256, # feed-forward layer hidden dim 
    n_heads=4, # attention heads 
    n_layers=6, # transformer layers 
    seq_len=49, # 7 * 7  
    dvae_dir='runs/fsq_vae', # output dir of the discrete vae training  
    num_classes=10 # mnist classes
)

# training 
for x in dloader: # x : [B, 1, 28, 28] (mnist images)
    loss_dict = model(x)
    ...

# sampling
samples, labels = model.sample(n=100, n_timesteps=5) # samples: [100, 1, 28, 28] 
```

## Sampling and Results

After training a model you can sample images with: 
```bash
python sample.py runs/{model_dir}
```
Here are some generated images from the implemented generative algorithms:

| VAE | Flow-Matching Resnet | Causal Transformer | Masked Generative Transformer |
|-----|----------------------|--------------------|-------------------------------|
|<img src="samples/cvae_kl0.9/grid.png" width="200">|<img src="samples/flow_matching/grid.png" width="200">|<img src="samples/causal_transformer/grid.png" width="200">|<img src="samples/masked_transformer/grid.png" width="200">|    