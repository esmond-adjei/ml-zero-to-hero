# Module 21: Diffusion models

> **Landmark paper:** Jonathan Ho, Ajay Jain & Pieter Abbeel (2020), [*Denoising Diffusion Probabilistic Models*](https://arxiv.org/abs/2006.11239), NeurIPS

**The story.** Destroying an image is easy: add a little Gaussian noise, a thousand times, until only static is left. DDPM trains a network to **undo one step** of that destruction, which in practice means predicting the noise that was added. Start from pure static, apply the network a thousand times, and a brand-new image appears. The training objective is almost embarrassingly simple: mean-squared error on noise. The samples beat GANs on quality and diversity. Add text conditioning and a VAE latent space and you have Stable Diffusion. In this module you build DDPM end to end, including the U-Net.

**Prerequisites:** 12 (residual blocks), 13 (attention), 20 (ELBO thinking).
**Toolbox:** PyTorch per the earn-it rule. `diffusers` is **locked**; you may load its weights only for the optional comparison.

## Learning path (basic → advanced)

1. **The forward process:** a fixed Markov chain of Gaussian noising; the variance schedule βₜ.
2. **The closed-form jump** q(xₜ | x₀) via ᾱₜ. Derive it; it makes training cheap.
3. **The reverse process:** learned Gaussian steps p_θ(xₜ₋₁ | xₜ).
4. **From the ELBO to "predict the noise":** the simplified loss and why it works.
5. **The sampler:** ancestral sampling, step by step.
6. **The denoiser architecture:** U-Net (skip connections across resolutions), sinusoidal **time embeddings**, ResBlocks, self-attention at low resolution, GroupNorm.
7. **Schedules:** linear vs cosine noise schedules.
8. **Faster sampling with DDIM:** deterministic, fewer steps.
9. **Conditioning:** class-conditional models and **classifier-free guidance**.
10. **Latent diffusion** (conceptually): diffuse in a VAE's latent space (module 20 + this module = Stable Diffusion).

## Reading the paper

- Pass 1: abstract, **Figure 2** (the graphical model), the sample figures.
- Pass 2: **section 2 (background)** and **section 3 (diffusion models and denoising autoencoders)**, ending in the simplified objective. **Algorithm 1 (training)** and **Algorithm 2 (sampling)** are your spec.
- Pass 3: the progressive-generation and interpolation figures, and **appendix B** (U-Net details).

## Additional resources

- Lilian Weng, [*What are Diffusion Models?*](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/)
- Calvin Luo (2022), [*Understanding Diffusion Models: A Unified Perspective*](https://arxiv.org/abs/2208.11970): the derivations, slowly.
- Ronneberger et al. (2015), [*U-Net*](https://arxiv.org/abs/1505.04597)
- Song, Meng & Ermon (2020), [*Denoising Diffusion Implicit Models*](https://arxiv.org/abs/2010.02502) (DDIM).
- Nichol & Dhariwal (2021), [*Improved DDPM*](https://arxiv.org/abs/2102.09672) (cosine schedule).
- Ho & Salimans (2022), [*Classifier-Free Diffusion Guidance*](https://arxiv.org/abs/2207.12598)
- Rombach et al. (2021), [*High-Resolution Image Synthesis with Latent Diffusion Models*](https://arxiv.org/abs/2112.10752) (Stable Diffusion).
- UDL ch. 18 (diffusion models).

## Data

MNIST or Fashion-MNIST (28×28, fast), then CIFAR-10 (32×32) if you have GPU time.

## Exercises

| File | You build |
|---|---|
| `schedule.py` | β schedules, precomputed ᾱ terms, `q_sample` |
| `unet.py` | Time embedding, ResBlock with time conditioning, attention block, small U-Net |
| `ddpm.py` | Training loss (Algorithm 1), ancestral sampler (Algorithm 2), DDIM sampler |
| `guidance.py` | Class conditioning with label dropout, classifier-free guidance at sampling |

> *It's gonna take a while. It's normal to take a while. You've just gotta fight your way through.*
>
> Ira Glass, on the gap between taste and skill, 2009

## Graduation challenge

- [ ] Forward-process check: a strip of one image at t = 0, 100, …, 1000. The empirical mean/variance of `q_sample` at a fixed t matches the closed form.
- [ ] Unconditional DDPM on (Fashion-)MNIST: a 64-sample grid that's clearly recognisable, plus a "denoising film strip" of one sample from t = T to 0.
- [ ] DDIM with 50 steps gives comparable samples to 1,000-step DDPM. Report wall-clock for both.
- [ ] Class-conditional model with classifier-free guidance: a grid of digits 0–9 (rows) at guidance scales {0, 1, 3, 7} (columns). Discuss the diversity–fidelity trade-off.
- [ ] Linear vs cosine schedule: show the noised images over t for both, and explain the difference.

## Feynman checks

1. Why can you jump straight to any timestep t during training?
2. Why does predicting the noise ε work as a training target?
3. Why does the denoiser need to know t?
4. What does classifier-free guidance do with the conditional and unconditional predictions?
5. Why do latent diffusion models run diffusion in a VAE's latent space?

## Stretch

- CIFAR-10 at 32×32 and an FID estimate (using a pretrained Inception for evaluation only).
- Latent diffusion: train your module 20 VAE (convolutional) on CIFAR, then diffuse in its latent space.
