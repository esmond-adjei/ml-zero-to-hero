# Module 20: Variational autoencoders

> **Landmark paper:** Diederik Kingma & Max Welling (2013), [*Auto-Encoding Variational Bayes*](https://arxiv.org/abs/1312.6114), ICLR 2014

**The story.** So far every model has *recognised* things. Generative models go the other way: they learn the distribution of the data well enough to produce **new** samples. Kingma & Welling (yes, the Kingma of Adam) found a way to train a deep latent-variable model with ordinary backprop. The trick was to rewrite a random sample as a deterministic function of noise (the **reparameterisation trick**), so gradients flow through it. The VAE's encoder–latent–decoder shape lives on inside Stable Diffusion, which runs diffusion in a VAE's latent space. That's where module 21 is heading.

**Prerequisites:** 11 (and the probability from 00). 19 is not required.
**Toolbox:** PyTorch per the earn-it rule.

## Learning path (basic → advanced)

1. **Generative vs discriminative models:** what "learn p(x)" means.
2. **Plain autoencoders:** bottlenecks, reconstruction loss, and why their latent space is bad for sampling.
3. **Latent-variable models:** p(x) = ∫ p(x|z) p(z) dz and why it's intractable.
4. **Variational inference:** approximate posterior q(z|x); derive the **ELBO** via Jensen's inequality *and* via KL.
5. **The reparameterisation trick:** z = μ + σ ⊙ ε. Why you can't backprop through sampling otherwise.
6. **Closed-form Gaussian KL** (derive it).
7. **Likelihood choices:** Bernoulli (BCE) vs Gaussian (MSE) decoders, and the blur that comes with each.
8. **β-VAE and disentanglement;** posterior collapse.
9. **The latent space:** interpolation, arithmetic, 2-D manifold maps.
10. **Discrete latents (VQ-VAE)** as a bridge to image tokens, conceptually.

## Reading the paper

- Pass 1: abstract, the graphical-model figure, the MNIST/Frey Face results.
- Pass 2: **section 2**: the problem setup, the variational bound, **2.3 (the SGVB estimator)**, **2.4 (the reparameterisation trick)**. Then **appendix B** (the Gaussian KL solution, which you'll derive yourself first) and **appendix C** (the MLP encoders/decoders).
- Pass 3: the learned-manifold visualisations. You'll reproduce them.

## Additional resources

- Carl Doersch (2016), [*Tutorial on Variational Autoencoders*](https://arxiv.org/abs/1606.05908)
- Kingma & Welling (2019), [*An Introduction to Variational Autoencoders*](https://arxiv.org/abs/1906.02691)
- Lilian Weng, [*From Autoencoder to Beta-VAE*](https://lilianweng.github.io/posts/2018-08-12-vae/)
- Goodfellow et al. (2014), [*Generative Adversarial Networks*](https://arxiv.org/abs/1406.2661): the other generative family of the era.
- van den Oord et al. (2017), [*Neural Discrete Representation Learning*](https://arxiv.org/abs/1711.00937) (VQ-VAE).
- UDL ch. 17 (VAEs) and ch. 15 (GANs).

> *Essentially, all models are wrong, but some are useful.*
>
> George E. P. Box, Empirical Model-Building and Response Surfaces, 1987

## Data

MNIST, then Fashion-MNIST.

## Exercises

| File | You build |
|---|---|
| `autoencoder.py` | Plain (deterministic) autoencoder baseline |
| `vae.py` | Encoder → (μ, log σ²), reparameterise, decoder, ELBO, sampling |
| `latent_tools.py` | 2-D manifold grid, interpolation, latent scatter plots |

## Graduation challenge

- [ ] Your closed-form Gaussian KL matches a Monte-Carlo estimate (10⁵ samples) to within 1%.
- [ ] VAE on MNIST with a **2-D** latent: a scatter of test-set μ coloured by label, and a 20×20 decoded manifold grid (the paper's visualisation).
- [ ] VAE with a 16–32-D latent on Fashion-MNIST: samples from the prior look like clothing, and you report the test ELBO.
- [ ] Autoencoder vs VAE: decode random latent vectors from both and show why the VAE's latent space is sample-able.
- [ ] β sweep (β ∈ {0.5, 1, 4}): reconstructions vs samples, and notes on the trade-off.

## Feynman checks

1. Why can't you backprop through `z ~ N(μ, σ²)` directly, and how does reparameterisation fix it?
2. What two terms make up the ELBO, and what does each one pull towards?
3. Why are VAE samples blurry?
4. What is posterior collapse?

## Stretch

- A small DCGAN on Fashion-MNIST; compare sample sharpness and training stability with your VAE.
- A VQ-VAE with a 512-entry codebook; inspect codebook usage.
