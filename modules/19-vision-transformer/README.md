# Module 19: Vision Transformer

> **Landmark paper:** Alexey Dosovitskiy et al. (2020), [*An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*](https://arxiv.org/abs/2010.11929), ICLR 2021

**The story.** For a decade, "vision" meant "convolutions". CNNs have built-in assumptions (locality, translation equivariance) that help when data is scarce. The ViT authors tested what happens with almost no built-in assumptions: cut the image into 16×16 patches, treat each patch as a token, and feed the sequence to a plain Transformer encoder. On small datasets it lost to ResNets. Pretrained on enough data, it won, and it unified vision and language under one architecture. That unification is what makes modules 22 and 23 possible.

**Prerequisites:** 12, 13.
**Toolbox:** PyTorch per the earn-it rule (your module 13 attention / `F.scaled_dot_product_attention` are now unlocked). `torchvision.transforms` for crop/flip (you built those in 12). `timm` weights only, for comparison.

## Learning path (basic → advanced)

1. **Images as sequences:** patchify → linear projection (a strided conv is the same thing; prove it).
2. **The `[CLS]` token** vs mean pooling.
3. **Learned 1-D position embeddings** for a 2-D grid, and interpolating them for new resolutions.
4. **Inductive bias:** what a CNN assumes that a ViT has to learn from data.
5. **Data hunger:** why ViT needs pretraining or heavy augmentation and regularisation at small scale.
6. **Training recipes for small data:** RandAugment, Mixup/CutMix, label smoothing, stochastic depth, AdamW + cosine.
7. **Model scaling:** ViT-Ti/S/B/L and patch size vs sequence length vs compute.
8. **What ViTs learn:** attention distance per layer, position-embedding similarity, attention maps.
9. **Fine-tuning at higher resolution.**

## Reading the paper

- Pass 1: abstract, **Figure 1**, and the main results table vs ResNets (BiT).
- Pass 2: **section 3.1 (Vision Transformer)**, with equations 1–4 written out as tensor shapes; 3.2 (fine-tuning and higher resolution); the model-variants table.
- Pass 3: **section 4.5 (inspecting ViT)**: position-embedding similarity, mean attention distance, attention maps. You'll reproduce these.

## Additional resources

- Touvron et al. (2020), [*Training Data-Efficient Image Transformers & Distillation through Attention*](https://arxiv.org/abs/2012.12877) (DeiT, ViT without giant data).
- Steiner et al. (2021), [*How to Train Your ViT? Data, Augmentation, and Regularization in Vision Transformers*](https://arxiv.org/abs/2106.10270)
- Beyer, Zhai & Kolesnikov (2022), [*Better Plain ViT Baselines for ImageNet-1k*](https://arxiv.org/abs/2205.01580)
- He et al. (2021), [*Masked Autoencoders Are Scalable Vision Learners*](https://arxiv.org/abs/2111.06377) (MAE).
- Liu et al. (2022), [*A ConvNet for the 2020s*](https://arxiv.org/abs/2201.03545) (ConvNeXt, the CNN strikes back).

## Exercises

| File | You build |
|---|---|
| `vit.py` | `PatchEmbed`, ViT encoder (pre-norm), `[CLS]` head, position-embedding interpolation |
| `augment.py` | Mixup/CutMix and label smoothing (RandAugment from torchvision is allowed) |
| `train.py` | CIFAR-10 training with AdamW + warmup-cosine |
| `inspect_vit.py` | Position-embedding similarity, mean attention distance, attention rollout |

## Graduation challenge

- [ ] `PatchEmbed` via reshape + linear equals `PatchEmbed` via a strided `Conv2d` with copied weights, to `1e-6`.
- [ ] A small ViT trained **from scratch** on CIFAR-10 (patch 4, ~6 layers) reaches **≥ 80%** test accuracy.
- [ ] Ablation: ViT with and without strong augmentation, next to your module 12 ResNet-20 at a similar parameter count. Discuss inductive bias with your numbers.
- [ ] Reproduce the paper's **position-embedding similarity** grid and **mean attention distance vs layer** plot for your model.
- [ ] Load pretrained ViT-B/16 weights (e.g. from `timm`) into **your** `ViT`, and get matching ImageNet predictions on 5 photos of your own.

## Feynman checks

1. Why is a patch embedding the same thing as a strided convolution?
2. What does a CNN "know" before training that a ViT doesn't?
3. Why does ViT lose to ResNet on small data but win on large data?
4. How do you reuse position embeddings at a higher resolution?

## Stretch

- Pretrain with MAE on CIFAR-10 (or STL-10 unlabeled), then fine-tune. Beat your from-scratch number.
- DeiT-style distillation from your ResNet teacher.
