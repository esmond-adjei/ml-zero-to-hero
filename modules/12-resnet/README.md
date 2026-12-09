# Module 12: Deep residual networks

> **Landmark paper:** Kaiming He, Xiangyu Zhang, Shaoqing Ren & Jian Sun (2015), [*Deep Residual Learning for Image Recognition*](https://arxiv.org/abs/1512.03385), CVPR 2016

**The story.** After AlexNet (2012) and VGG (2014), "deeper is better" was the rule, until it wasn't. A 56-layer plain network had **higher training error** than a 20-layer one. That isn't overfitting; the deeper network is simply harder to optimise. He et al.'s fix fits in one line: `y = F(x) + x`. Let each block learn a *residual* on top of the identity. They trained 152 layers on ImageNet and over 1,000 on CIFAR-10, and won ImageNet 2015. The skip connection is now everywhere, including inside every transformer block. In this module you reproduce the paper's CIFAR-10 experiments.

**Prerequisites:** 11.
**Toolbox:** PyTorch (per the earn-it rule), `torchvision.datasets` for download only. A GPU helps (Colab/Kaggle).

## Learning path (basic → advanced)

1. **The ImageNet era:** AlexNet → VGG. What changed: ReLU, GPUs, dropout, data augmentation, depth.
2. **Conv building blocks in PyTorch:** `Conv2d` + `BatchNorm2d` + `ReLU`; "same" padding; downsampling with stride.
3. **The degradation problem:** deeper plain nets train *worse*. Distinguish it from overfitting and from vanishing gradients.
4. **Residual learning:** identity shortcuts; why learning `F(x) = 0` is easy.
5. **Shortcut options A/B/C** for dimension changes (zero-pad vs projection).
6. **Bottleneck blocks** (1×1 → 3×3 → 1×1) for the deep ImageNet models.
7. **CIFAR-10 data pipeline:** per-channel normalisation, random crop with padding, horizontal flip.
8. **Training recipe:** SGD + momentum, weight decay, step LR schedule. Read it from the paper.
9. **Why it works, later views:** ensembles of shallow paths, gradient flow, loss-landscape smoothing.

## Reading the paper

- Pass 1: abstract, **Figure 1** (the degradation problem), **Figure 2** (the residual block).
- Pass 2: **section 3** (residual learning, identity mappings, network architectures), then **section 4.2** (CIFAR-10): the exact architecture (6n + 2 layers), the training recipe, and the plain-vs-residual figures.
- Pass 3: read the analysis of layer responses (standard deviations of layer outputs) and reproduce it.

## Additional resources

- Krizhevsky, Sutskever & Hinton (2012), [*ImageNet Classification with Deep Convolutional Neural Networks*](https://proceedings.neurips.cc/paper_files/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf) (AlexNet).
- Simonyan & Zisserman (2014), [*Very Deep Convolutional Networks for Large-Scale Image Recognition*](https://arxiv.org/abs/1409.1556) (VGG).
- He et al. (2016), [*Identity Mappings in Deep Residual Networks*](https://arxiv.org/abs/1603.05027) (pre-activation ResNets).
- Veit, Wilber & Belongie (2016), [*Residual Networks Behave Like Ensembles of Relatively Shallow Networks*](https://arxiv.org/abs/1605.06431)
- Li et al. (2017), [*Visualizing the Loss Landscape of Neural Nets*](https://arxiv.org/abs/1712.09913)
- UDL ch. 11 (residual networks).

## Data

CIFAR-10 (python version). Write your own loader for the pickled batches. You may use `torchvision.datasets.CIFAR10` only after yours works.

## Exercises

| File | You build |
|---|---|
| `cifar.py` | CIFAR-10 pickle loader, normalisation, crop + flip augmentation as tensor ops |
| `resnet.py` | `BasicBlock`, `PlainBlock`, CIFAR ResNet/PlainNet of depth 6n + 2 |
| `train.py` | The paper's CIFAR training recipe |
| `analysis.py` | Layer-response standard deviations, training-curve plots |

## Graduation challenge

- [ ] Reproduce **Figure 1**'s phenomenon: plain-20 vs plain-56 (or plain-32 if compute is tight). The deeper plain net has *higher* training error.
- [ ] Residual versions of the same depths: the deeper one is now *better*.
- [ ] **ResNet-20 reaches ≥ 91% CIFAR-10 test accuracy** (the paper reports 91.25%).
- [ ] Ablation: no augmentation vs augmentation, in one table.
- [ ] Layer-response plot (std of each block's residual output) for plain vs ResNet, as in the paper's analysis section.

## Feynman checks

1. Why is the degradation problem **not** overfitting? What evidence shows it?
2. Why is it easier to learn `F(x) = 0` than `H(x) = x`?
3. What do you do when a shortcut has to change the number of channels or the resolution?
4. Where else in this curriculum will residual connections appear?

## Stretch

- Pre-activation ResNet (He et al. 2016). Compare at depth 110.
- Use 1-cycle LR or cosine schedule plus label smoothing, and see how high you can push ResNet-20.
