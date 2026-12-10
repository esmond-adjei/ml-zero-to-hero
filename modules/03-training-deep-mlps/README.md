# Module 03: Training deep MLPs

> **Landmark paper:** Xavier Glorot & Yoshua Bengio (2010), [*Understanding the Difficulty of Training Deep Feedforward Neural Networks*](https://proceedings.mlr.press/v9/glorot10a/glorot10a.pdf), AISTATS

**The story.** For years, deep networks "just didn't train". Glorot and Bengio opened the black box. They plotted activations and gradients layer by layer and showed that sigmoid units saturate, and that badly scaled initial weights make signals explode or vanish. Their fix, a carefully scaled initialisation, is still the default today. In this module you turn your scalar engine into a **tensor** engine, so you can train real networks on MNIST, and you diagnose deep networks the way the paper does.

**Prerequisites:** 02.
**Toolbox:** `numpy`, `matplotlib`, your `forge`.

## Learning path (basic → advanced)

1. **From scalars to tensors:** the same autograd idea, with every node holding an `ndarray`.
2. **Matrix-calculus backward rules:** matmul, sum/mean along axes, element-wise ops. Derive each by hand with module 00's tools.
3. **Broadcasting in backward:** the gradient of a broadcast op must be summed back to the original shape ("unbroadcast").
4. **Layers as modules:** `Linear`, activations, `Sequential`; parameters; the forward/backward contract.
5. **Softmax + cross-entropy as one fused op:** numerical stability, and why the fused gradient is so simple.
6. **Activations:** sigmoid, tanh, ReLU, and saturation and dead units.
7. **Initialisation:** variance of a sum of random variables → Xavier/Glorot (fan-in + fan-out) and He/Kaiming (ReLU).
8. **Diagnosing training:** per-layer histograms of activations and gradients, update-to-weight ratio, the "overfit one batch" sanity check.
9. **The training recipe:** baseline first, one change at a time, plot everything.

## Reading the paper

- Pass 1: abstract, the experimental setup, the conclusions.
- Pass 2: the sections on activation saturation with sigmoid vs tanh vs softsign, and the variance analysis that leads to **normalised initialisation**. Derive the variance formula yourself.
- Pass 3: reproduce their per-layer activation/gradient histograms with your own network (graduation).

> *The qualities that in my experience correlate most strongly to success in deep learning are patience and attention to detail.*
>
> Andrej Karpathy, "A Recipe for Training Neural Networks", 2019

## Additional resources

- He et al. (2015), [*Delving Deep into Rectifiers*](https://arxiv.org/abs/1502.01852), section 2.2 (He/Kaiming initialisation).
- CS231n, [Neural Networks Part 1](https://cs231n.github.io/neural-networks-1/) & [Part 2](https://cs231n.github.io/neural-networks-2/) (data preprocessing, initialisation).
- Andrej Karpathy, [*A Recipe for Training Neural Networks*](https://karpathy.github.io/2019/04/25/recipe/)
- Karpathy, [*Building makemore Part 3: Activations & Gradients, BatchNorm*](https://www.youtube.com/watch?v=P6sfmUTpUmc) (the diagnostics part; watch, then close).
- UDL ch. 7 (gradients and initialisation).

## Exercises

| File | You build |
|---|---|
| `forge/tensor.py` | **Library**: `Tensor` autograd over NumPy arrays |
| `forge/nn.py` | **Library**: `Module`, `Linear`, `ReLU`, `Tanh`, `Sigmoid`, `Sequential` |
| `forge/losses.py` | **Library**: `log_softmax`, `cross_entropy`, `mse` |
| `forge/init.py` | **Library**: Xavier and Kaiming initialisers |
| `diagnostics.py` | Per-layer activation/gradient statistics and histograms |
| `train_mnist.py` | Training/evaluation loop for MNIST |

## Graduation challenge

- [ ] Every `Tensor` op (including broadcast add, matmul, sum with `axis`, `log_softmax`) passes gradcheck with `rel_error < 1e-6`.
- [ ] You can overfit a single batch of 32 MNIST images to ~0 loss (the sanity check).
- [ ] A 784 → 256 → 128 → 10 ReLU MLP reaches **≥ 97.5%** MNIST test accuracy.
- [ ] Paper reproduction: a 5-hidden-layer **tanh** net trained twice, with naive `N(0, 0.01²)` init and with Glorot init. You plot per-layer activation and gradient histograms for both, and you can explain the difference.
- [ ] Your training is fast: one MNIST epoch with batch size 128 in under ~10 s on a laptop CPU.

## Feynman checks

1. Why does the gradient of a broadcast add have to be summed? Over which axes?
2. Derive the gradient of softmax + cross-entropy with respect to the logits. Why is it so clean?
3. Where does the `2 / (fan_in + fan_out)` in Glorot init come from?
4. Why does ReLU need a different init from tanh?

## Stretch

- Add `LeakyReLU` and `GELU`. Compare dead-unit fractions with ReLU.
- Add a `no_grad` context manager to `forge` so evaluation doesn't build a graph.
