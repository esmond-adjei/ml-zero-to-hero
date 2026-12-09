# Module 10: CNNs from scratch

> **Landmark paper:** Yann LeCun, Léon Bottou, Yoshua Bengio & Patrick Haffner (1998), [*Gradient-Based Learning Applied to Document Recognition*](http://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf), Proceedings of the IEEE ([DOI](https://doi.org/10.1109/5.726791))

**The story.** An MLP treats a 28×28 image as 784 unrelated numbers. Shift a digit one pixel and, to the MLP, it's a different input. Convolutional networks build in two facts about images: nearby pixels matter together (**local receptive fields**), and a feature detector useful in one place is useful everywhere (**weight sharing**). LeNet-5 read millions of US bank cheques in the late 1990s. In this module you build convolution from loops, make it fast with `im2col`, and train LeNet-5. This is the last big thing you build on your own NumPy library.

**Prerequisites:** 05 (08–09 not required).
**Toolbox:** `numpy`, `matplotlib`, your `forge`.

## Learning path (basic → advanced)

1. **Convolution (really cross-correlation)** in 1-D, then 2-D, by hand on paper.
2. **Kernel size, stride, padding** and the output-size formula.
3. **Multiple input and output channels:** tensor shapes `(N, C, H, W)` and `(F, C, KH, KW)`.
4. **Pooling:** max and average; translation invariance.
5. **Receptive fields:** how they grow with depth.
6. **Backward pass of convolution:** it's another convolution. Derive it.
7. **`im2col` / `col2im`:** turning convolution into one big matmul.
8. **Parameter counting:** conv vs fully connected for the same input.
9. **Visualising learned filters and feature maps.**

## Reading the paper

The paper is 46 pages, so don't read it all.
- Pass 1: abstract, section I intro, and the LeNet-5 architecture figure.
- Pass 2: **section II (convolutional networks)**, especially **II-B (LeNet-5)**. Write down every layer's shape and parameter count, then check them against yours.
- Skim the comparison of methods on MNIST (the error-rate table). Note where your model would land.
- Optional: section on graph transformer networks, for historical context.

## Additional resources

- CS231n, [Convolutional Neural Networks](https://cs231n.github.io/convolutional-networks/): the best single reference for this module, including im2col.
- Dumoulin & Visin (2016), [*A Guide to Convolution Arithmetic for Deep Learning*](https://arxiv.org/abs/1603.07285), with its animated figures.
- UDL ch. 10 (convolutional networks).
- Zeiler & Fergus (2013), [*Visualizing and Understanding Convolutional Networks*](https://arxiv.org/abs/1311.2901)

## Exercises

| File | You build |
|---|---|
| `forge/conv.py` | **Library**: naive conv, `im2col`/`col2im`, `Conv2d`, `MaxPool2d`, `Flatten` as autograd ops |
| `lenet.py` | LeNet-5 (modern variant: ReLU + max-pool is fine) and training on MNIST |
| `visualize.py` | Filter and feature-map plots |

## Graduation challenge

- [ ] `conv2d_naive` and your `im2col` conv agree to `1e-10` on random inputs with stride ∈ {1, 2} and padding ∈ {0, 1, 2}.
- [ ] `Conv2d` and `MaxPool2d` backward pass gradcheck.
- [ ] The im2col version is ≥ 20× faster than the naive version on a `(32, 3, 32, 32)` input with 16 3×3 filters.
- [ ] LeNet-5 reaches **≥ 98.8%** MNIST test accuracy. Report its parameter count next to your module 03 MLP's.
- [ ] Translation test: shift test digits by 2–3 pixels. Compare the accuracy drop for your CNN vs your MLP.
- [ ] Plot the first-layer filters and the feature maps of one digit.

## Feynman checks

1. Derive the output size of a conv with input H, kernel K, padding P, stride S.
2. Why is the backward pass of a convolution also a convolution?
3. Why does weight sharing reduce parameters, and why does it help generalisation?
4. What does `im2col` trade to gain speed?

## Stretch

- Add `BatchNorm2d` to `forge`. Explain which axes it normalises over and why.
- Train a small CNN on CIFAR-10 in NumPy and feel the pain. That pain is why module 11 exists.
