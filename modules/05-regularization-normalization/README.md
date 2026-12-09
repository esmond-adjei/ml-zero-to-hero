# Module 05: Regularization & normalization

> **Landmark paper:** Sergey Ioffe & Christian Szegedy (2015), [*Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*](https://arxiv.org/abs/1502.03167)

**The story.** By 2014 networks could fit their training data. The new problems were that they **memorised** it, and that deep ones were still painfully slow to train. Dropout randomly switched off neurons to stop memorisation. BatchNorm re-normalised every layer's inputs and suddenly allowed 10× higher learning rates. Its *explanation* ("internal covariate shift") was later disputed, but the technique, and its cousin LayerNorm, is in almost every modern network. In this module you make a network overfit, then fix it with every tool in the box.

**Prerequisites:** 04.
**Toolbox:** `numpy`, `matplotlib`, your `forge`.

## Learning path (basic → advanced)

1. **Bias–variance and overfitting:** train vs validation curves; capacity; early stopping.
2. **L2 regularisation / weight decay:** the loss-penalty view and the update-rule view.
3. **Why L2 ≠ weight decay with Adam:** decoupled weight decay (AdamW).
4. **Data augmentation** as a regulariser, using small shifts of MNIST digits.
5. **Dropout:** training vs inference behaviour, and "inverted" dropout scaling.
6. **Batch normalisation:** batch statistics, learnable γ/β, running averages for inference.
7. **BatchNorm backward:** derive it through the computation graph. This is a classic rite of passage.
8. **Layer normalisation:** normalising over features instead of the batch, and why sequence models prefer it (needed in Phase 4).
9. **Train/eval mode:** the bugs it causes and how to test for them.

## Reading the paper

- Pass 1: abstract, the intro, and the headline ImageNet results.
- Pass 2: **section 3**: Algorithm 1 (the BN transform), the backprop equations, Algorithm 2 (training and inference). Check that your derived gradients match theirs.
- Pass 3: read the "internal covariate shift" argument critically, then read Santurkar et al. (below), which argues something else is going on.

## Additional resources

- Srivastava et al. (2014), [*Dropout: A Simple Way to Prevent Neural Networks from Overfitting*](https://jmlr.org/papers/v15/srivastava14a.html), JMLR.
- Ba, Kiros & Hinton (2016), [*Layer Normalization*](https://arxiv.org/abs/1607.06450)
- Loshchilov & Hutter (2017), [*Decoupled Weight Decay Regularization*](https://arxiv.org/abs/1711.05101) (AdamW).
- Santurkar et al. (2018), [*How Does Batch Normalization Help Optimization?*](https://arxiv.org/abs/1805.11604)
- Frederik Kratzert, [*Understanding the backward pass through Batch Normalization Layer*](https://kratzert.github.io/2016/02/12/understanding-the-gradient-flow-through-the-batch-normalization-layer.html). Use it to check your derivation **after** you've tried.
- UDL ch. 9 (regularisation) and ch. 11.4 (batch normalisation).

## Exercises

| File | You build |
|---|---|
| `forge/regularize.py` | **Library**: `Dropout`, `AdamW`, `l2_penalty` |
| `forge/norm.py` | **Library**: `BatchNorm1d` (with running stats), `LayerNorm` |
| `augment.py` | MNIST shift/rotate augmentation in NumPy |
| `overfit_lab.py` | Overfit-then-fix experiments |

## Graduation challenge

- [ ] `BatchNorm1d` and `LayerNorm` gradients pass gradcheck. You implemented BN backward **both** via autograd composition and as a single hand-derived fused op, and the two agree.
- [ ] A test that `BatchNorm1d` in eval mode uses running stats and gives the same output for a sample whether it's alone or in a batch.
- [ ] Overfit lab: train a large MLP on only **1,000** MNIST examples and show the train/val gap. Then close as much of it as you can with weight decay, dropout, augmentation and early stopping, reporting each separately and combined in one table.
- [ ] A 10-layer MLP **with** BatchNorm trains at a learning rate where the version **without** it diverges. Loss curves for both.
- [ ] AdamW vs Adam + L2 penalty: same nominal strength, different results, and you can explain why.

## Feynman checks

1. Why does dropout scale activations at train time (inverted dropout) instead of at test time?
2. What does BatchNorm do differently at train time and test time, and why?
3. Why does LayerNorm not care about batch size?
4. Why aren't L2 regularisation and weight decay the same thing under Adam?

## Stretch

- Implement `GroupNorm` and compare it with BN at batch size 2.
- Read Zhang et al. (2016), [*Understanding Deep Learning Requires Rethinking Generalization*](https://arxiv.org/abs/1611.03530). Reproduce its random-label experiment on MNIST.
