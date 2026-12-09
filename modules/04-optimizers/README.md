# Module 04: Optimizers

> **Landmark paper:** Diederik Kingma & Jimmy Ba (2014), [*Adam: A Method for Stochastic Optimization*](https://arxiv.org/abs/1412.6980)

**The story.** Plain gradient descent takes the same-sized step in every direction. That's terrible in long, narrow valleys, which is what most loss surfaces look like. Momentum adds inertia. RMSProp gives each parameter its own step size. Adam combines both and fixes a subtle startup bias. It became the default optimiser for nearly a decade, and it's still how most LLMs are trained, as AdamW. In this module you build the family tree and *watch* each member move across a loss surface.

**Prerequisites:** 03.
**Toolbox:** `numpy`, `matplotlib`, your `forge`.

## Learning path (basic → advanced)

1. **Batch vs stochastic vs mini-batch gradient descent:** noise, cost, and generalisation.
2. **Learning rate:** too small, too large, and the edge of stability. The LR range test.
3. **Conditioning:** why ill-conditioned quadratics zig-zag. Eigenvalues of the Hessian, intuitively.
4. **Momentum:** physical intuition and the exponentially weighted moving average.
5. **Nesterov momentum:** the "look-ahead" variant.
6. **AdaGrad → RMSProp:** per-parameter adaptive step sizes.
7. **Adam:** first and second moments, **bias correction**, and the role of ε.
8. **Learning-rate schedules:** step decay, linear warmup, cosine decay.
9. **Gradient clipping** by global norm.

## Reading the paper

- Pass 1: abstract, **Algorithm 1**, and the conclusion.
- Pass 2: section 2 (the algorithm and its update rule) and **section 3 (initialisation bias correction)**. Derive why the moment estimates are biased towards zero early on.
- Skim the convergence analysis. It was later shown to be flawed; see the stretch section.
- Look at the experiments: on which problems does Adam beat SGD with momentum?

## Additional resources

- Gabriel Goh, [*Why Momentum Really Works*](https://distill.pub/2017/momentum/) (Distill, interactive).
- Sebastian Ruder (2016), [*An Overview of Gradient Descent Optimization Algorithms*](https://arxiv.org/abs/1609.04747)
- CS231n, [Neural Networks Part 3: parameter updates](https://cs231n.github.io/neural-networks-3/)
- UDL ch. 6 (fitting models).
- Loshchilov & Hutter (2016), [*SGDR: Stochastic Gradient Descent with Warm Restarts*](https://arxiv.org/abs/1608.03983) (cosine schedules).

## Exercises

| File | You build |
|---|---|
| `forge/optim.py` | **Library**: `Optimizer` base, `SGD` (+momentum, Nesterov), `RMSProp`, `Adam`, `clip_grad_norm` |
| `forge/schedules.py` | **Library**: step, warmup and cosine learning-rate schedules |
| `surfaces.py` | 2-D test functions and optimiser trajectories |
| `compare_mnist.py` | Head-to-head optimiser comparison on your module 03 MLP |

## Graduation challenge

- [ ] Trajectory plot: SGD, momentum, RMSProp and Adam on the Rosenbrock function and on an ill-conditioned quadratic, all from the same start and drawn over the contour plot.
- [ ] An LR range test on MNIST (exponentially increasing LR, loss vs LR plot) gives you a justified learning rate.
- [ ] On MNIST, a plot of training loss vs step for all four optimisers, each at its own tuned LR. Adam reaches ≥ 97.5% test accuracy in fewer epochs than plain SGD.
- [ ] Ablation: Adam **without** bias correction, with β₂ = 0.999. You show what goes wrong in the first ~100 steps and explain it with the paper's section 3.
- [ ] Your cosine-with-warmup schedule is plotted and is correct at step 0, at the end of warmup, and at the last step.

## Feynman checks

1. Why does momentum help in narrow valleys? Use the zig-zag picture.
2. Why are Adam's moment estimates biased early on, and how does dividing by `1 - βᵗ` fix it?
3. What happens to Adam's effective step size for a parameter whose gradient is always tiny?
4. Why do we warm up the learning rate?

## Stretch

- Reddi et al. (2018), [*On the Convergence of Adam and Beyond*](https://openreview.net/forum?id=ryQu7f-RZ) (AMSGrad): implement it and find a case where it matters.
- Read about [Lion](https://arxiv.org/abs/2302.06675) or [Muon](https://kellerjordan.github.io/posts/muon/), recent optimisers. Implement one and compare.
