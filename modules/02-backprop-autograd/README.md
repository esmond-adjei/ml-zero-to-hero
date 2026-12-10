# Module 02: Backpropagation & autograd

> **Landmark paper:** David Rumelhart, Geoffrey Hinton & Ronald Williams (1986), [*Learning Representations by Back-Propagating Errors*](https://doi.org/10.1038/323533a0), Nature 323

**The story.** A four-page Nature letter ended the first AI winter. It showed that the chain rule, applied backwards through a network of neurons, trains *hidden* layers, and that those hidden units discover useful features on their own. In this module you build the engine at the heart of PyTorch and JAX: a tiny automatic-differentiation library. Then you use it to train a multi-layer network that solves the XOR-style problems that beat module 01.

**Prerequisites:** 00, 01.
**Toolbox:** `numpy`, `matplotlib`, your `forge`.

## Learning path (basic → advanced)

1. **Computational graphs:** any formula as a DAG of primitive operations.
2. **Local derivatives:** each node only needs to know its own derivative.
3. **The chain rule on a graph:** gradients flow backward and **accumulate** (`+=`) where paths merge.
4. **Forward-mode vs reverse-mode** differentiation, and why reverse mode wins when there are many inputs and one loss.
5. **Topological sort**, so that each node's backward runs after all its consumers'.
6. **Operator overloading in Python** (`__add__`, `__radd__`, `__mul__`, `__pow__`, `__neg__`, …).
7. **Neurons, layers, MLPs** built from scalar nodes; parameters; zero-grad; the training loop.
8. **Loss functions for classification:** hinge loss and binary cross-entropy on scalar graphs.
9. **Hidden representations:** what the hidden units learn (the paper's main claim).

## Reading the paper

It's short, so read it all.
- Pass 1: the abstract, plus the figures showing the symmetry-detection and family-tree networks.
- Pass 2: the equations for ∂E/∂y, ∂E/∂x and ∂E/∂w. Map each one to a node in your computational graph.
- Pass 3, after building: notice the paper also introduces **momentum**. You'll meet it again in module 04.

## Additional resources

- Christopher Olah, [*Calculus on Computational Graphs: Backpropagation*](https://colah.github.io/posts/2015-08-Backprop/)
- 3Blue1Brown, [Neural networks ch. 1–4](https://www.3blue1brown.com/topics/neural-networks), including the backprop calculus episode.
- CS231n, [Backpropagation, Intuitions](https://cs231n.github.io/optimization-2/)
- Andrej Karpathy, [*The spelled-out intro to neural networks and backpropagation: building micrograd*](https://www.youtube.com/watch?v=VMj-3S1tku0). **Watch it, close it, then build yours from memory.** Never type along.
- Baydin et al. (2018), [*Automatic Differentiation in Machine Learning: a Survey*](https://arxiv.org/abs/1502.05767), sections 1–3 (forward vs reverse mode).

## Exercises

| File | You build |
|---|---|
| `forge/scalar.py` | **Library**: `Value`, a scalar autograd node |
| `mlp_scalar.py` | `Neuron`, `Layer`, `MLP` built from `Value`s |
| `train_moons.py` | Two-moons dataset, losses, training loop, decision-boundary plot |
| `draw_graph.py` | Render a computation graph (optional but strongly recommended; needs `graphviz`) |

> *What I cannot create, I do not understand.*
>
> Richard Feynman, on his Caltech blackboard, 1988

## Graduation challenge

- [ ] For 5 random expressions combining `+ - * / ** tanh exp relu` (including a node used twice), every `Value.grad` matches `forge.gradcheck` with `rel_error < 1e-6`.
- [ ] Your MLP (2 → 16 → 16 → 1) reaches **100%** training accuracy on a two-moons dataset, and you plot the decision boundary.
- [ ] The same MLP solves XOR, which module 01's perceptron couldn't.
- [ ] You can draw (on paper) the computation graph of a 1-hidden-layer net with its forward values and backward gradients for one example.

## Feynman checks

1. Why must gradients be **accumulated** rather than assigned? Give an expression where assignment gives the wrong answer.
2. Why must `backward()` visit nodes in reverse topological order?
3. Why is reverse mode cheaper than forward mode for training neural networks?
4. Why do we zero the gradients before each step?

## Stretch

- Add `log`, `exp`, `sigmoid` and division. Train with binary cross-entropy instead of hinge loss.
- Count the nodes in your graph for one forward pass of the MLP. Then think about why scalars won't scale (this motivates module 03).
