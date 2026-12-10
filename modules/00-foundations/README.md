# Module 00: Math & NumPy toolkit

> **Landmark paper:** Terence Parr & Jeremy Howard (2018), [*The Matrix Calculus You Need For Deep Learning*](https://arxiv.org/abs/1802.01528)

**The story.** Every model in this curriculum is some arrays, a function, and the derivative of that function. This module gives you the three languages you'll use for the rest of the course: linear algebra (the arrays), calculus (the derivative) and probability (the loss). You'll also get fluent in NumPy, the tool you'll write them in.

**Prerequisites:** Python (functions, classes, lists, dicts), high-school algebra.
**Toolbox:** `numpy`, `matplotlib`. No ML libraries.

## Learning path (basic → advanced)

### A. Linear algebra
1. Vectors, dot products, geometric meaning of a dot product (projection, similarity).
2. Matrices as linear maps; matrix–vector and matrix–matrix multiplication; shapes `(m,n) @ (n,p)`.
3. Transpose, identity, inverse, rank; when `Ax = b` has a solution.
4. Norms (L1, L2), distances, cosine similarity.
5. Eigenvalues/eigenvectors, and SVD as "rotate, scale, rotate" (enough to recognise them; not proofs).
- Resources: 3Blue1Brown, [*Essence of Linear Algebra*](https://www.3blue1brown.com/topics/linear-algebra) (chapters 1–10, 14); [*Mathematics for Machine Learning*](https://mml-book.github.io/) ch. 2–4.

### B. Calculus
1. Derivative as rate of change and as the best linear approximation.
2. Chain rule, which is the single most important rule in this course.
3. Partial derivatives and the gradient; gradient points uphill.
4. The Jacobian, and derivatives of vector→vector functions.
5. Matrix calculus: derivative of `Wx`, `xᵀAx`, element-wise functions (**the paper**).
6. Numerical derivatives: forward vs central differences, and why `h` can't be too small.
- Resources: 3Blue1Brown, [*Essence of Calculus*](https://www.3blue1brown.com/topics/calculus) (ch. 1–4); *MML* ch. 5.

### C. Probability & information
1. Random variables, distributions (Bernoulli, categorical, Gaussian), expectation, variance.
2. Joint, marginal and conditional probability; Bayes' rule.
3. Maximum likelihood, and why minimising negative log-likelihood is the same as maximising likelihood.
4. Entropy, cross-entropy, KL divergence.
- Resources: *MML* ch. 6; [Seeing Theory](https://seeing-theory.brown.edu/) (interactive); [*Deep Learning* book](https://www.deeplearningbook.org/) ch. 3.

### D. NumPy fluency
1. `ndarray`, `dtype`, `shape`, indexing, slicing, fancy and boolean indexing.
2. **Broadcasting rules.** You will debug broadcasting bugs for the rest of the course.
3. Vectorisation: replacing Python loops with array operations, and timing the difference.
4. `axis=` arguments, `keepdims=True`, `reshape` vs `transpose`, views vs copies.
5. Random number generation with `np.random.default_rng(seed)`.
- Resources: [NumPy: the absolute basics](https://numpy.org/doc/stable/user/absolute_beginners.html), [Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html), [From Python to NumPy](https://www.labri.fr/perso/nrougier/from-python-to-numpy/) (N. Rougier).

## Reading the paper

- Pass 1: skim sections 1–4 for the big picture.
- Pass 2: work **every** example on paper, especially the "vector chain rule" and the derivative of a neuron's activation.
- Pass 3, after the exercises: re-derive the gradient of a single neuron with respect to `w` and `b` without looking.

## Exercises

`bin/start 00` copies these into `workspace/`.

| File | You build |
|---|---|
| `numpy_drills.py` | Vectorised array utilities, with no Python loops allowed |
| `derivatives.py` | Numerical derivatives and a by-hand vs numerical comparison |
| `probability.py` | Sampling, entropy, cross-entropy, KL |
| `forge/gradcheck.py` | **Library**: numerical gradient + relative error. You'll use these in every later module. |
| `forge/data.py` | **Library**: MNIST IDX loader and a mini-batch iterator |

Data: download the four MNIST `.gz` files listed in [`data/README.md`](../../data/README.md). The IDX file format is described on the original [MNIST page](https://web.archive.org/web/2024/http://yann.lecun.com/exdb/mnist/) (bottom of the page).

## Graduation challenge

- [ ] `pairwise_sq_dists` on `(5000, 784)` × `(5000, 784)` runs in under 1 s with no Python loops, and matches a naive loop version on a small input.
- [ ] Your `numerical_grad` of `f(x) = sum(x**2)` agrees with the analytic gradient with relative error `< 1e-7`.
- [ ] You derived ∂/∂W of `sum(W @ x)` and ∂/∂x of `xᵀAx` by hand, and confirmed both with `numerical_grad`.
- [ ] `load_mnist` returns arrays of shapes `(60000, 28, 28)`, `(60000,)`, `(10000, 28, 28)`, `(10000,)`. You plotted a grid of 25 digits with their labels.
- [ ] Your `cross_entropy(p, p)` equals `entropy(p)`, and `kl(p, q) ≥ 0` for 1000 random pairs.

> *I learned very early the difference between knowing the name of something and knowing something.*
>
> Richard Feynman, What Do You Care What Other People Think?, 1988

## Feynman checks (answer in NOTES.md without looking)

1. Why does a central difference beat a forward difference? What goes wrong when `h = 1e-15`?
2. What does broadcasting do with shapes `(3, 1)` and `(1, 4)`? Draw it.
3. Why is minimising cross-entropy the same as maximising likelihood?
4. What is the shape of the Jacobian of a function from ℝⁿ to ℝᵐ?

## Stretch

- Implement PCA with `np.linalg.svd` and project MNIST to 2-D. Colour the points by label.
