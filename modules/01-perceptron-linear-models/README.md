# Module 01: Perceptron & linear models

> **Landmark paper:** Frank Rosenblatt (1958), [*The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain*](https://doi.org/10.1037/h0042519), Psychological Review 65(6)

**The story.** In 1958 the New York Times reported that the Navy had built a machine that "will be able to walk, talk, see, write". It was the perceptron: one artificial neuron that learns from its mistakes. Eleven years later Minsky and Papert showed it couldn't learn XOR, and neural-network funding dried up. In this module you build the neuron, watch it fail on XOR, and meet its two smooth cousins, linear and logistic regression, which can be trained with gradients.

**Prerequisites:** 00.
**Toolbox:** `numpy`, `matplotlib`, `forge.gradcheck`, `forge.data`.

## Learning path (basic → advanced)

1. **The artificial neuron:** weighted sum + bias + threshold. Geometric view: a hyperplane that splits space.
2. **The perceptron learning rule:** update only on mistakes. Linear separability.
3. **The perceptron convergence theorem**: what it promises and what it doesn't. Read the statement; the proof is optional.
4. **XOR and the limits of one layer.** Why no single hyperplane works.
5. **Linear regression:** model, mean-squared-error loss, the closed-form normal equations.
6. **Gradient descent:** derive the MSE gradient by hand, choose a learning rate, watch it diverge when the rate is too big.
7. **Logistic regression:** sigmoid, Bernoulli likelihood → binary cross-entropy, its gradient.
8. **Softmax regression:** multi-class generalisation, softmax + cross-entropy, and the numerically stable log-sum-exp.
9. **Train / validation / test splits** and why you never tune on the test set.

## Reading the paper

The 1958 paper is long and written for psychologists. Read it for the **idea** and the history, not for maths.
- Pass 1: abstract, the organisation of a perceptron (S-, A- and R-units), and the conclusion.
- Pass 2: the parts on learning ("reinforcement"). Compare them to the modern update rule you'll implement.
- Then read the modern statement of the rule and the convergence proof in a resource below.

## Additional resources

- Michael Nielsen, [*Neural Networks and Deep Learning*, ch. 1](http://neuralnetworksanddeeplearning.com/chap1.html): perceptrons and sigmoid neurons.
- *Understanding Deep Learning* ([UDL](https://udlbook.github.io/udlbook/)), ch. 2 (supervised learning) and ch. 5 (loss functions).
- CS229 lecture notes on [linear and logistic regression](https://cs229.stanford.edu/main_notes.pdf) (part I–II).
- History: Minsky & Papert (1969), *Perceptrons*; read about the "AI winter" for context.

## Exercises

| File | You build |
|---|---|
| `perceptron.py` | Perceptron classifier with the mistake-driven update |
| `linear_regression.py` | Closed-form and gradient-descent linear regression |
| `logistic_regression.py` | Binary and softmax regression with hand-derived gradients |
| `experiments.py` | Experiment functions: XOR failure, learning-rate sweep, MNIST runs |

## Graduation challenge

- [ ] Your perceptron reaches 100% train accuracy on a linearly separable 2-D dataset you generate. You plot the decision boundary after each epoch.
- [ ] On XOR, your perceptron never converges. You plot the mistake count per epoch.
- [ ] GD linear regression matches the closed-form solution to 4 decimal places. You plot loss curves for three learning rates, including one that diverges.
- [ ] Every hand-derived gradient passes `rel_error < 1e-6` against `forge.gradcheck.numerical_grad`.
- [ ] Logistic regression on MNIST digits 0 vs 1 reaches **≥ 99%** test accuracy.
- [ ] Softmax regression on all 10 MNIST digits reaches **≥ 91%** test accuracy. You visualise the 10 learned weight vectors as 28×28 images.

## Feynman checks

1. Why does the perceptron rule only update on mistakes, while gradient descent updates on every example?
2. Why can't one neuron solve XOR? Draw it.
3. Why subtract `max(z)` before computing softmax?
4. What does each learned softmax weight image "look like", and why?

## Stretch

- Solve XOR by hand-wiring a 2-layer network of perceptrons (choose the weights yourself). This is a preview of module 02.
