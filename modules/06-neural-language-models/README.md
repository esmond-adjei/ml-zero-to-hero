# Module 06: Neural language models

> **Landmark paper:** Yoshua Bengio, Réjean Ducharme, Pascal Vincent & Christian Jauvin (2003), [*A Neural Probabilistic Language Model*](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf), JMLR

**The story.** A language model assigns a probability to the next token. Counting n-grams works until you meet a sequence you've never seen, which with real language is almost always. Bengio's idea: give every word a learned **vector** (an embedding) and let a neural network predict the next word from the vectors of the previous ones. Similar words get similar vectors, so knowledge transfers between them. This is the direct ancestor of GPT. In this module you go from counting to an MLP language model that generates names.

**Prerequisites:** 05.
**Toolbox:** `numpy`, `matplotlib`, your `forge`.

## Learning path (basic → advanced)

1. **What a language model is:** the chain rule of probability over a sequence.
2. **Character-level bigram model by counting:** the count matrix, normalisation, sampling.
3. **Evaluating a LM:** negative log-likelihood per token, perplexity, train/val/test splits.
4. **Smoothing:** what happens with zero counts, and add-k smoothing.
5. **The same bigram model as a neural net:** one-hot × W → softmax. It learns the counts.
6. **Embeddings:** a lookup table is a one-hot matmul, and its backward is a scatter-add.
7. **The Bengio MLP:** context window → concatenated embeddings → hidden tanh layer → softmax.
8. **Sampling strategies:** greedy, temperature.
9. **Hyperparameter tuning:** embedding size, context length, hidden size, and plotting what helps.
10. **Visualising embeddings:** a 2-D embedding of characters, and why vowels cluster.

## Reading the paper

- Pass 1: abstract, introduction (the "curse of dimensionality" argument), Figure 1.
- Pass 2: **section 2 (the neural model)**. Map every symbol (`C`, `H`, `U`, `W`, `b`, `d`) to a tensor in your code with its shape.
- Skim the parallel-training section: it shows the compute pressure of 2003.
- Pass 3: compare their perplexities against the n-gram baselines in the results tables.

## Additional resources

- Andrej Karpathy, [*The spelled-out intro to language modeling: building makemore*](https://www.youtube.com/watch?v=PaCmpygFfXo) and [*Part 2: MLP*](https://www.youtube.com/watch?v=TCH_1BHY58I). Watch, then close.
- Jurafsky & Martin, [*Speech and Language Processing* (3rd ed. draft)](https://web.stanford.edu/~jurafsky/slp3/): the n-gram language models chapter, then the neural networks chapter's section on neural LMs.

## Data

`names.txt` (~32k names). See [`data/README.md`](../../data/README.md).

## Exercises

| File | You build |
|---|---|
| `bigram.py` | Counting bigram model: vocab, counts, NLL, sampling |
| `forge/embedding.py` | **Library**: `Embedding` layer with scatter-add backward |
| `mlp_lm.py` | Bengio-style MLP LM: dataset builder, model, training, generation |

## Graduation challenge

- [ ] Counting bigram: you report its val NLL (around **2.45** nats/char) and sample 20 names.
- [ ] Neural bigram (one-hot → W) converges to the same NLL as counting. You show the learned `exp(W)` looks like the count matrix.
- [ ] `Embedding` backward passes gradcheck, including repeated indices in a batch.
- [ ] MLP LM reaches **val NLL ≤ 2.20**, and your 20 samples look noticeably more name-like than the bigram's.
- [ ] A hyperparameter table (≥ 6 runs) showing how context length and embedding size affect val loss.
- [ ] Plot of 2-D character embeddings (train with `d = 2`, or project with PCA).

## Feynman checks

1. Why is the embedding lookup's gradient a **scatter-add** rather than a scatter-assign?
2. Why does the MLP generalise to unseen character sequences while counting doesn't?
3. What does temperature do to the sampling distribution in the limits T → 0 and T → ∞?
4. What does a perplexity of 9 mean, intuitively?

## Stretch

- Add a direct input→output connection, as the paper does. Does it help?
- Word-level model on a small corpus: notice how the vocabulary size changes the cost of the softmax. This motivates module 07.
