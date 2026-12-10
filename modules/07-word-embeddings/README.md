# Module 07: Word embeddings

> **Landmark paper:** Tomas Mikolov, Kai Chen, Greg Corrado & Jeffrey Dean (2013), [*Efficient Estimation of Word Representations in Vector Space*](https://arxiv.org/abs/1301.3781)

**The story.** Bengio's model learned word vectors as a side effect, slowly. Mikolov's team asked what would happen if you threw away everything except the vectors and made training absurdly cheap. The result, word2vec, trained on billions of words in hours. Its vectors showed `king − man + woman ≈ queen`. That made "meaning as geometry" mainstream and kicked off the pretraining era. In this module you train your own embeddings and run analogies.

**Prerequisites:** 06.
**Toolbox:** `numpy`, `matplotlib`. Hand-derived gradients, not `forge`. Speed matters here, and deriving the sparse updates yourself is the point.

## Learning path (basic → advanced)

1. **The distributional hypothesis:** "you shall know a word by the company it keeps".
2. **Count-based vectors:** co-occurrence matrices, PPMI, SVD (a baseline to beat).
3. **CBOW vs skip-gram:** the two architectures in the paper.
4. **Why the full softmax is too expensive** over a 70k-word vocabulary.
5. **Negative sampling:** turning one V-way softmax into k + 1 binary classifications. The unigram^0.75 noise distribution.
6. **Subsampling of frequent words.**
7. **Sparse updates:** only the rows you touched change, so derive these gradients by hand.
8. **Evaluating embeddings:** nearest neighbours, analogies, and their pitfalls.
9. **Bias in embeddings:** what the vectors learn about society.

## Reading the paper

- Pass 1: abstract and the CBOW/skip-gram figure.
- Pass 2: the section on the new log-linear models, and the training-complexity comparison with feed-forward and recurrent LMs.
- **Then read the companion paper** for the parts you'll actually implement: Mikolov et al. (2013), [*Distributed Representations of Words and Phrases and their Compositionality*](https://arxiv.org/abs/1310.4546), sections on **negative sampling** and **subsampling**.

## Additional resources

- Jay Alammar, [*The Illustrated Word2vec*](https://jalammar.github.io/illustrated-word2vec/)
- Goldberg & Levy (2014), [*word2vec Explained: Deriving Mikolov et al.'s Negative-Sampling Word-Embedding Method*](https://arxiv.org/abs/1402.3722). Derive the gradients yourself first, then check against this.
- Stanford CS224n, [lecture 1–2 notes on word vectors](https://web.stanford.edu/class/cs224n/)
- Pennington et al. (2014), [*GloVe*](https://aclanthology.org/D14-1162/): the count-based counterpoint.
- Bolukbasi et al. (2016), [*Man is to Computer Programmer as Woman is to Homemaker?*](https://arxiv.org/abs/1607.06520)

## Data

`text8` (the first 100M characters of Wikipedia, cleaned). Start with the first ~5M tokens while debugging.

> *To deal with hyper-planes in a 14-dimensional space, visualize a 3-D space and say 'fourteen' to yourself very loudly. Everyone does it.*
>
> Geoffrey Hinton, Neural Networks for Machine Learning (Coursera), 2012

## Exercises

| File | You build |
|---|---|
| `corpus.py` | Tokenising, vocabulary with min-count, subsampling, unigram noise table |
| `word2vec.py` | Skip-gram with negative sampling and hand-derived sparse SGD |
| `evaluate.py` | Nearest neighbours, analogy solver, 2-D projection plot |

## Graduation challenge

- [ ] Your SGNS loss-and-gradient function passes gradcheck on a tiny vocabulary.
- [ ] Nearest neighbours of `france`, `computer`, `king`, `three` and `good` look sensible.
- [ ] `king − man + woman` puts `queen` in the top 5 (excluding the input words). You report accuracy on ≥ 50 analogies you write or download (e.g. the Google analogy set).
- [ ] A 2-D PCA plot of ~50 chosen words (countries, capitals, numbers, verbs) shows visible structure.
- [ ] A comparison with a PPMI + SVD baseline on the same analogies.

## Feynman checks

1. Why is negative sampling so much cheaper than a full softmax? Count the operations per update.
2. Why raise unigram counts to the power 0.75 for the noise distribution?
3. Why do analogies work as vector arithmetic at all?
4. Each word has two vectors (input and output). Why, and which one do you keep?

## Stretch

- Implement CBOW and compare.
- Train on a different corpus (e.g. your own writing) and probe what changes.
