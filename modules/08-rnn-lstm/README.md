# Module 08: RNNs & LSTMs

> **Landmark paper:** Sepp Hochreiter & Jürgen Schmidhuber (1997), [*Long Short-Term Memory*](https://doi.org/10.1162/neco.1997.9.8.1735), Neural Computation 9(8)

**The story.** An MLP LM sees a fixed window. A **recurrent** network carries a hidden state forward forever, in theory. In practice, gradients flowing back through many time steps shrink or blow up exponentially, so plain RNNs forget after a few dozen steps. Hochreiter analysed this "vanishing gradient" problem in his 1991 thesis. Six years later the LSTM fixed it with a gated memory cell whose error flow stays constant. LSTMs dominated speech, translation and handwriting until 2017. In this module you build both RNNs and LSTMs and make them compete on a task designed to break the plain RNN.

**Prerequisites:** 06 (07 recommended).
**Toolbox:** `numpy`, `matplotlib`, your `forge`.

## Learning path (basic → advanced)

1. **Recurrence:** the same cell applied at each step; unrolling into a deep computation graph.
2. **Backpropagation through time (BPTT)** and truncated BPTT.
3. **Vanishing and exploding gradients:** products of Jacobians; spectral radius, intuitively.
4. **Gradient clipping** (you built it in 04) as the fix for exploding gradients.
5. **The LSTM cell:** cell state, input/forget/output gates; the constant error carousel.
6. **The forget gate:** it wasn't in the 1997 paper and was added by Gers et al. (2000). Set its bias initialisation sensibly.
7. **GRU:** a simpler gated cell.
8. **Character-level language modelling** with recurrent nets; hidden-state carry-over between batches.
9. **Long-range dependency benchmarks:** the adding problem.

## Reading the paper

This paper is famously hard. Read it in this order:
- Pass 1: abstract, introduction, and the section analysing **constant error flow** ("constant error carousel").
- Pass 2: the LSTM architecture section and its memory-cell figure. Redraw the figure yourself, adding the forget gate from Gers et al.
- Find the **adding problem** in the experiments section. You'll reproduce it.
- Pass 3: after implementing, re-read the error-flow analysis. It should now make sense.

## Additional resources

- Christopher Olah, [*Understanding LSTM Networks*](https://colah.github.io/posts/2015-08-Understanding-LSTMs/). Read this **before** the paper.
- Andrej Karpathy, [*The Unreasonable Effectiveness of Recurrent Neural Networks*](https://karpathy.github.io/2015/05/21/rnn-effectiveness/)
- Pascanu, Mikolov & Bengio (2013), [*On the Difficulty of Training Recurrent Neural Networks*](https://arxiv.org/abs/1211.5063)
- Gers, Schmidhuber & Cummins (2000), [*Learning to Forget: Continual Prediction with LSTM*](https://doi.org/10.1162/089976600300015015)
- Cho et al. (2014), [*Learning Phrase Representations using RNN Encoder–Decoder*](https://arxiv.org/abs/1406.1078) (introduces the GRU).
- *Dive into Deep Learning*, [ch. 9–10 (RNNs, modern RNNs)](https://d2l.ai/).

## Data

Tiny Shakespeare (~1 MB). See [`data/README.md`](../../data/README.md).

## Exercises

| File | You build |
|---|---|
| `forge/rnn.py` | **Library**: `RNNCell`, `LSTMCell`, `GRUCell`, `unroll` |
| `adding_problem.py` | The adding-problem dataset and experiment |
| `char_lm.py` | Character-level LM on Tiny Shakespeare with truncated BPTT |
| `gradient_flow.py` | Measure ‖∂L/∂hₜ‖ across time steps |

## Graduation challenge

- [ ] All three cells pass gradcheck through an unroll of length 5.
- [ ] Gradient-flow plot: ‖∂L/∂hₜ‖ vs t for a vanilla RNN and an LSTM on a length-100 sequence. The RNN's curve should decay exponentially.
- [ ] Adding problem: an LSTM solves it (MSE well below the 0.167 variance baseline) at sequence length ≥ 50, where the vanilla RNN stays at the baseline. One plot.
- [ ] Char-LSTM on Tiny Shakespeare reaches **val loss ≤ 1.7** nats/char (a CPU-sized model; GPUs get ~1.4). 500 sampled characters look like a play: speaker names, line breaks, archaic words.
- [ ] You can draw the LSTM cell and write its 6 equations from memory.

## Feynman checks

1. Why do gradients vanish in a vanilla RNN? Use the product-of-Jacobians picture.
2. How does the additive cell-state update let gradients survive?
3. Why initialise the forget-gate bias to a positive value?
4. What does truncated BPTT give up, and why carry the hidden state across batches anyway?

> *Ever tried. Ever failed. No matter. Try again. Fail again. Fail better.*
>
> Samuel Beckett, Worstward Ho, 1983

## Stretch

- Find "interpretable cells" in your char-LSTM, as Karpathy's blog does: a unit that tracks quotes or line position.
- Stack 2 LSTM layers with dropout between them.
