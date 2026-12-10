# Module 09: Seq2seq & attention

> **Landmark paper:** Dzmitry Bahdanau, Kyunghyun Cho & Yoshua Bengio (2014), [*Neural Machine Translation by Jointly Learning to Align and Translate*](https://arxiv.org/abs/1409.0473)

**The story.** Encoder–decoder RNNs squeezed a whole input sentence into one fixed vector, and translation quality collapsed on long sentences. Bahdanau's fix was to let the decoder look back at **every** encoder state and learn, at each output step, where to look. That soft, differentiable lookup is **attention**. Three years later, "Attention Is All You Need" kept the attention and threw away the RNN. In this module you build a sequence-to-sequence model that translates human-written dates into ISO format, and you plot its attention alignment.

**Prerequisites:** 08.
**Toolbox:** `numpy`, `matplotlib`, your `forge`.

## Learning path (basic → advanced)

1. **Encoder–decoder (seq2seq):** encode the source, decode the target autoregressively.
2. **Teacher forcing** at training time vs free-running decoding at inference.
3. **The bottleneck problem:** why one fixed vector fails on long inputs.
4. **Bidirectional encoders:** forward + backward RNN states concatenated.
5. **Additive (Bahdanau) attention:** alignment scores → softmax → context vector.
6. **Masking padded positions** in attention.
7. **Decoding:** greedy decoding, then beam search.
8. **Evaluation:** exact-match accuracy; what BLEU is, and why it exists.
9. **Interpreting alignments:** attention heatmaps.

## Reading the paper

- Pass 1: abstract, the figure of the model, the alignment-matrix figures, and the BLEU-vs-length plot.
- Pass 2: **section 3 ("Learning to Align and Translate")** and **appendix A** (model details). Write down every equation with tensor shapes.
- Pass 3: compare their alignment plots with yours.

> *Don't just read it; fight it! Ask your own questions, look for your own examples, discover your own proofs.*
>
> Paul Halmos, I Want to Be a Mathematician, 1985

## Additional resources

- Sutskever, Vinyals & Le (2014), [*Sequence to Sequence Learning with Neural Networks*](https://arxiv.org/abs/1409.3215): the encoder–decoder baseline.
- Luong, Pham & Manning (2015), [*Effective Approaches to Attention-based Neural Machine Translation*](https://arxiv.org/abs/1508.04025): multiplicative attention (the version transformers use).
- Jay Alammar, [*Visualizing A Neural Machine Translation Model*](https://jalammar.github.io/visualizing-neural-machine-translation-mechanics-of-seq2seq-models-with-attention/)
- Lilian Weng, [*Attention? Attention!*](https://lilianweng.github.io/posts/2018-06-24-attention/)
- *Dive into Deep Learning*, [ch. 11 (attention mechanisms)](https://d2l.ai/).

## Data

Generate it yourself: random dates rendered in many human formats ("3rd of March 1999", "Mar 3, 99", "03/03/1999", …) paired with `1999-03-03`.

## Exercises

| File | You build |
|---|---|
| `dates_dataset.py` | Date-pair generator, vocabularies, padding |
| `forge/attention.py` | **Library**: additive and dot-product attention with masking |
| `seq2seq.py` | Bi-GRU/LSTM encoder, attentive decoder, training, greedy and beam decoding |
| `alignment.py` | Attention heatmap plotting |

## Graduation challenge

- [ ] Attention functions pass gradcheck, including with a padding mask (masked positions get exactly 0 weight).
- [ ] Baseline seq2seq **without** attention: report its exact-match accuracy, broken down by input length.
- [ ] With attention: **≥ 95%** exact match on 2,000 held-out dates, beating the baseline, with a bigger gap on longer inputs.
- [ ] Alignment heatmaps for 3 differently formatted inputs, showing the year output attending to the year input, and so on.
- [ ] Beam search (k = 3) implemented. You report whether it helps on this task and why.

## Feynman checks

1. Why does attention fix the bottleneck problem?
2. What are the query, keys and values in Bahdanau attention?
3. What goes wrong if you forget to mask padding?
4. Why does teacher forcing speed up training, and what's the catch ("exposure bias")?

## Stretch

- Swap additive attention for Luong's dot-product attention. Compare speed and accuracy.
- Train on a small real translation set (e.g. a few thousand short English–French pairs from [Tatoeba / ManyThings](https://www.manythings.org/anki/)).
