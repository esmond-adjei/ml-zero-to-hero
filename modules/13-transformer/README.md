# Module 13: The Transformer

> **Landmark paper:** Ashish Vaswani et al. (2017), [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762), NeurIPS

**The story.** In module 09, attention was a helper bolted onto an RNN. RNNs process tokens one at a time, which is slow to train and still forgetful. Vaswani et al. asked what happens if you drop recurrence entirely and let every token attend to every other token, in parallel, several times over. The Transformer trained faster and translated better than anything before it. Within five years it had absorbed language, vision, audio, proteins and code. Everything from here to the end of this curriculum is built on this paper.

**Prerequisites:** 09, 11, 12.
**Toolbox:** PyTorch per the earn-it rule. `nn.MultiheadAttention`, `nn.Transformer*` and `F.scaled_dot_product_attention` stay **locked** until you graduate from this module.

## Learning path (basic → advanced)

1. **Self-attention as a soft dictionary lookup:** queries, keys, values. Compare with module 09.
2. **Scaled dot-product attention:** why divide by √dₖ (variance argument).
3. **Masks:** padding masks and the **causal mask** for autoregressive decoding.
4. **Multi-head attention:** split, attend, concatenate, project. Tensor reshapes without loops.
5. **Positional encoding:** why attention is permutation-equivariant, and the sinusoidal solution.
6. **The block:** attention → add & norm → feed-forward → add & norm (residuals from module 12, LayerNorm from 05).
7. **Pre-norm vs post-norm**, and why most modern models use pre-norm.
8. **Encoder, decoder, cross-attention:** the full encoder–decoder.
9. **Training details:** the warmup LR schedule, label smoothing, dropout placement.
10. **Complexity:** O(T²) memory and compute in sequence length, and why that matters later.

## Reading the paper

- Pass 1: abstract, **Figure 1** (architecture), **Figure 2** (scaled dot-product and multi-head attention).
- Pass 2: **section 3** in full: 3.1 encoder/decoder stacks, 3.2 attention (3.2.1–3.2.3), 3.3 FFN, 3.4 embeddings and softmax (note the weight tying), 3.5 positional encoding. Then **section 4** (why self-attention: the complexity table), **section 5.3** (optimizer and LR schedule), **5.4** (regularisation).
- Pass 3: after implementing, look at the attention visualisations in the appendix and compare them with yours.

## Additional resources

- Jay Alammar, [*The Illustrated Transformer*](https://jalammar.github.io/illustrated-transformer/). Read it **before** the paper.
- Harvard NLP, [*The Annotated Transformer*](https://nlp.seas.harvard.edu/annotated-transformer/). It contains a full implementation, so **read it only after** your version works, to compare.
- Lilian Weng, [*The Transformer Family Version 2.0*](https://lilianweng.github.io/posts/2023-01-27-the-transformer-family-v2/)
- Xiong et al. (2020), [*On Layer Normalization in the Transformer Architecture*](https://arxiv.org/abs/2002.04745) (pre-norm vs post-norm).
- UDL ch. 12 (transformers).
- 3Blue1Brown, [*Attention in transformers, visually explained*](https://www.youtube.com/watch?v=eMlx5fFNoYc)

## Exercises

| File | You build |
|---|---|
| `attention.py` | `scaled_dot_product_attention`, masks, `MultiHeadAttention` |
| `transformer.py` | Positional encoding, FFN, encoder/decoder layers, full encoder–decoder model |
| `train_toy.py` | Warmup schedule, label smoothing, training on module 09's date task and on string reversal |
| `visualize.py` | Per-head attention maps |

## Graduation challenge

- [ ] Your `scaled_dot_product_attention` matches `F.scaled_dot_product_attention` to `1e-6`, with and without causal/padding masks. (You may call it here, **only** as the reference for this check.)
- [ ] Causality test: changing token t+1 in a decoder input never changes the outputs at positions ≤ t.
- [ ] Permutation test: without positional encodings, permuting encoder inputs permutes the outputs.
- [ ] On module 09's date task: **≥ 99%** exact match, and you report training time and accuracy against your module 09 RNN.
- [ ] Reversal of random strings of length 20–40: ≥ 95% exact match. Attention heatmaps show the anti-diagonal.
- [ ] Plot of the paper's warmup schedule for `d_model = 512, warmup = 4000`.

> *We can only see a short distance ahead, but we can see plenty there that needs to be done.*
>
> Alan Turing, "Computing Machinery and Intelligence", 1950

## Feynman checks

1. Why scale by √dₖ? What happens to softmax without it when dₖ is large?
2. Why do we need positional information at all?
3. What does each head of multi-head attention get that one big head doesn't?
4. Where are the three different kinds of attention in the encoder–decoder, and what masks does each need?
5. Why does the original paper use a warmup?

## Stretch

- Swap post-norm for pre-norm and remove warmup. Does training still work?
- Train on a small real translation dataset (Tatoeba, as in module 09). Measure BLEU with `sacrebleu`; it's an evaluation tool, so using it is fine.
