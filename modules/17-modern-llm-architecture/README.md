# Module 17: Modern LLM architecture

> **Landmark paper:** Hugo Touvron et al. (2023), [*LLaMA: Open and Efficient Foundation Language Models*](https://arxiv.org/abs/2302.13971)

**The story.** Between GPT-2 (2019) and 2023, the Transformer block quietly changed. LayerNorm became RMSNorm, learned positions became rotary embeddings, GELU became SwiGLU, and later multi-head attention became grouped-query attention to shrink the KV cache. LLaMA collected these tweaks, trained on public data only, and released the weights. It became the template for most open models since. In this module you upgrade your GPT into a LLaMA, measure what each change buys, and run a real open model inside your own code.

**Prerequisites:** 15, 16.
**Toolbox:** PyTorch per the earn-it rule. `nn.RMSNorm` and any rotary helpers stay **locked** until you graduate. `transformers` / `safetensors` for weights and reference logits only.

## Learning path (basic → advanced)

1. **Pre-normalisation and RMSNorm:** what's dropped from LayerNorm and why it still works.
2. **Rotary position embeddings (RoPE):** positions as rotations; relative position falls out of the dot product.
3. **RoPE context extension** (conceptually): position interpolation, NTK/YaRN scaling.
4. **SwiGLU feed-forward:** gated linear units, and the ⅔ hidden-size adjustment to keep parameters equal.
5. **No biases:** where they were dropped and why.
6. **Multi-query and grouped-query attention:** sharing K/V heads; KV-cache memory arithmetic.
7. **Sliding-window attention** (conceptually), as used by some later models.
8. **Data and training choices in LLaMA:** the public data mix, tokens per parameter well beyond Chinchilla.
9. **Reading a real model config** (`config.json`) and mapping every field to your code.

## Reading the paper

- Pass 1: abstract, the intro's argument about inference budgets (compare with module 16), and the pretraining data table.
- Pass 2: **section 2.2 (architecture)**: pre-normalisation [GPT-3], SwiGLU [PaLM], rotary embeddings [GPTNeo]. Then **2.3–2.4** (optimiser, efficient implementation).
- Pass 3: the training-loss curves, and the evaluation sections you find interesting.

## Additional resources

- Zhang & Sennrich (2019), [*Root Mean Square Layer Normalization*](https://arxiv.org/abs/1910.07467)
- Su et al. (2021), [*RoFormer: Enhanced Transformer with Rotary Position Embedding*](https://arxiv.org/abs/2104.09864)
- EleutherAI, [*Rotary Embeddings: A Relative Revolution*](https://blog.eleuther.ai/rotary-embeddings/)
- Shazeer (2020), [*GLU Variants Improve Transformer*](https://arxiv.org/abs/2002.05202)
- Ainslie et al. (2023), [*GQA: Training Generalized Multi-Query Transformer Models*](https://arxiv.org/abs/2305.13245)
- Touvron et al. (2023), [*Llama 2*](https://arxiv.org/abs/2307.09288); Llama Team (2024), [*The Llama 3 Herd of Models*](https://arxiv.org/abs/2407.21783), the architecture and scaling sections.
- Sebastian Raschka, [*The Big LLM Architecture Comparison*](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison)

## Exercises

| File | You build |
|---|---|
| `components.py` | `RMSNorm`, RoPE precompute/apply, `SwiGLU`, `GQAttention` with `repeat_kv` |
| `llama.py` | `LlamaConfig`, `Llama` model with KV cache (reusing your module 15 sampling) |
| `ablate.py` | Swap one component at a time into your GPT at fixed compute |
| `load_llama.py` | Load a small open Llama-architecture checkpoint into **your** model |

## Graduation challenge

- [ ] RoPE property test: the dot product of q and k after RoPE depends only on the **relative** offset (shift both positions by the same amount, and the scores are unchanged to `1e-5`).
- [ ] GQA with `n_kv_heads == n_heads` matches standard MHA exactly. You report KV-cache bytes for MHA vs GQA vs MQA at 4k context.
- [ ] Ablation table on TinyStories at fixed tokens and similar params: GPT baseline, then + RMSNorm, + RoPE, + SwiGLU, then all of them. Report val loss and throughput.
- [ ] Load a small open Llama-architecture checkpoint (e.g. [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)) into **your** `Llama`. Logits match the reference to `max abs diff < 1e-3`, and it generates sensible text with your sampler.

## Feynman checks

1. How does RoPE turn absolute positions into relative attention?
2. Why does GQA barely hurt quality but massively cut inference memory?
3. Why does SwiGLU use (2/3) × 4d hidden units?
4. What does RMSNorm drop compared with LayerNorm, and why is that OK?

## Stretch

- Mixture of Experts: replace the FFN with a top-2 routed MoE (Shazeer et al. 2017; [Mixtral](https://arxiv.org/abs/2401.04088)). Measure load balance.
- Implement RoPE position interpolation and test it beyond the training context length.
