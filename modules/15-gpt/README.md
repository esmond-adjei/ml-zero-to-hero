# Module 15: GPT

> **Landmark paper:** Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei & Ilya Sutskever (2019), [*Language Models are Unsupervised Multitask Learners*](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (GPT-2)

**The story.** Take only the Transformer's **decoder**, train it on one task, predicting the next token, over a huge pile of web text, and something odd happens. The model starts doing tasks nobody trained it for: summarising, translating, answering questions, given only the right prompt. GPT-2 was famously "too dangerous to release" (at first). Every chatbot you've used is a direct descendant. In this module you build GPT-2 from scratch, train it, and then load OpenAI's real weights into **your** code, byte for byte.

**Prerequisites:** 13, 14.
**Toolbox:** PyTorch per the earn-it rule. Your module 13 attention (you may now use `F.scaled_dot_product_attention` too). `transformers` / `safetensors` **only to download weights** and as a numeric reference. Never use their model classes in your model.

## Learning path (basic → advanced)

1. **Decoder-only language modelling:** causal self-attention, the shifted-target loss.
2. **GPT-1 → GPT-2:** generative pretraining, then "zero-shot task transfer" via prompts.
3. **The GPT-2 architecture:** learned positional embeddings, pre-LayerNorm, GELU MLP, final LayerNorm, tied input/output embeddings, residual-scaled init.
4. **Data pipeline for LMs:** tokenise once into a flat token array; random contiguous windows.
5. **Training at small scale:** AdamW, cosine schedule with warmup (you built these), gradient clipping.
6. **Sampling:** greedy, temperature, top-k, top-p (nucleus), and what each fixes.
7. **The KV cache:** why incremental decoding needs it, and its memory cost.
8. **Loading pretrained weights:** matching parameter names and shapes (beware GPT-2's `Conv1D` layout).
9. **Evaluating LMs:** perplexity and its limits; zero-shot probes.

## Reading the paper

- Pass 1: abstract, the introduction's argument about multitask learning, and the zero-shot results figure.
- Pass 2: **section 2 (approach)**: 2.1 training dataset (WebText), **2.2 input representation** (byte-level BPE, from module 14), **2.3 model** (the list of changes from GPT-1). Every change in 2.3 must appear in your code.
- Then read the GPT-1 paper's model section (link below), because GPT-2 only lists *differences* from it.
- Pass 3: the generalisation-vs-memorisation section.

## Additional resources

- Radford et al. (2018), [*Improving Language Understanding by Generative Pre-Training*](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) (GPT-1).
- Holtzman et al. (2019), [*The Curious Case of Neural Text Degeneration*](https://arxiv.org/abs/1904.09751) (nucleus sampling).
- Jay Alammar, [*The Illustrated GPT-2*](https://jalammar.github.io/illustrated-gpt2/)
- Andrej Karpathy, [*Let's build GPT: from scratch, in code, spelled out*](https://www.youtube.com/watch?v=kCc8FmEb1nY) and [*Let's reproduce GPT-2 (124M)*](https://www.youtube.com/watch?v=l8pRSuU81PU). Watch, then close.
- Eldan & Li (2023), [*TinyStories*](https://arxiv.org/abs/2305.07759): how small an LM can be and still write coherent English.

## Data

Tiny Shakespeare (character level, for debugging), then TinyStories (with your module 14 tokenizer, or GPT-2's).

## Exercises

| File | You build |
|---|---|
| `gpt.py` | `GPTConfig`, `CausalSelfAttention`, `MLP`, `Block`, `GPT` with loss and weight tying |
| `data.py` | Tokenise-to-binary, memory-mapped random-window batches |
| `train.py` | Training loop with AdamW, warmup + cosine, clipping, eval, checkpoints |
| `sample.py` | Temperature, top-k, top-p sampling, and a KV-cached `generate` |
| `load_gpt2.py` | Map Hugging Face GPT-2 weights into **your** `GPT` |

## Graduation challenge

- [ ] Character-level GPT on Tiny Shakespeare reaches **val loss ≤ 1.50** (beats your module 08 LSTM). Include a 500-character sample.
- [ ] GPT (~10–30M params) on TinyStories writes coherent 3–5-sentence stories. Report val loss and samples at T = 0.7 with top-p = 0.9.
- [ ] **Your** `GPT` loaded with OpenAI's 124M weights produces logits matching the reference implementation to `max abs diff < 1e-4` on the same input. It completes "Hello, I'm a language model," sensibly.
- [ ] KV cache: identical outputs with and without the cache, and a speed plot of tokens/s vs generated length for both.
- [ ] Sampling comparison: the same prompt with greedy, T = 1.0, top-k = 40 and top-p = 0.9. Explain the degeneration you see.

## Feynman checks

1. Why does the loss use targets shifted by one position?
2. Why tie the input embedding and output projection weights?
3. Why does GPT-2 scale the init of residual projections by 1/√N?
4. What exactly gets cached in a KV cache, and why not the queries?
5. Why does greedy decoding loop and repeat itself?

## Stretch

- Fine-tune the loaded GPT-2 124M on your own text corpus.
- Run your model's zero-shot accuracy on a small benchmark (e.g. [HellaSwag](https://arxiv.org/abs/1905.07830)) using log-likelihood scoring.
