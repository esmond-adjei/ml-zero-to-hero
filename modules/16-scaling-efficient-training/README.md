# Module 16: Scaling & efficient training

> **Landmark paper:** Jordan Hoffmann et al. (2022), [*Training Compute-Optimal Large Language Models*](https://arxiv.org/abs/2203.15556) (Chinchilla)

**The story.** In 2020, Kaplan et al. found that LM loss falls as a smooth **power law** in parameters, data and compute, so performance became *predictable*. Labs raced to build ever-bigger models. In 2022 DeepMind redid the experiments more carefully and found almost everyone was wrong about the trade-off: models were too big and **undertrained**. Chinchilla (70B params, 1.4T tokens) beat the 280B Gopher with the same compute. In this module you learn the engineering that makes training fast, then run your own miniature scaling-law study.

**Prerequisites:** 15.
**Toolbox:** PyTorch. You may now use `torch.compile`, AMP (`torch.autocast`) and `F.scaled_dot_product_attention` (flash kernels). A GPU is required (Colab/Kaggle T4 is fine; an A100/L4 is nicer).

## Learning path (basic → advanced)

1. **Counting:** parameters of a GPT from its config; FLOPs per token (≈ 6N for training); memory for weights, grads, optimiser state and activations.
2. **Power laws:** log–log plots, fitting `L(N) = A/N^α + E`.
3. **Kaplan scaling laws:** loss vs N, D, C, and their compute-optimal allocation.
4. **Chinchilla's three approaches** and the ~20-tokens-per-parameter rule of thumb.
5. **Mixed precision:** fp32 vs fp16 vs bf16, loss scaling, what stays in fp32.
6. **Throughput:** tokens/s, **MFU** (model FLOPs utilisation), and finding the bottleneck.
7. **Gradient accumulation:** large effective batches on small GPUs.
8. **Kernel-level speedups:** `torch.compile`, fused AdamW, FlashAttention (IO-awareness).
9. **Memory savers:** activation checkpointing; what ZeRO/FSDP shard (conceptually).
10. **Beyond Chinchilla:** inference-aware scaling ("train smaller, longer").

## Reading the paper

- Pass 1: abstract, **Figure 1**, and the table of compute-optimal model sizes.
- Pass 2: **section 3**: the three approaches (fixed model sizes with varying tokens; IsoFLOP profiles; fitting a parametric loss). You'll do a toy version of approach 2.
- Pass 3: the appendix on the learning-rate schedule. Cosine cycle length matters, and it biased Kaplan's results.

## Additional resources

- Kaplan et al. (2020), [*Scaling Laws for Neural Language Models*](https://arxiv.org/abs/2001.08361)
- Dao et al. (2022), [*FlashAttention*](https://arxiv.org/abs/2205.14135)
- Micikevicius et al. (2017), [*Mixed Precision Training*](https://arxiv.org/abs/1710.03740)
- Rajbhandari et al. (2019), [*ZeRO: Memory Optimizations Toward Training Trillion Parameter Models*](https://arxiv.org/abs/1910.02054)
- Hugging Face, [*The Ultra-Scale Playbook*](https://huggingface.co/spaces/nanotron/ultrascale-playbook)
- Horace He, [*Making Deep Learning Go Brrrr From First Principles*](https://horace.io/brrr_intro.html) (again, now with numbers).
- Sardana et al. (2023), [*Beyond Chinchilla-Optimal: Accounting for Inference*](https://arxiv.org/abs/2401.00448)

> *The biggest lesson that can be read from 70 years of AI research is that general methods that leverage computation are ultimately the most effective, and by a large margin.*
>
> Rich Sutton, "The Bitter Lesson", 2019

## Exercises

| File | You build |
|---|---|
| `flops.py` | Parameter counter, FLOPs-per-token, memory estimator, Chinchilla allocation |
| `fast_train.py` | Your module 15 training loop upgraded with AMP, accumulation, compile, fused optimiser, MFU logging |
| `scaling_sweep.py` | IsoFLOP sweep on TinyStories, power-law fitting, plots |

## Graduation challenge

- [ ] `count_params(cfg)` matches `sum(p.numel())` on your GPT for 5 configs. Your memory estimate is within 20% of `torch.cuda.max_memory_allocated()`.
- [ ] Speed ladder table: baseline fp32 → + bf16/fp16 autocast → + flash attention → + `torch.compile` → + fused AdamW, with tokens/s and MFU at each step.
- [ ] Gradient accumulation of 4 × 8 gives the same loss curve (within noise) as batch 32.
- [ ] **Mini scaling study:** at least 3 compute budgets × 4–5 model sizes on TinyStories. Plot IsoFLOP curves (loss vs N per budget), find each optimum, fit N_opt ∝ C^a, and compare your exponent to Chinchilla's.
- [ ] A written conclusion in NOTES.md: for your budget, how many tokens per parameter did your data say was optimal?

## Feynman checks

1. Where does "6N FLOPs per token" come from (forward + backward)?
2. Why is bf16 usually safer than fp16 for training?
3. Why does FlashAttention speed things up without changing the maths?
4. Why did Chinchilla reach a different answer from Kaplan?
5. If you'll serve a model to millions of users, why might you deliberately train it *past* Chinchilla-optimal?

## Stretch

- Distributed data parallel across 2 GPUs (Kaggle offers 2×T4) with `torch.distributed`.
- Implement activation checkpointing on your blocks and measure the memory-vs-speed trade-off.
