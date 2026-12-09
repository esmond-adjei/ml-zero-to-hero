# Module 18: Fine-tuning & alignment

> **Landmark paper:** Long Ouyang et al. (2022), [*Training Language Models to Follow Instructions with Human Feedback*](https://arxiv.org/abs/2203.02155) (InstructGPT)

**The story.** A pretrained LM is a brilliant autocomplete, not an assistant. Ask it a question and it might continue with five more questions. InstructGPT made GPT-3 helpful in three steps: **supervised fine-tuning** on human-written demonstrations, a **reward model** trained on human preference rankings, and **reinforcement learning** (PPO) against that reward. Labellers preferred the 1.3B InstructGPT over the 175B GPT-3. This recipe became ChatGPT. Since then, **LoRA** made fine-tuning cheap, and **DPO** showed you can skip the RL loop entirely. In this module you turn a base model into a (small) assistant.

**Prerequisites:** 17.
**Toolbox:** PyTorch, your module 17 `Llama` (or module 15 `GPT`). Pretrained weights of a small open base model. `peft` and `trl` are **never** allowed: you build LoRA and DPO yourself.

## Learning path (basic → advanced)

1. **Base model vs assistant:** what pretraining does and doesn't give you.
2. **Supervised fine-tuning (SFT):** chat templates, special tokens, **loss masking** on prompt tokens, packing.
3. **Catastrophic forgetting**, learning rates for fine-tuning, and evaluation splits.
4. **Parameter-efficient fine-tuning:** LoRA's low-rank update `W + BA`; rank, alpha and init; merging.
5. **Preference data:** pairwise comparisons; the Bradley–Terry model.
6. **Reward modelling:** pairwise logistic loss; reward hacking.
7. **RLHF with PPO** (conceptually): policy, reference model, KL penalty, value function. Read it; implementing it is a stretch goal.
8. **DPO:** deriving a closed-form loss from the RLHF objective; the implicit reward; β.
9. **Evaluation:** win rates, LLM-as-judge caveats, held-out prompts.
10. **Alignment beyond preferences:** Constitutional AI and RL from AI feedback (conceptually).

## Reading the paper

- Pass 1: abstract, **Figure 1** (the headline preference result), **Figure 2** (the three-step method).
- Pass 2: **section 3 (methods)**: dataset, the SFT / RM / RL models and their objectives. Write the PPO-ptx objective with every symbol explained in your own words.
- Pass 3: the results on truthfulness, toxicity and the "alignment tax", plus the limitations discussion.

## Additional resources

- Hu et al. (2021), [*LoRA: Low-Rank Adaptation of Large Language Models*](https://arxiv.org/abs/2106.09685)
- Rafailov et al. (2023), [*Direct Preference Optimization*](https://arxiv.org/abs/2305.18290): derive equation 7 from the RLHF objective yourself.
- Hugging Face, [*Illustrating Reinforcement Learning from Human Feedback*](https://huggingface.co/blog/rlhf)
- Schulman et al. (2017), [*Proximal Policy Optimization Algorithms*](https://arxiv.org/abs/1707.06347)
- Bai et al. (2022), [*Constitutional AI: Harmlessness from AI Feedback*](https://arxiv.org/abs/2212.08073)
- Nathan Lambert, [*RLHF Book*](https://rlhfbook.com/)
- Datasets: [Alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca) or [SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) (SFT); [UltraFeedback binarized](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized) (preferences).

## Exercises

| File | You build |
|---|---|
| `sft.py` | Chat template, tokenisation with loss masks, SFT training loop |
| `lora.py` | `LoRALinear`, injection into a model, merge/unmerge, trainable-param count |
| `reward_model.py` | Reward head on your LM; pairwise preference loss and accuracy |
| `dpo.py` | Sequence log-probs, DPO loss, implicit reward metrics, training loop |
| `evaluate.py` | Side-by-side generations and win-rate bookkeeping |

## Graduation challenge

- [ ] Loss-mask test: changing prompt tokens' labels has **zero** effect on the SFT loss gradient.
- [ ] `LoRALinear` at init gives the **identical** output to the base layer. After training, `merge()` gives the same output as unmerged, to `1e-5`. You report trainable params as a percentage of the total.
- [ ] SFT with **your** LoRA on a small base model (e.g. SmolLM2-135M or 360M): before/after generations on 10 held-out instructions show it now follows instructions.
- [ ] Reward model reaches > 60% pairwise accuracy on held-out preference pairs (small models make this hard, which is a lesson in itself).
- [ ] DPO on top of your SFT model: plot chosen/rejected implicit rewards and reward margin over training, and report a blind win-rate of DPO vs SFT on 30 prompts (you judge).

## Feynman checks

1. Why mask the prompt tokens in the SFT loss?
2. Why initialise LoRA's `B` to zero? What would go wrong otherwise?
3. What is the KL penalty in RLHF protecting against?
4. How does DPO get rid of the explicit reward model and the RL loop?
5. What is the "alignment tax", and how did InstructGPT reduce it?

## Stretch

- Implement a minimal PPO loop against your reward model (expect pain; read the [N+ implementation details of RLHF](https://huggingface.co/blog/the_n_implementation_details_of_rlhf_with_ppo) blog).
- Read about GRPO ([DeepSeekMath](https://arxiv.org/abs/2402.03300)) and RL on verifiable rewards. Train on simple arithmetic with exact-match reward.
