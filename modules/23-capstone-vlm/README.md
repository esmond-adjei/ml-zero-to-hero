# Module 23: Capstone vision-language model

> **Landmark paper:** Haotian Liu, Chunyuan Li, Qingyang Wu & Yong Jae Lee (2023), [*Visual Instruction Tuning*](https://arxiv.org/abs/2304.08485) (LLaVA), NeurIPS

**The story.** You now own a language model (15–18) and a vision encoder that speaks a shared image–text language (19, 22). LLaVA's insight was that you barely need to build anything new to connect them. Take a frozen CLIP vision encoder, map its patch features into the LLM's embedding space with a small **projector**, and splice them into the prompt as if they were words. Stage 1 trains only the projector, on captions. Stage 2 fine-tunes on GPT-generated visual conversations. The result was a surprisingly capable assistant that can see, trained on a handful of GPUs in about a day. This is the graduation project, and it uses everything you've built.

**Prerequisites:** 17, 18, 22.
**Toolbox:** PyTorch. **Your** modules 17/18 LLM code + LoRA, **your** module 22 CLIP/ViT code. Pretrained weights for both are allowed (e.g. OpenAI CLIP ViT-B/16 or SigLIP, and SmolLM2-360M-Instruct), loaded into your implementations.

## Learning path (basic → advanced)

1. **Families of VLMs:** cross-attention (Flamingo) vs Q-Former (BLIP-2) vs simple projection (LLaVA).
2. **Visual tokens:** which encoder layer to take features from, CLS vs patch tokens, how many tokens per image.
3. **The projector:** linear (LLaVA) vs 2-layer MLP (LLaVA-1.5).
4. **Sequence construction:** an `<image>` placeholder replaced by projected embeddings; loss masking for image and prompt tokens.
5. **Stage 1, feature alignment:** frozen encoder + frozen LLM, train the projector on image–caption pairs.
6. **Stage 2, visual instruction tuning:** unfreeze the LLM (full or LoRA), train on multi-turn visual conversations.
7. **How the instruction data was made:** GPT-4 prompted with captions and boxes (read the data section).
8. **Evaluation:** captioning, VQA-style exact match, qualitative probes; hallucination (object-existence probing, POPE).
9. **Resolution and efficiency:** token counts, AnyRes/tiling (conceptually), token pooling.

## Reading the paper

- Pass 1: abstract, the architecture figure, and the example conversations.
- Pass 2: the **GPT-assisted visual instruction data generation** section (how the training data was made), then the **visual instruction tuning** section: architecture and the **two-stage training**. Write down exactly which parameters train in each stage.
- Then read LLaVA-1.5 (below) for the MLP projector and the data-mix improvements you'll adopt.
- Pass 3: the experiments and limitations. Which failure modes do you see in yours?

## Additional resources

- Liu et al. (2023), [*Improved Baselines with Visual Instruction Tuning*](https://arxiv.org/abs/2310.03744) (LLaVA-1.5).
- Alayrac et al. (2022), [*Flamingo: a Visual Language Model for Few-Shot Learning*](https://arxiv.org/abs/2204.14198)
- Li et al. (2023), [*BLIP-2*](https://arxiv.org/abs/2301.12597)
- Beyer et al. (2024), [*PaliGemma: A versatile 3B VLM for transfer*](https://arxiv.org/abs/2407.07726)
- Li et al. (2023), [*Evaluating Object Hallucination in Large Vision-Language Models*](https://arxiv.org/abs/2305.10355) (POPE).
- Hugging Face, [*SmolVLM*](https://huggingface.co/blog/smolvlm), for small-VLM design choices.
- Data: [LLaVA-Pretrain (LCS-558K)](https://huggingface.co/datasets/liuhaotian/LLaVA-Pretrain) and [LLaVA-Instruct-150K](https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-150K). Subsets are fine.

## Exercises

| File | You build |
|---|---|
| `vlm.py` | Projector, image-token splicing, VLM forward with loss masking, generation |
| `data.py` | Stage 1 caption and stage 2 conversation datasets, collation with image placeholders |
| `train.py` | Two-stage training with freezing control (and your LoRA for stage 2) |
| `eval.py` | Caption samples, VQA-style exact match, a POPE-style hallucination probe, a demo loop |

## Graduation challenge

- [ ] Shape test: for a batch with 1 image of 196 patch tokens and a prompt of length L, the LLM input is length 196 + L − 1 (placeholder replaced), and labels are masked everywhere except the assistant response.
- [ ] Freezing test: after a stage 1 step, only projector parameters have changed (checksum every parameter).
- [ ] After stage 1, your VLM writes relevant (if bland) captions for 10 unseen images.
- [ ] After stage 2, it answers simple questions ("What colour is the car?", "How many people are there?", "What is unusual about this image?") on 20 held-out images of your choosing. Report how many it gets right.
- [ ] A POPE-style probe ("Is there a {object} in the image?" for present and absent objects): report accuracy and the yes-bias.
- [ ] A final write-up in NOTES.md: an architecture diagram you drew, training costs, what worked, failure cases, and what you'd do with 10× the compute.

## Feynman checks

1. Why freeze the LLM in stage 1?
2. Why can a small projector be enough to make an LLM "see"?
3. Why do VLMs hallucinate objects, and how would you reduce it?
4. Trace one image from pixels to the LLM's next-token logits, naming every module you wrote along the way.

> *The best way to predict the future is to invent it.*
>
> Alan Kay, Xerox PARC, 1971

## After this

Look at the **After graduation** list in the [main README](../../README.md). You've built everything in this curriculum from scratch. Pick a frontier, read its landmark paper, and design your own module in the same format.
