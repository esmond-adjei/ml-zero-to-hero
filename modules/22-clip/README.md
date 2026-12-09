# Module 22: CLIP

> **Landmark paper:** Alec Radford, Jong Wook Kim et al. (2021), [*Learning Transferable Visual Models From Natural Language Supervision*](https://arxiv.org/abs/2103.00020)

**The story.** Image classifiers were trained on fixed label sets such as "the 1,000 ImageNet classes", so they couldn't recognise anything else. CLIP instead learned from 400 million (image, caption) pairs scraped from the web, with one simple objective: pull each image's embedding towards its own caption's embedding and away from everyone else's. The result reads images and text into **one shared space**. It can classify into categories it has never seen, just by embedding "a photo of a {label}". CLIP's encoder became the "eyes" of text-to-image models and of vision-language assistants. In this module you train your own CLIP and run zero-shot classification.

**Prerequisites:** 13 (text transformer), 19 (ViT).
**Toolbox:** PyTorch per the earn-it rule. `open_clip` / `transformers` for **weights and reference outputs only**.

## Learning path (basic → advanced)

1. **Representation learning without labels:** self-supervised vs language-supervised.
2. **Contrastive learning:** positives, negatives, and the **InfoNCE** loss; SimCLR as the image-only precursor.
3. **The CLIP objective:** an N×N similarity matrix, symmetric cross-entropy over rows and columns.
4. **Temperature:** a learnable logit scale, and why it's clamped.
5. **Two towers:** an image encoder (your ViT) and a text encoder (your Transformer, causal, EOT-token pooling); projections and L2 normalisation.
6. **Batch size matters:** more in-batch negatives, better signal.
7. **Zero-shot classification:** prompt templates, prompt ensembling, class-embedding classifiers.
8. **Linear probes** as a representation-quality benchmark.
9. **Robustness and failure modes:** distribution shift, typographic attacks, social bias.
10. **Successors:** SigLIP's sigmoid loss (no global softmax).

## Reading the paper

The paper is long (48 pages), so target it.
- Pass 1: abstract, **Figure 1** (the method summary) and the zero-shot vs linear-probe headline results.
- Pass 2: **section 2 (approach)**: the dataset, the "choosing an efficient pre-training method" story (why contrastive beat predicting captions), and **Figure 3** (numpy-like pseudocode of the core). Read Figure 3 only **after** writing your own loss, and compare.
- Then **section 3.1 (zero-shot transfer)**, including prompt engineering and ensembling.
- Pass 3: skim the robustness and limitations/broader-impacts sections.

## Additional resources

- Chen et al. (2020), [*A Simple Framework for Contrastive Learning of Visual Representations*](https://arxiv.org/abs/2002.05709) (SimCLR).
- van den Oord, Li & Vinyals (2018), [*Representation Learning with Contrastive Predictive Coding*](https://arxiv.org/abs/1807.03748) (InfoNCE).
- Zhai et al. (2023), [*Sigmoid Loss for Language Image Pre-Training*](https://arxiv.org/abs/2303.15343) (SigLIP).
- Jia et al. (2021), [*ALIGN*](https://arxiv.org/abs/2102.05918)
- Lilian Weng, [*Contrastive Representation Learning*](https://lilianweng.github.io/posts/2021-05-31-contrastive/)
- Goh et al. (2021), [*Multimodal Neurons in Artificial Neural Networks*](https://distill.pub/2021/multimodal-neurons/) (Distill).

## Data

Flickr30k or a COCO Captions subset for real training. To debug quickly, use CIFAR-10 with templated captions ("a photo of a {class}").

## Exercises

| File | You build |
|---|---|
| `clip.py` | Image tower (your ViT), text tower (your Transformer), projections, learnable temperature |
| `loss.py` | Symmetric InfoNCE, SigLIP's sigmoid loss |
| `data.py` | Caption dataset, tokenisation (your module 14 tokenizer), image transforms |
| `zero_shot.py` | Prompt ensembling, zero-shot classifier, image↔text retrieval Recall@K, linear probe |

## Graduation challenge

- [ ] Loss check: with perfectly aligned embeddings the loss falls as temperature falls; with random ones it's ≈ log N. Verify both numerically.
- [ ] Your CLIP trained on Flickr30k/COCO (small towers, a few GPU-hours): image→text and text→image **Recall@5 well above chance** on 1k held-out pairs. Report R@1/5/10.
- [ ] Zero-shot CIFAR-10 with your model, and with prompt ensembling vs a single template.
- [ ] Load pretrained OpenAI CLIP ViT-B/32 weights into **your** towers. Your zero-shot CIFAR-10 accuracy should land near the reference's (within 1–2 points).
- [ ] A typographic-attack demo with the pretrained model: a photo of an apple with the word "iPod" written on it.

## Feynman checks

1. Why does contrastive learning need negatives? Where do they come from in CLIP?
2. Why does a bigger batch help contrastive training?
3. How does CLIP classify images into classes it was never trained on?
4. What does the temperature control, and why learn it?
5. Why was contrastive training more efficient than predicting the exact caption?

## Stretch

- Swap in the SigLIP loss and compare at small batch sizes.
- A tiny SimCLR on CIFAR-10 (image-only), then a linear probe. Compare with your CLIP's image tower.
