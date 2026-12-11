# ML Zero to Hero

From a single neuron to a vision-language model, one landmark paper at a time, with every line of code written by you.

You only need to know **Python** and high-school maths. Everything else is built up here, in order.

<!-- progress:start -->
![progress](https://img.shields.io/badge/progress-0%25-lightgrey) ![modules](https://img.shields.io/badge/modules-0%2F24-blue) ![streak](https://img.shields.io/badge/streak-0%20days-orange) ![hours](https://img.shields.io/badge/hours-0-purple) ![rank](https://img.shields.io/badge/rank-Curious%20Beginner-yellow)

**Now on:** Module 00: Math & NumPy toolkit. *Updated by `bin/progress` on 2026-12-09.*
<!-- progress:end -->

---

## How it works

Every module has **one landmark paper** at its centre. You read it, learn what it depends on, build it from scratch, and pass a graduation challenge before you move on.

```mermaid
flowchart LR
    A[Read the module README] --> B[Learn from the resources]
    B --> C[Read the landmark paper]
    C --> D[bin/start NN: copy templates]
    D --> E[Implement in workspace/]
    E --> F[Write NOTES.md in your own words]
    F --> G{Graduation challenge passed?}
    G -- no --> B
    G -- yes --> H[bin/progress done NN graduated]
    H --> I[Next module]
```

| Folder | What lives there | Who edits it |
|---|---|---|
| `modules/NN-name/README.md` | The module syllabus: ordered topics, the paper, resources, exercises, graduation criteria | Curriculum only |
| `modules/NN-name/exercises/` | **Templates**: function names, signatures, expected input/output. No implementations. | Nobody. Copy, don't edit. |
| `workspace/` | **Your** code and notes. Created by `bin/start`. | You, and only you |
| `workspace/forge/` | Your own deep-learning library, which grows from module 00 to 10 | You |
| `PROGRESS.md` | Your checklist | You (by hand or with `bin/progress done`) |
| `progress/log.csv` | Your study-session log, which powers streaks and badges | You, via `bin/progress log` |

### The rules

1. **Copy, don't edit.** Templates stay pristine so they can be reused. Run `bin/start 03` to copy module 03 into `workspace/`.
2. **From scratch until efficiency forces otherwise.** Modules 00–10 use NumPy only, on top of your own autograd library (`forge`). From module 11 on you use PyTorch.
3. **The earn-it rule.** You may use a library component (`torch.nn.Linear`, `nn.LSTM`, `F.scaled_dot_product_attention`, …) only after you've implemented the equivalent yourself in an earlier module.
4. **No AI-written code or notes.** See [AI_POLICY.md](AI_POLICY.md). AI may help with curriculum order and finding resources, and nothing else.
5. **Graduate before advancing.** Each module ends with measurable criteria. Hit them before moving on.

### Quick start

You need [uv](https://docs.astral.sh/uv/getting-started/installation/). It installs Python 3.12 for you if you don't have it.

```bash
uv sync                                # creates .venv with numpy, matplotlib and jupyter
export PYTHONPATH="$PWD/workspace"     # so `import forge` works everywhere
bin/start 00                           # copies module 00 templates into workspace/
uv run python path/to/script.py        # or `source .venv/bin/activate` and use python directly
```

Then open [`modules/00-foundations/README.md`](modules/00-foundations/README.md).

Later modules need more packages, kept in optional groups in `pyproject.toml`: `torch` from module 11 and `llm` from module 14. When you reach one, add it to `default-groups` in `pyproject.toml` and run `uv sync` again. A plain `uv sync` removes any group that isn't listed there. On Colab or Kaggle, torch and transformers come preinstalled; `pip install` anything else you need.

### Tracking progress, streaks and badges

```bash
bin/progress                              # dashboard: rank, progress bars, streak, heatmap, badges, what's next
bin/progress log 45 derived BN backward   # log a 45-minute session (optional note)
bin/progress done 03 paper                # tick a step: resources | paper | exercises | notes | graduated
bin/progress done 03 graduated            # graduate a module and celebrate 🎓
bin/progress done 03 paper --undo         # untick a step
```

- **Streaks** count consecutive days with a logged session *or* a commit that touches `workspace/`. Missed today? The streak survives until midnight.
- **Badges** come from graduating modules (02 is *Autograd Author*, 13 is *All You Need*, …), from streaks (3, 7, 14, 30, 60, 100 and 365 days) and from hours logged.
- **Ranks** climb from *Curious Beginner* to *Zero-to-Hero* as you graduate modules.
- `log` and `done` also refresh the progress badges at the top of this README, so your GitHub page shows your journey. Commit and push them along with your work.

### The website

The curriculum and your notes are also a website, built with MkDocs Material and published to GitHub Pages on every push to `main`.

```bash
bin/site            # preview at http://127.0.0.1:8000/ml-zero-to-hero/, reloads as you edit
bin/site build      # build into .site/out
```

Notes written in Obsidian, including Zotero annotation exports, are converted as the site is built, so `![[embeds]]`, `[[wikilinks]]` and callouts all render.

### How to read a paper

Use the three-pass method from S. Keshav's [*How to Read a Paper*](http://ccr.sigcomm.org/online/files/p83-keshavA.pdf):

1. **Pass 1 (10 min):** title, abstract, intro, section headings, figures, conclusion. What problem, what claim?
2. **Pass 2 (1 h):** read the whole thing and skip proofs. Mark everything you don't understand. Those marks are your study list.
3. **Pass 3 (after implementing):** re-read it. You'll now understand details you skimmed past before.

Each module README tells you which sections to concentrate on.

---

## The curriculum

```mermaid
flowchart TD
    subgraph P0[Phase 0: Foundations]
        M00[00 Math + NumPy]
    end
    subgraph P1[Phase 1: Neural nets from scratch, NumPy]
        M01[01 Perceptron] --> M02[02 Backprop] --> M03[03 Deep MLPs] --> M04[04 Optimizers] --> M05[05 Regularization + Norm]
    end
    subgraph P2[Phase 2: Sequences from scratch, NumPy]
        M06[06 Neural LM] --> M07[07 word2vec] --> M08[08 RNN/LSTM] --> M09[09 Attention]
    end
    subgraph P3[Phase 3: Vision + the switch to PyTorch]
        M10[10 CNN] --> M11[11 PyTorch] --> M12[12 ResNet]
    end
    subgraph P4[Phase 4: Transformers and LLMs, PyTorch]
        M13[13 Transformer] --> M14[14 BPE] --> M15[15 GPT] --> M16[16 Scaling] --> M17[17 Modern LLM] --> M18[18 Fine-tuning + Alignment]
    end
    subgraph P5[Phase 5: Modern vision and multimodal]
        M19[19 ViT] --> M20[20 VAE] --> M21[21 Diffusion] --> M22[22 CLIP] --> M23[23 Capstone: VLM]
    end
    M00 --> M01
    M05 --> M06
    M09 --> M10
    M12 --> M13
    M18 --> M19
```

The effort figures are rough focused hours, including reading. Expect to go over on some modules.

### Phase 0: Foundations

| # | Module | Landmark paper | Effort |
|---|---|---|---|
| 00 | [Math & NumPy toolkit](modules/00-foundations/README.md) | Parr & Howard (2018), [*The Matrix Calculus You Need For Deep Learning*](https://arxiv.org/abs/1802.01528) | 20–40 h |

### Phase 1: Neural networks from scratch (NumPy)

| # | Module | Landmark paper | Effort |
|---|---|---|---|
| 01 | [Perceptron & linear models](modules/01-perceptron-linear-models/README.md) | Rosenblatt (1958), [*The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain*](https://doi.org/10.1037/h0042519) | 10–15 h |
| 02 | [Backpropagation & autograd](modules/02-backprop-autograd/README.md) | Rumelhart, Hinton & Williams (1986), [*Learning Representations by Back-Propagating Errors*](https://doi.org/10.1038/323533a0) | 15–20 h |
| 03 | [Training deep MLPs](modules/03-training-deep-mlps/README.md) | Glorot & Bengio (2010), [*Understanding the Difficulty of Training Deep Feedforward Neural Networks*](https://proceedings.mlr.press/v9/glorot10a/glorot10a.pdf) | 20–30 h |
| 04 | [Optimizers](modules/04-optimizers/README.md) | Kingma & Ba (2014), [*Adam: A Method for Stochastic Optimization*](https://arxiv.org/abs/1412.6980) | 10–15 h |
| 05 | [Regularization & normalization](modules/05-regularization-normalization/README.md) | Ioffe & Szegedy (2015), [*Batch Normalization*](https://arxiv.org/abs/1502.03167) | 15–20 h |

### Phase 2: Sequences & language from scratch (NumPy)

| # | Module | Landmark paper | Effort |
|---|---|---|---|
| 06 | [Neural language models](modules/06-neural-language-models/README.md) | Bengio et al. (2003), [*A Neural Probabilistic Language Model*](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf) | 15–20 h |
| 07 | [Word embeddings](modules/07-word-embeddings/README.md) | Mikolov et al. (2013), [*Efficient Estimation of Word Representations in Vector Space*](https://arxiv.org/abs/1301.3781) | 10–15 h |
| 08 | [RNNs & LSTMs](modules/08-rnn-lstm/README.md) | Hochreiter & Schmidhuber (1997), [*Long Short-Term Memory*](https://doi.org/10.1162/neco.1997.9.8.1735) | 20–30 h |
| 09 | [Seq2seq & attention](modules/09-seq2seq-attention/README.md) | Bahdanau, Cho & Bengio (2014), [*Neural Machine Translation by Jointly Learning to Align and Translate*](https://arxiv.org/abs/1409.0473) | 20–25 h |

### Phase 3: Vision, and the switch to PyTorch

| # | Module | Landmark paper | Effort |
|---|---|---|---|
| 10 | [CNNs from scratch](modules/10-cnn-from-scratch/README.md) | LeCun et al. (1998), [*Gradient-Based Learning Applied to Document Recognition*](http://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf) | 20–30 h |
| 11 | [PyTorch transition](modules/11-pytorch-transition/README.md) | Paszke et al. (2019), [*PyTorch: An Imperative Style, High-Performance Deep Learning Library*](https://arxiv.org/abs/1912.01703) | 10–15 h |
| 12 | [Deep residual networks](modules/12-resnet/README.md) | He et al. (2015), [*Deep Residual Learning for Image Recognition*](https://arxiv.org/abs/1512.03385) | 15–25 h |

### Phase 4: Transformers & large language models (PyTorch)

| # | Module | Landmark paper | Effort |
|---|---|---|---|
| 13 | [The Transformer](modules/13-transformer/README.md) | Vaswani et al. (2017), [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) | 25–35 h |
| 14 | [Tokenization (BPE)](modules/14-tokenization-bpe/README.md) | Sennrich, Haddow & Birch (2015), [*Neural Machine Translation of Rare Words with Subword Units*](https://arxiv.org/abs/1508.07909) | 10–15 h |
| 15 | [GPT](modules/15-gpt/README.md) | Radford et al. (2019), [*Language Models are Unsupervised Multitask Learners*](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (GPT-2) | 25–35 h |
| 16 | [Scaling & efficient training](modules/16-scaling-efficient-training/README.md) | Hoffmann et al. (2022), [*Training Compute-Optimal Large Language Models*](https://arxiv.org/abs/2203.15556) (Chinchilla) | 20–30 h |
| 17 | [Modern LLM architecture](modules/17-modern-llm-architecture/README.md) | Touvron et al. (2023), [*LLaMA: Open and Efficient Foundation Language Models*](https://arxiv.org/abs/2302.13971) | 20–25 h |
| 18 | [Fine-tuning & alignment](modules/18-finetuning-alignment/README.md) | Ouyang et al. (2022), [*Training Language Models to Follow Instructions with Human Feedback*](https://arxiv.org/abs/2203.02155) (InstructGPT) | 25–35 h |

### Phase 5: Modern vision & multimodal (PyTorch)

| # | Module | Landmark paper | Effort |
|---|---|---|---|
| 19 | [Vision Transformer](modules/19-vision-transformer/README.md) | Dosovitskiy et al. (2020), [*An Image is Worth 16x16 Words*](https://arxiv.org/abs/2010.11929) | 15–20 h |
| 20 | [Variational autoencoders](modules/20-vae/README.md) | Kingma & Welling (2013), [*Auto-Encoding Variational Bayes*](https://arxiv.org/abs/1312.6114) | 15–20 h |
| 21 | [Diffusion models](modules/21-diffusion/README.md) | Ho, Jain & Abbeel (2020), [*Denoising Diffusion Probabilistic Models*](https://arxiv.org/abs/2006.11239) | 25–35 h |
| 22 | [CLIP](modules/22-clip/README.md) | Radford et al. (2021), [*Learning Transferable Visual Models From Natural Language Supervision*](https://arxiv.org/abs/2103.00020) | 20–25 h |
| 23 | [Capstone: vision-language model](modules/23-capstone-vlm/README.md) | Liu et al. (2023), [*Visual Instruction Tuning*](https://arxiv.org/abs/2304.08485) (LLaVA) | 30–50 h |

### After graduation

These are open-ended topics with no module yet. Pick any of them:

- **Mixture of Experts**: Shazeer et al. (2017), [*Outrageously Large Neural Networks*](https://arxiv.org/abs/1701.06538)
- **State-space models**: Gu & Dao (2023), [*Mamba*](https://arxiv.org/abs/2312.00752)
- **Reinforcement learning**: Schulman et al. (2017), [*Proximal Policy Optimization*](https://arxiv.org/abs/1707.06347)
- **Quantization**: Dettmers et al. (2022), [*LLM.int8()*](https://arxiv.org/abs/2208.07339)
- **Interpretability**: Elhage et al. (2021), [*A Mathematical Framework for Transformer Circuits*](https://transformer-circuits.pub/2021/framework/index.html)

---

## Companion resources (used throughout)

- Andrej Karpathy, [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) (video series; **watch, close it, then implement from memory**)
- Simon Prince, [*Understanding Deep Learning*](https://udlbook.github.io/udlbook/) (free book, excellent figures)
- Goodfellow, Bengio & Courville, [*Deep Learning*](https://www.deeplearningbook.org/) (free book, the reference text)
- Zhang et al., [*Dive into Deep Learning*](https://d2l.ai/) (free book)
- Michael Nielsen, [*Neural Networks and Deep Learning*](http://neuralnetworksanddeeplearning.com/) (free book, gentlest start)
- Stanford [CS231n notes](https://cs231n.github.io/) (vision) and [CS224n](https://web.stanford.edu/class/cs224n/) (language)

## Hardware

- **Modules 00–12** run on a laptop CPU. Module 12 is faster with a GPU.
- **Modules 13–23** want a GPU. A free [Google Colab](https://colab.research.google.com/) or [Kaggle](https://www.kaggle.com/code) GPU is enough for every graduation challenge. Each module's README gives sizes that fit.
