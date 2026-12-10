# Module 11: The PyTorch transition

> **Landmark paper:** Adam Paszke et al. (2019), [*PyTorch: An Imperative Style, High-Performance Deep Learning Library*](https://arxiv.org/abs/1912.01703), NeurIPS

**The story.** You've now built, by hand, every core idea inside a deep-learning framework: tensors, a dynamic autograd graph, modules, optimisers, convolutions. What you haven't got is speed: GPUs, fused kernels, memory management. PyTorch's design bet was "define-by-run": the graph is built as Python executes, exactly like your `forge`. This module is a **parity check**. You prove your library computes the same numbers as PyTorch, then retire it and keep the speed.

**Prerequisites:** 10 (and everything before it).
**Toolbox:** `torch`, `torchvision` (datasets only), `numpy`, `matplotlib`. Install by adding `"torch"` to `default-groups` in `pyproject.toml`, then running `uv sync`.

## The earn-it rule, made concrete

From now on, you may use a PyTorch component only once you've built its equivalent yourself:

| Unlocked now (you built it) | Still locked (you'll build it first) |
|---|---|
| `torch.Tensor` ops, `autograd`, `nn.Module`, `nn.Parameter` | `nn.MultiheadAttention`, `nn.Transformer*`, `F.scaled_dot_product_attention` (until 13) |
| `nn.Linear`, `nn.Embedding`, `nn.Conv2d`, `nn.MaxPool2d`, activations | Hugging Face model classes (you may load **weights** only, from 15 on) |
| `nn.BatchNorm1d/2d`, `nn.LayerNorm`, `nn.Dropout` | `nn.RMSNorm`, any RoPE helper (until 17) |
| `nn.RNN/LSTM/GRU`, `F.cross_entropy`, `torch.optim.SGD/Adam/AdamW`, LR schedulers, `clip_grad_norm_` | `peft`, `trl` (never; you build LoRA/DPO in 18) |
| `torchvision.datasets`, `DataLoader` (the batching you wrote in 00) | `diffusers`, `open_clip` (weights only, for comparison) |

## Learning path (basic → advanced)

1. **Tensors:** dtype, device, shape; NumPy interop (`from_numpy`, shared memory).
2. **Autograd:** `requires_grad`, `.backward()`, `.grad`, `no_grad`, `detach`. Map each to your `forge`.
3. **`nn.Module`:** parameters, buffers, `state_dict`, `train()`/`eval()`.
4. **Custom `torch.autograd.Function`:** your own forward/backward inside PyTorch.
5. **Data pipeline:** `Dataset`, `DataLoader`, workers, pinned memory.
6. **The canonical training loop:** device placement, `zero_grad` → forward → loss → backward → step, evaluation, checkpointing.
7. **GPU basics:** why GPUs are fast (parallel matmul), host↔device transfer cost, `torch.cuda.synchronize()` for honest timing.
8. **Reproducibility:** seeds, determinism flags.
9. **Experiment hygiene:** logging, config dicts, saving runs.

## Reading the paper

It's short and readable.
- Pass 1: abstract, and the design principles ("be Pythonic", "put researchers first", "provide pragmatic performance", "worse is better").
- Pass 2: the sections on the **autograd** and the **memory management** (caching allocator, reference counting). Compare them with how your `forge` handles memory.
- Note the performance evaluation, and what "imperative" costs vs graph-mode frameworks.

## Additional resources

- [PyTorch: Learn the Basics](https://pytorch.org/tutorials/beginner/basics/intro.html) (official tutorials).
- [PyTorch autograd mechanics](https://pytorch.org/docs/stable/notes/autograd.html)
- [Extending PyTorch with `autograd.Function`](https://pytorch.org/docs/stable/notes/extending.html)
- Horace He, [*Making Deep Learning Go Brrrr From First Principles*](https://horace.io/brrr_intro.html): compute vs memory-bandwidth vs overhead.

## Exercises

| File | You build |
|---|---|
| `parity.py` | Copy weights between your `forge` models and PyTorch equivalents; compare outputs and grads |
| `custom_function.py` | Your im2col convolution as a `torch.autograd.Function` |
| `train_loop.py` | A reusable PyTorch training/eval loop with checkpointing |
| `benchmark.py` | Timing: `forge` vs PyTorch CPU vs PyTorch GPU |

> *Beware of bugs in the above code; I have only proved it correct, not tried it.*
>
> Donald Knuth, memo to Peter van Emde Boas, 1977

## Graduation challenge

- [ ] Parity: your module 03 MLP and module 10 LeNet-5, loaded with identical weights in `forge` and PyTorch, give outputs **and** parameter gradients that match to `1e-6` (use float64).
- [ ] Your `autograd.Function` conv passes `torch.autograd.gradcheck`.
- [ ] Benchmark table: one LeNet-5 training epoch in `forge` vs PyTorch-CPU vs PyTorch-GPU (Colab is fine).
- [ ] Your `train_loop.py` retrains LeNet-5 to ≥ 98.8% and can resume from a checkpoint mid-training with an identical loss curve.

## Feynman checks

1. What does `loss.backward()` do in PyTorch, in terms of your own `forge` implementation?
2. Why must you call `torch.cuda.synchronize()` before stopping a timer?
3. What's the difference between a parameter and a buffer? Give an example of each from your earlier modules.
4. Why does `model.eval()` matter? Name two layers that behave differently.

## Stretch

- Profile one training step with `torch.profiler` and identify the slowest op.
