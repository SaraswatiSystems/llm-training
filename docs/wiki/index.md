# LLM Training Framework Wiki

The LLM Training Framework trains GPT-2 from scratch on one NVIDIA GPU, with no PyTorch in the training path. The forward pass, the hand-written backward pass, the optimizer and the GPU memory manager are all in this repository, in Python over custom CUDA kernels. The only Python dependency is NumPy.

This wiki teaches it in three ways: **read** the guides, **copy** the examples (the commands and Python examples here were run against release 1.0.0 on an RTX 3090; they were not all re-run for later releases), and **practise** with the labs.

> Release 1.1.0 is the training stack only, developed and tested on one GPU model, the RTX 3090. Read [Limitations and FAQ](Limitations-and-FAQ.md) before you plan a long run.
>
> **Do not use 1.0.0.** Version 1.0.0 has four gradient bugs, fixed in 1.0.1; see the [CHANGELOG](https://github.com/SaraswatiSystems/llm-training/blob/main/CHANGELOG.md). Three models trained with this code are on [Hugging Face](https://huggingface.co/saraswatisystems).

## Start here

| If you want to... | Go to |
|---|---|
| Build it and train your first model in 10 minutes | [Getting Started](Getting-Started.md) |
| Understand how the pieces fit together | [Core Concepts](Core-Concepts.md) |
| Practise with exercises and solutions | [Practice Labs](Practice-Labs.md) |
| Look something up quickly | [Cheat Sheet](Cheat-Sheet.md) |

## Guides

1. [Getting Started](Getting-Started.md): build the kernels, check the build, train 200 steps, generate text.
2. [Core Concepts](Core-Concepts.md): the layers of the system, one training step, the source tree.
3. [Training Guide](Training-Guide.md): every trainer option, recipes for Small, Medium and Large, the log, resuming, stability.
4. [Data and Tokenizer](Data-and-Tokenizer.md): text folders, the BPE tokenizer, token files and streaming.
5. [Checkpoints and Generation](Checkpoints-and-Generation.md): what is saved, when, and how to generate text.
6. [Model Architecture](Model-Architecture.md): the model, the layer contract, how to change the model without autograd.
7. [Memory and Precision](Memory-and-Precision.md): the VRAM pool, mixed precision, the options that trade speed for memory.
8. [Python API](Python-API.md): GPU arrays, operations, the model and the optimizer from your own script.
9. [Performance](Performance.md): measured speed, the PyTorch comparison, how to reproduce it.
10. [Tests and Troubleshooting](Tests-and-Troubleshooting.md): the test scripts and a table of common errors.

## Practise

- [Six FP16 Gradient Bugs](Gradient-Bugs.md): case study of six gradient bugs in the hand-written FP16 backward pass, how each was found, and what the trained models show.
- [Practice Labs](Practice-Labs.md): nine labs from beginner to advanced, each with hidden solutions.
- [Cheat Sheet](Cheat-Sheet.md): one page of the most used commands and calls.

## Suggested learning path

| Level | Read | Then do |
|---|---|---|
| Beginner | Getting Started, Core Concepts, Data and Tokenizer | Labs 1 to 3 |
| Intermediate | Training Guide, Checkpoints and Generation | Labs 4 to 6 |
| Advanced | Model Architecture, Memory and Precision, Python API, Performance | Labs 7 to 9 |

## Deep dives

Two longer documents sit next to this wiki:

- [Architecture](../architecture.md): how the trainer is put together, in full.
- [Optimisation](../optimisation.md): what makes it fast, with the measurement behind each decision.

## Licence

The software is source-available under PolyForm Noncommercial 1.0.0 or PolyForm Small Business 1.0.0, at your choice. Larger companies need a commercial licence. The binding terms are in [NOTICE](https://github.com/SaraswatiSystems/llm-training/blob/main/NOTICE); the [README](https://github.com/SaraswatiSystems/llm-training/blob/main/README.md#license) has a plain summary.
