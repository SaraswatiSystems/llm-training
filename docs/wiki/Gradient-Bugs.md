# Six FP16 gradient bugs, and how each was found

[Home](index.md) · Previous: [Memory and Precision](Memory-and-Precision.md) · Related: [Limitations and FAQ](Limitations-and-FAQ.md)

This framework trains GPT-2 on one RTX 3090 with its own CUDA kernels and a hand-written backward pass. Matrix multiplications run in FP16; weights and optimizer state are FP32.

A GPT-2 Large run (719M parameters, batch 8, context 256) stalled. Around step 25,000, 56% of logged steps had a gradient norm above 10, and from step 26,000 almost all did (99-100%). The trainer skips updates above the threshold, so every update was skipped. There was no NaN. The best validation loss was 3.9612 at step 22,000.

The cause was a set of gradient bugs. The loss value was correct in all of them, so the loss curve did not flag them. Four were fixed in release 1.0.1 and two more in 1.1.0.

## How gradient error is measured

"Error" is the relative L2 distance between the trainer's gradient and a reference gradient, for the same weights and batch. Three references were used.

1. **Independent.** PyTorch autograd on CPU, given weights and batches dumped from the trainer. It shares no code with the trainer.
2. **Per operation, FP64.** Capture one kernel's inputs and redo its arithmetic in FP64.
3. **Gain reference.** The trainer's own backward pass with the loss gradient multiplied by 2^10 and the parameter gradients divided by 2^10 afterwards. This is exact in FP32 and lifts gradients out of the FP16 underflow range. It shares code with the trainer, so it only detects scale-dependent error.

Noise floor: the gain-lifted gradients still differed from the independent reference by 1.1-1.5%, so smaller differences are not evidence of underflow.

## 1. A data race in the cross-entropy kernel

**Symptom.** Occasional gradient-norm spikes. Calling the kernel twice on identical inputs gave different gradients.

**Isolation.** Repeat the call and compare bits. 299 of 299 repeats differed.

**Root cause.** The kernel turns each row of logits into `softmax / N` in place, each thread scaling its own columns. Thread 0 then subtracted `1/N` at the target column with no barrier, although another thread usually owned that column. Depending on timing, the update was applied, lost, or applied before the scaling.

**Fix.** The thread that owns the target column applies the `-1/N` in its own loop.

**Result.** 1,000 calls bit-identical and equal to an FP64 reference. On frozen step-22,000 weights, steps with norm above 10 fell from 33 to 3 of 600. This alone did not cure the stall: a resume from step 22,000 reached validation loss 4.2057 at step 25,000.

## 2. FP16 underflow in the attention backward

**Symptom.** With the first fix applied, a resumed run still climbed with the tensor-core attention kernel and stayed flat with a cuBLAS attention path.

**Isolation.** Reproducing the kernel's arithmetic on CPU showed where.

**Root cause.** The loss is averaged over the N tokens of a batch, so every upstream gradient carries a factor `1/N`. At Large the median magnitude of dO (the gradient of the attention output) was about 3e-7. The kernel cast dO to FP16 unscaled. FP16's smallest normal number is 2^-14 (about 6.1e-5); below that it keeps few significant bits, so products were quantised with a systematic bias.

**Fix.** Per block of 64 query rows, scale dO by the power of two that brings its largest value into [0.5, 1), and divide the outputs by the same factor in FP32.

| Last-layer attention gradient | Error before | Error after |
|---|---|---|
| Query | 103% | 0.61% |
| Key | 81% | 0.41% |
| Value | 2.5% | 0.02% |

Cost: +0.2% to +0.5% step time. A 3,060-step resume had 1 of 306 logged steps above norm 10, and validation loss 3.8832 at step 25,000.

## 3. The output-layer backward flushed the loss gradient to zero

**Symptom.** None in the training curves.

**Isolation.** Measure every backward matrix multiplication against FP64 on captured inputs. The worst single one was only 4.8% off, yet the whole model was 11.2% off. Lifting only this cast cut the whole-model error to 1.24%.

**Root cause.** The gradient of the loss with respect to the logits has no entry larger than `1/N`, and most are far smaller (median 3.2e-10 at Large). The output layer's backward cast this matrix to FP16 unscaled, and 89% of the entries became exactly zero.

**Fix.** Cast with a fixed power-of-two scale `2^floor(log2(N))` and undo it through the multiplication's alpha. Entries are bounded by `1/N`, so the scaled cast cannot overflow.

| Whole-model error vs independent reference | Before | After |
|---|---|---|
| Large, step-22,000 weights | 11.2% | 1.45% |
| Small, at initialisation | 3.52% | 0.36% |

Cost: 0.0% to +0.3% step time.

## 4. An aliased buffer in a fused feed-forward backward

**Symptom.** None. This path runs only with `--fp16_cache` and dropout 0; the stalled run used dropout 0.1.

**Isolation.** Per-operation check against FP64: the operation was 67% off, against 3.4e-6 with separate buffers.

**Root cause.** One library call computes "matmul, then multiply by GELU' of the pre-activation". The pre-activation buffer was passed both as auxiliary input and as output. The output overwrote the input before it was read, so GELU' became roughly 0.5. This is not an FP16 effect.

**Fix.** A separate scratch buffer. Cost: +0.6% to +0.8% step time, on that path only (one A/B pair).

## 5. Gradient accumulation made underflow worse

**Symptom.** With `--accum_steps` above 1 the gradient error grew with tokens per update.

**Isolation.** Large, 200,000-step weights, error vs the gain reference:

| Configuration | Tokens per backward pass | Error |
|---|---|---|
| Context 1024, batch 2 | 2,048 | 1.8% |
| 4 micro-batches of 2, `1/4` on each loss gradient (1.0.1) | 8,192 | about 7.6% |
| 4 micro-batches of 2, `1/4` applied once afterwards (1.1.0) | 2,048 | 1.8% |

In high precision, accumulated and single-batch gradients agreed to about 0.2%, so the accumulation logic was right.

**Root cause.** The trainer multiplied each micro-batch's loss gradient by `1/k` before the backward pass. That made every block gradient `k` times smaller, deeper into FP16 underflow.

**Fix (1.1.0).** Accumulate unscaled micro-batch gradients and divide by `k` once, in FP32 (`training/train_gpt2_gpu.py`). Large at context 1024, 4 micro-batches of 2: error fell from about 7.6% to 1.8%, the level of one micro-batch.

## 6. Underflow inside the transformer blocks

**Symptom.** Fix 5 only restores the one-micro-batch level; error still grew with tokens per update.

**Isolation.** A gain sweep (4,096 tokens, context 512, batch 8). Multiply the loss gradient by a power-of-two gain G and divide the parameter gradients by G:

| Gain | 1 | 2 | 4 | 16 | 64 | 256 |
|---|---|---|---|---|---|---|
| Error | 4.11% | 1.86% | 0.88% | 0.24% | 0.11% | 0.11% |

**Root cause.** The scale from fix 3 is removed again where the output layer hands its gradient to the blocks. Every FP16 cast inside the blocks still sees values of order `1/N`.

**Fix (1.1.0, opt-in).** `--carry_grad_scale` keeps the power-of-two scale through the whole backward pass and divides it out inside the optimizer step.

| Model | Error without | Error with |
|---|---|---|
| Large, context 1024, batch 4 | 4.3% | 0.11% |
| Small | 0.95% | 0.03% |

It costs 0.6% to 1.0% step time. Paired Small runs (two seeds, 2,000 steps) showed no difference in validation loss, so it is off by default. Recommended with accumulation and above about 2,048 tokens per update.

## What the trained models show

| Run | Outcome |
|---|---|
| Large, context 256, before fixes | Stalled near step 25,500. Best validation 3.9612 at step 22,000. |
| Large, context 256, after four fixes, 100,000 steps | No skipped updates. Full-split validation 3.1551 ± 0.0048. |
| Large, context 1024, batch 2, 200,000 steps | One skipped update. 2.7741 ± 0.0050. |
| Same model, 50,000 more updates (4 micro-batches of 2) | No skipped updates. 2.6597 ± 0.0052. |

The last run saw twice the training tokens (819.2M against 409.6M), so its gain shows that more training helped, not what the fixes did.

## Limits

- **One seed** per long run.
- **The first fix is linked to the stall by inference only.**
- **The stable run changed more than the fixes.** It used FP32 optimizer moments and a skip threshold of 100; the stalled run used BF16 moments and 10. The fixes are sufficient there, not shown necessary one by one.
- **Shared-code references.** The tables for fixes 5 and 6 use the gain reference.
- **About 0.1% error remains** on Large with `--carry_grad_scale`. Its source is not identified.
- **Packing is not adopted.** `--pack_docs` is off by default. In short tests with 50 warm-up steps it stopped on the stall guard in 2 of 4 seeds; those tests used the consecutive-row loader that 1.1.2 replaced and have not been repeated.
- **Carry is opt-in.** The default path still has the block-level underflow at large tokens per update.
- **No matched quality comparison** of all fixes together. The only A/B covers fix 3 alone, on 20 validation batches.

## Lessons

1. A mean-reduced loss puts `1/N` on every gradient. Check each FP16 cast in the backward pass against 2^-14 at your largest `N`.
2. Per-operation checks can pass while the model fails: 4.8% worst case, 11.2% whole model.
3. Keep one reference that shares no code with the trainer. Call each kernel twice and compare bits.
4. A norm-threshold skip turns biased gradients into a silent freeze. Count skips and abort on a run of them (`--grad_skip_abort`).
