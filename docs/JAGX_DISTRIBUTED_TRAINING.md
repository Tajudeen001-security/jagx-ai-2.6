# JagX distributed training

JagX supports single-process training on one device and multi-process data-parallel
training through PyTorch DistributedDataParallel (DDP).

## Multi-GPU launch

Use one process per visible GPU on a single host:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 make train-2b-multi GPUS=4 DATA_DIR=data/processed/jagx-streaming
```

The launcher uses `torchrun --standalone`; every process reads the same audited
memory-mapped token shards. Each rank samples different training windows, while
DDP synchronizes gradients. Gradient accumulation uses `no_sync()` on all but
the final micro-batch to avoid unnecessary all-reduces. Only rank zero evaluates,
writes checkpoints and emits training logs; early-stop decisions are broadcast
to every rank.

## Requirements and limits

- A CUDA-enabled PyTorch build, compatible NVIDIA drivers, and NCCL.
- One visible CUDA GPU per process; use a single node for this launcher.
- The existing 2B profile still requires BF16 support, at least 70 GiB free VRAM
  per participating device under the current conservative preflight, and at
  least 40B audited training tokens.
- DDP replicates the model on every GPU. It improves throughput but does not
  split model weights or optimizer states across GPUs. It therefore does not
  make a 2B model fit on several smaller GPUs.
- For model/optimizer-state sharding, JagX still needs a separately tested FSDP
  implementation and multi-node orchestration. Do not lower the memory gate
  based only on GPU count.
- Keep checkpoints and corpus data on storage visible to every process.
- Do not run multi-GPU training on production inference hardware.

The Vercel Sandbox used for CPU-side tests is not a CUDA training host. A successful
unit-test run does not demonstrate that GPU training has started or that the 2B
model fits a given machine.
