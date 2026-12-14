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
- JagX now includes an optional FSDP2 model/optimizer-state sharding path; its
  CUDA/NCCL integration test must pass on the target host before production use.
  Multi-node orchestration remains outside this single-node launcher. Do not lower
  the memory gate based only on GPU count.
- Keep checkpoints and corpus data on storage visible to every process.
- Do not run multi-GPU training on production inference hardware.

The Vercel Sandbox used for CPU-side tests is not a CUDA training host. A successful
unit-test run does not demonstrate that GPU training has started or that the 2B
model fits a given machine.


## FSDP2 sharded training (PyTorch 2.15)

FSDP2 is an optional strategy in the dedicated 2B profile. It applies
`fully_shard` bottom-up to each transformer block and then the root model.
This shards parameters, gradients and optimizer state across the participating
CUDA ranks. The optimizer is created only after sharding.

Launch on one host:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 make train-2b-fsdp GPUS=4 DATA_DIR=data/processed/jagx-streaming
```

FSDP checkpoints use PyTorch Distributed Checkpoint (DCP): every rank participates
in saving/loading sharded model and optimizer state. Each evaluation writes a
step-specific checkpoint directory; an atomic latest/best pointer is published
only after the distributed save completes. Resume with:

```bash
torchrun --standalone --nproc_per_node=4 -m jagx.train \
  --config configs/jagx-2b-fsdp.json \
  --data-dir data/processed/jagx-streaming \
  --resume runs/jagx-2b-native-fsdp/checkpoint_fsdp_latest.pt
```

The FSDP profile retains the conservative per-GPU memory preflight. Sharding
reduces persistent per-rank parameter, gradient and optimizer-state storage,
but each transformer block still needs its unsharded working parameters during
computation, plus activations and communication buffers. Do not lower the
preflight until measured on the target GPU topology. Resume currently requires
the same world size because per-rank sampler RNG states are restored exactly.

FSDP2/DCP runtime validation on CUDA hardware is still required before treating
this strategy as production-ready. The CPU-only smoke-test environment cannot
prove GPU memory fit, NCCL stability, or throughput.


## Two-GPU FSDP2 smoke test

Run the architecture-level integration test on a CUDA host with exactly two
visible GPUs:

```bash
make fsdp-smoke GPUS=2
```

It uses the real small `JagXModel` (including tied token embedding/output
weights), applies the trainer's FSDP2 wrapper and gradient clipping, performs
an optimizer update, saves sharded model and optimizer state with DCP, changes
the model again, reloads the checkpoint, and checks that the original logits
are restored. It does not need the 2B corpus or the 70 GiB preflight.

This is a GPU/NCCL integration test, not a CPU substitute. It does not establish
2B memory fit, throughput, long-run stability, or model quality. Adding the
test to the repository does not mean it has been executed.


## FSDP2 initialization memory behavior

The FSDP2 trainer now constructs the initial model on CPU and applies
`fully_shard` before any full-model CUDA copy. PyTorch's FSDP2 API moves the
sharded parameters to the device mesh during sharding. This avoids the previous
full-model-on-every-GPU initialization peak; it does **not** eliminate the
initial full model copy in host RAM.

The trainer estimates host RAM as FP32 parameter bytes multiplied by the rank
count and 1.5x headroom, and checks Linux `MemAvailable` before allocating the
model. For the 2,013,382,656-parameter target, that is approximately 11.25 GiB
per rank, or 45 GiB across four ranks. If `/proc/meminfo` is unavailable, the
trainer warns instead of pretending the memory check succeeded.

This CPU-first initialization change is not yet validated on CUDA hardware.
The two-GPU FSDP2 smoke test now follows the same CPU-construction path. Keep
the 70 GiB per-GPU preflight unchanged until the smoke test and representative
memory measurements pass.


## FSDP2 placement and RAM diagnostics

Before model allocation, rank zero reports the estimated CPU initialization
requirement both per rank and in aggregate. The preflight compares the aggregate
estimate with Linux `MemAvailable`; if the value cannot be read, it emits a
warning and does not claim that the check passed.

Immediately after `fully_shard`, every named model parameter is checked
against that process's assigned CUDA device. A placement mismatch stops the
run before optimizer construction, with the first mismatched parameter names
included in the error. This is an early structural check only; it does not
replace the two-GPU CUDA/NCCL smoke test.

# JagX graceful training interruption

JagX training now treats SIGINT and SIGTERM as graceful-stop requests. Instead
of immediately terminating the training loop, the trainer waits until the next
scheduled evaluation/checkpoint boundary, captures the sampler and RNG state,
writes the regular resumable checkpoint, and then exits. If a signal arrives
between boundaries, the maximum additional work is bounded by the configured
evaluation interval.

For distributed runs, the launcher must propagate SIGINT/SIGTERM to every
worker so all ranks reach the same checkpoint boundary and participate in
collective checkpoint operations. Do not kill individual FSDP ranks manually.
A hard kill, power loss, host crash, or forced container termination cannot run
the graceful handler; recovery then uses the most recent completed checkpoint.
Resume with the same world size for FSDP because per-rank RNG state is restored.

The native audio roadmap also now specifies human-quality conversational voice:
natural prosody, expressive but controlled delivery, low-latency turn-taking,
interruption handling, strong pronunciation across supported languages, and
blind listening evaluation. This remains a future native JagX audio capability,
not an existing working feature.
