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
