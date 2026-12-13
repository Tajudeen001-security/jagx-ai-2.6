# JagX supervised execution sandbox

## What this milestone adds

`jagx.sandbox` provides one fixed Docker-backed test operation. It does not
accept arbitrary model-generated shell commands, Docker flags, images, mounts,
or environment variables. It runs only the project's pytest suite.

The container is configured with:
- network disabled (`--network=none`);
- read-only container root and small temporary filesystems;
- no Linux capabilities and no-new-privileges;
- non-root UID/GID 65532;
- memory, CPU, PID and wall-clock limits;
- one read-write mount: the selected project workspace;
- a fixed, locally cached Python image with `--pull=never`.

The caller must explicitly approve the run and confirm the code is trusted.
The required image must already be present locally; this operation never pulls
an image or enables network access.

## Operational trust boundary

Docker is not a security boundary against a compromised Docker daemon or host.
Membership in the Docker group is effectively privileged access to the host.
Run this backend only from a dedicated, low-privilege service account on a
hardened host. Do not expose the Docker socket to the JagX model or users.
For hostile, multi-tenant generated code, use a separately supervised
micro-VM or equivalent stronger isolation with an independent host monitor.

This module is not yet wired to the JagX HTTP API or model tool-selection loop.
No arbitrary commands, package installation, deployments, secret mounts,
host filesystem mounts, or outbound network access are supported.
