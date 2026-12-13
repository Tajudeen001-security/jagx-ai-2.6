# JagX Developer Intelligence — Foundation

JagX Developer Intelligence is the first practical tool-using subsystem planned
around the native JagX model. It creates project workspaces, records project
metadata, inspects files, performs non-executing Python syntax checks, and can
run a fixed pytest command only after explicit approval and confirmation that
the project code is trusted.

## Current foundation

- Versioned `.jagx-project.json` manifest with project ID, template,
  entrypoint and default-deny permission metadata.
- Python and static-web starter workspaces.
- Workspace-relative path validation, traversal rejection and symlink rejection.
- Bounded UTF-8 file writes with explicit approval and no silent overwrites.
- Bounded project inspection that skips common generated/dependency directories.
- Static Python compilation that does not import or execute project modules.
- A fixed pytest invocation with a timeout, bounded output, no shell, no stdin,
  isolated Python mode and a minimal environment. It requires both explicit
  approval and confirmation that the code is trusted.

## Important security boundary

The test runner is **not a secure sandbox**. Python code executed by pytest can
still access files, processes and network resources available to the operating
system account. Environment minimization and a timeout do not change that fact.
Never execute untrusted generated code on a privileged production host. Before
supporting autonomous execution of untrusted code, add a separately managed
container/VM sandbox with a non-root identity, read-only base image, workspace-
only mounts, no network by default, CPU/memory/PID/disk quotas, syscall policy,
and an external supervisor. The sandbox boundary must be enforced outside the
model and outside this Python process.

## Not connected to the public API yet

This foundation is a library module, not a public remote execution endpoint.
The native JagX model is not yet wired to autonomously write or run projects.
No deployments, package installs, external network access, secrets access or
production changes are enabled by this milestone.

## Next engineering milestones

1. Add a separately supervised OS/container execution backend.
2. Add build adapters for Python, web, Android, iOS and desktop projects.
3. Add a plan → propose patch → inspect diff → approval → test → repair workflow.
4. Add persistent task history and reproducible build artifacts.
5. Connect model tool selection only after the permission and isolation layers
   have independent tests and review.
