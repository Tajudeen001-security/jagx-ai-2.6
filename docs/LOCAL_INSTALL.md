# Run JagX Intelligence locally on a laptop

JagX can run its included nano model on the same computer as the user. The local server binds to loopback (127.0.0.1) by default and does not need a JagX account, hosted API key or internet connection after dependencies and model files are present.

## Supported desktop systems

- Windows 10/11 (64-bit)
- macOS (Apple Silicon or Intel; CPU mode)
- Linux (64-bit)

Python 3.11 is the recommended starting point. Use a terminal in the cloned repository.

## 1. Install

### Windows PowerShell

\`\`\`powershell
py -3.11 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
\`\`\`

If PowerShell blocks activation, use .venv\Scripts\python.exe directly.

### macOS / Linux

\`\`\`bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
\`\`\`

PyTorch wheels differ by operating system and hardware. If the pinned PyTorch wheel is unavailable for your machine, install a compatible official PyTorch build first, then install the remaining project requirements. GPU acceleration is optional; the local baseline runs on CPU.

## 2. Check the laptop

\`\`\`bash
python -m jagx.local --doctor
\`\`\`

The check reports operating system, CPU threads, available memory, free disk, and whether the local checkpoint/tokenizer exist. Memory guidance is only a rough estimate; actual model fit depends on runtime, context length, GPU memory and other applications.

## 3. Prepare the included local baseline

This creates a small synthetic training set and trains the repository's nano model. It is a reproducible smoke-test, not a useful general-purpose assistant.

\`\`\`bash
python -m jagx.prepare --source synthetic --out data/processed
python -m jagx.train --config configs/nano.json --data-dir data/processed
\`\`\`

Training can take time on a laptop. The generated checkpoint and tokenizer stay in the local repository and are ignored by Git.

## 4. Use it

Interactive terminal:

\`\`\`bash
python -m jagx.local --chat
\`\`\`

Local browser/API:

\`\`\`bash
python -m jagx.local --serve
\`\`\`

Open http://127.0.0.1:8000 in a browser on the same laptop. Stop the server with Ctrl+C. The server command refuses non-loopback host addresses so this development service is not accidentally exposed to a network.

## Privacy and offline behavior

- The local nano chat and local inference server run on-device.
- The local server's legacy completion/chat routes use the local checkpoint.
- Hosted intelligence, web research, hosted vision, transcription and speech endpoints require configured remote services and are not offline features.
- Do not expose the development server to public networks. A production desktop app needs its own installer, signed updates, hardened local authentication and security review.

## Hardware and model reality

The included jagx-nano-2.6m is approximately 3.15 million parameters and was trained on a small synthetic smoke-test corpus. It demonstrates that the pipeline runs; it is not a capable general assistant. The hardware checker does not promise that arbitrary downloaded models will fit. Quantized open-weight models, GPU acceleration and one-click native installers are separate future milestones.
