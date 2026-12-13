# Repository Audit — Native 2B Transition

This branch changes the product direction from a hybrid provider gateway to a
single independent JagX model trained from random initialization.

## Changes in this branch

- Added the 2,013,382,656-parameter JagX architecture target and an exact count test.
- Added BF16 autocast, device-safe batch movement, activation checkpointing and
  a pre-allocation GPU-memory gate for 1B+ training.
- Replaced hosted-model API routes with native JagX checkpoint inference.
- Removed external model provider adapters, provider-backed agents and
  orchestration, external multimodal inference adapters, pretrained-model
  fine-tuning and third-party model benchmark adapters.
- Kept JagX's own application API authentication separate from model inference.
- Kept local text/PDF/DOCX/XLSX extraction; native vision, OCR and audio
  endpoints now fail explicitly with HTTP 501 rather than calling an external AI.
- Replaced the project architecture, roadmap, model card and API documentation.

## Not yet verified

- The full test suite has not yet been executed on this branch.
- The 2B model has not been trained.
- Distributed multi-GPU training is not implemented.
- Native vision, OCR, audio and video model weights do not exist yet.
- A full source audit for dormant external-model references and stale UI text
  is still required before merge.

Do not merge this branch or advertise production intelligence until tests,
security review, data review and capability evaluations pass.
