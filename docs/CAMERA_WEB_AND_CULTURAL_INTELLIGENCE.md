# Camera, Web Research and Cultural Intelligence

## Camera and vision
The repository retains validated image and camera-frame input contracts, but
there is no trained JagX vision model yet. The native API does not forward
frames to another AI. Vision and image OCR endpoints return HTTP 501 until
JagX-owned perception weights and evaluations are available.

Real-time video requires a native vision model, bounded frame sampling,
explicit camera consent, retention controls and temporal evaluation.

## Web research
Source-preserving search contracts and an optional search adapter are separate
from the JagX language model. The native inference server does not call a web
search API and does not require a search key. Web results must be treated as
untrusted evidence and must never be routed to an external AI for synthesis.

## Cultural and language knowledge
Build African and global knowledge collections from licensed, traceable
sources. Prioritize Yoruba, Hausa, Igbo and Nigerian Pidgin with fluent
speaker review. Measure factuality, dialect coverage, code-switching and
cultural representation. No language capability is considered complete based
on tokenizer coverage or parameter count alone.
