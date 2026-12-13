# JagX Native Intelligence API

The API runs only a locally loaded JagX checkpoint. It contains no hosted AI
provider, external model endpoint, pretrained-model fallback or model-provider
credential.

## Application authentication

The optional `X-JagX-API-Key` header authenticates a caller to JagX's own API.
Configure `JAGX_API_KEYS` (JSON mapping user IDs to random keys) or the legacy
`JAGX_API_ACCESS_KEY` on the JagX server. This credential is never forwarded
to another AI service.

## Native endpoints

- `GET /health` — local model status, actual parameter count and device.
- `GET /v1/models` — metadata for the loaded JagX checkpoint.
- `POST /v1/completions` — completion from the native JagX model.
- `POST /v1/chat` — chat-shaped request to the native JagX model.
- `GET /v1/intelligence/me` — validate JagX application access.
- `POST /v1/intelligence/chat` — authenticated native chat.
- `POST /v1/intelligence/document` — local text extraction and native-model analysis.
- `POST /v1/intelligence/pdf` — local PDF text extraction and native-model analysis.
- `POST /v1/intelligence/office` — local DOCX/XLSX extraction and native-model analysis.

The native text/document endpoints require a JagX checkpoint and tokenizer
configured by `JAGX_CHECKPOINT` and `JAGX_TOKENIZER`. They do not call a remote
model if a checkpoint is missing; they return an explicit unavailable response.

## Not implemented natively yet

The following endpoints return HTTP 501 until JagX trains and evaluates its
own modality models:

- `POST /v1/intelligence/vision`
- `POST /v1/intelligence/ocr`
- `POST /v1/intelligence/pdf/ocr`
- `POST /v1/intelligence/audio/transcriptions`
- `POST /v1/intelligence/audio/speech`

No upload is forwarded to a hosted model. Scanned PDFs require native OCR and
are not supported yet. Selectable-text PDFs remain supported.

## Example

```bash
curl http://127.0.0.1:8000/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Explain photosynthesis."}],"max_new_tokens":128}'
```

## Honest status

The current small checkpoint is a software-development artifact. The
2,013,382,656-parameter architecture is a target configuration, not a trained
checkpoint. A parameter count does not demonstrate quality or reasoning.
