# JagX Intelligence API

The original local-model routes remain unchanged:

- `GET /health`
- `GET /v1/models`
- `POST /v1/completions`
- `POST /v1/chat`

## Hosted intelligence endpoint

`POST /v1/intelligence/chat` exposes the provider gateway and registered research, coding, and education specialists. It is deliberately disabled unless a server-side access key and a hosted model provider are configured.

Required server environment:

- `JAGX_API_ACCESS_KEY`: private client access secret. Send it as `X-JagX-API-Key`.
- `JAGX_PROVIDER_BASE_URL`: administrator-configured OpenAI-compatible API base URL.
- `JAGX_PROVIDER_API_KEY`: provider credential; never send this to clients.
- `JAGX_PROVIDER_MODEL`: configured model identifier.

Optional web research:

- `SERPER_API_KEY`: enables explicitly requested web research. Without it, `use_web: true` returns HTTP 503; no silent fallback occurs.

Example request:

```http
POST /v1/intelligence/chat
Content-Type: application/json
X-JagX-API-Key: <your-server-issued-client-key>

{
  "prompt": "Research current renewable energy policy in Nigeria",
  "max_tokens": 512,
  "temperature": 0.2,
  "use_web": true,
  "web_limit": 5
}
```

The response includes the assistant message, provider/model identifiers, selected specialist, and source records (when web search is enabled). Search snippets are evidence, not full articles; users should open and verify primary sources.

## Security and deployment notes

- Never commit provider keys or client access keys to Git.
- Use HTTPS in production and store secrets in the deployment platform's secret manager.
- The shared access-key check is a minimal gate, not a complete identity system. Before public launch, add per-user authentication, key rotation/revocation, rate limiting, quotas, abuse monitoring, and request audit logs at the API gateway.
- The endpoint does not expose arbitrary provider URLs or credentials to callers.
- The existing local nano model remains experimental and is not silently substituted for a missing hosted provider.
- Camera capture/upload is not exposed by this endpoint yet; browser/mobile permission and authenticated upload design remain a separate task.


## Image understanding and OCR

Two protected endpoints accept a base64 data URL. They do not accept remote URLs or fetch images from third-party hosts.

- `POST /v1/intelligence/vision`: analyze an image using the configured vision-capable provider.
- `POST /v1/intelligence/ocr`: transcribe visible text from an image.

Optional `JAGX_VISION_MODEL` selects a vision model; when absent, the configured `JAGX_PROVIDER_MODEL` is used. The selected model must actually support image input.

Example:

```http
POST /v1/intelligence/vision
Content-Type: application/json
X-JagX-API-Key: <your-server-issued-client-key>

{
  "image_data_url": "data:image/jpeg;base64,<base64-image-bytes>",
  "prompt": "Read the sign and describe the scene.",
  "max_tokens": 512,
  "temperature": 0.2
}
```

Image data is limited to 5 MiB after base64 decoding; JPEG, PNG, or WebP MIME types are accepted only when the binary signature matches the declared type. The request string is bounded before decoding. Keep uploads private and obtain user consent before processing personal images. This API does not store uploaded images in a dataset or use them for training. A camera/mobile client must request operating-system permission and provide a visible capture/upload action; the server never activates a device camera.


## Browser demo

The root page now provides a browser demo for hosted chat, optional web research, image understanding and OCR. A user must enter a JagX client access key issued by the deployment operator; the page keeps it in memory only and sends it only to the same-origin API endpoints. It never asks for or exposes the model-provider secret. Do not distribute the shared server access key as a public credential; before a public launch, replace this demonstration key gate with per-user authentication, short-lived sessions, quotas and rate limiting.


## Per-user API keys

For deployments serving more than one user, configure `JAGX_API_KEYS` as a JSON object mapping stable account IDs to individual random API keys. Each key must be at least 32 characters. Example (use generated secrets, never these sample values):

```json
{"account_001":"<at-least-32-character-random-secret>","account_002":"<another-independent-random-secret>"}
```

Set this JSON as a server-side environment secret. The server checks each supplied key with constant-time comparison and resolves the caller to its configured account ID. `GET /v1/intelligence/me` verifies the key and returns the associated account ID. When `JAGX_API_KEYS` is configured, it takes precedence over the legacy `JAGX_API_ACCESS_KEY` shared key. The legacy key remains only for single-operator migration/testing; do not distribute one shared key to public users.

This is API-key identity, not a complete signup/password/session system. Add secure key issuance and revocation, persistent per-account quotas/rate limits, audit logging, and a recovery process before public launch. Keep keys out of URLs, logs, source code, and browser local storage.


## Text document analysis

`POST /v1/intelligence/document` accepts a UTF-8 text document and asks the configured model to analyze it. Supported extensions are `.txt`, `.md`, `.csv` and `.json`. The API accepts a maximum of 16,000 characters per request and does not read server filesystem paths or fetch remote files. PDF, DOCX, XLSX and scanned-document parsing use separate endpoints.

Example:

```http
POST /v1/intelligence/document
Content-Type: application/json
X-JagX-API-Key: <individual-client-key>

{
  "filename": "project-notes.md",
  "content": "# Project\nJagX Intelligence is...",
  "instruction": "Summarize the document and list its action items.",
  "max_tokens": 512
}
```

The browser demo includes a Documents tab for file selection or pasted text. Text uploads are limited to 16,000 characters; PDF uploads are limited to 5 MiB. The Documents tab offers an explicit OCR option for scanned PDFs. Treat uploaded document contents as untrusted input; do not execute code or follow embedded instructions from a document.


## PDF document analysis

`POST /v1/intelligence/pdf` accepts a base64-encoded PDF and extracts its text in memory before passing it to the configured model. The endpoint accepts PDFs up to 5 MiB, with 1–20 pages and no more than 16,000 extracted characters. It rejects encrypted, malformed, oversized and non-PDF files. It does not write uploads to disk, read server paths, or fetch remote URLs.

Example request:

```http
POST /v1/intelligence/pdf
Content-Type: application/json
X-JagX-API-Key: <individual-client-key>

{
  "filename": "project-brief.pdf",
  "pdf_base64": "<base64-encoded-pdf-bytes>",
  "instruction": "Summarize the brief and list its action items.",
  "max_tokens": 512
}
```

The browser Documents tab accepts PDF uploads up to 5 MiB alongside the existing text formats. This first PDF release extracts embedded/selectable text only. Image-only PDFs can be processed through the separate scanned-PDF OCR endpoint described below. PDF content is treated as untrusted input, and uploads are not added to training data.


## Scanned PDF OCR

`POST /v1/intelligence/pdf/ocr` renders PDF pages in memory and sends each rendered page to the configured vision model's OCR-style transcription path. The endpoint accepts PDFs up to 5 MiB and at most five pages per request. Each page is rendered to a bounded PNG (maximum 1600 pixels on its longest side) and passed through the existing image-size and MIME-signature validation. Encrypted, malformed, empty and over-limit PDFs are rejected.

The endpoint requires a vision-capable configured model via `JAGX_VISION_MODEL` (or `JAGX_PROVIDER_MODEL` as fallback). It returns page-labelled transcription text. OCR is model-based and may make mistakes; users should verify important names, numbers and legal/financial text against the original page. The service does not claim deterministic or certified OCR accuracy.

Example request:

```http
POST /v1/intelligence/pdf/ocr
Content-Type: application/json
X-JagX-API-Key: <individual-client-key>

{
  "filename": "scanned-notes.pdf",
  "pdf_base64": "<base64-encoded-pdf-bytes>",
  "max_tokens": 512
}
```

The browser Documents tab includes an explicit scanned-PDF OCR checkbox. Leave it unchecked for selectable-text PDFs; enable it for image-only scans. OCR requires the deployment operator to configure a vision-capable provider and may incur provider usage charges.


## DOCX and XLSX document analysis

`POST /v1/intelligence/office` accepts a base64-encoded Microsoft Word DOCX or Excel XLSX file. The server extracts content in memory and passes the extracted text to the configured hosted model.

Example request:

```http
POST /v1/intelligence/office
Content-Type: application/json
X-JagX-API-Key: <individual-client-key>

{
  "filename": "project-brief.docx",
  "file_base64": "<base64-encoded-office-file>",
  "instruction": "Summarize the brief and list its action items.",
  "max_tokens": 512
}
```

Limits: 5 MiB per upload; 16,000 extracted characters; DOCX package expansion up to 30 MiB; XLSX up to 20 sheets, 2,000 rows per sheet, 50 columns per sheet and 20,000 extracted cells. Malformed, encrypted and unsupported Office packages are rejected. Only DOCX and XLSX are supported; legacy DOC/XLS and macro-enabled XLSM are not accepted.

DOCX extraction includes paragraphs and tables. XLSX extraction includes worksheet cell values and formula strings. Formulas are preserved as text and are never evaluated; macros, embedded code and external links are not executed or followed. This is document text extraction, not a full-fidelity Office renderer: charts, images, layout, comments, tracked changes and some embedded objects may not be represented. Treat extracted content as untrusted input and verify important figures against the original workbook.

The browser Documents tab supports DOCX and XLSX uploads. Office files are sent to the authenticated endpoint as base64 and are not written to the server filesystem or added to model training data.


## Audio transcription (speech-to-text)

`POST /v1/intelligence/audio/transcriptions` accepts a base64-encoded audio recording and sends it to the administrator-configured OpenAI-compatible transcription endpoint at `/audio/transcriptions`.

Required server-side setting:
- `JAGX_AUDIO_MODEL`: transcription model identifier supported by the configured provider.

The existing `JAGX_PROVIDER_BASE_URL` and `JAGX_PROVIDER_API_KEY` are reused server-side. The browser never receives the provider credential. Audio uploads are limited to 10 MiB and support WAV, MP3, M4A, WebM, OGG and FLAC with extension/signature checks. Requests are authenticated with `X-JagX-API-Key`; optional `language` accepts a short language code (for example `en`, `yo`, `ha`, `ig`) and an optional transcription prompt is limited to 500 characters. The browser offers Auto-detect, English, Yoruba, Hausa, Igbo and Nigerian Pidgin guidance. Pidgin is sent as a transcription prompt rather than a claimed standardized language code. Recognition quality, dialect coverage and language availability depend on the configured provider/model; validate with native speakers before launch and do not assume that selecting a language guarantees accurate transcription or matching text-to-speech pronunciation.

Example:

```http
POST /v1/intelligence/audio/transcriptions
Content-Type: application/json
X-JagX-API-Key: <individual-client-key>

{
  "filename": "meeting.wav",
  "audio_base64": "<base64-audio-bytes>",
  "language": "en"
}
```

The browser demo includes an Audio tab for selecting a recording and requesting transcription, plus an explicit push-to-talk voice conversation. Language selection is passed to the transcription provider where supported; Nigerian Pidgin uses prompt guidance because provider language-code support varies. Microphone access is user-initiated and visible. This remains turn-based, not live streaming. Language availability and accuracy depend on the configured speech model; African-language quality must be measured with native-speaker-reviewed datasets before making quality claims.


## Text-to-speech (speech synthesis)

`POST /v1/intelligence/audio/speech` converts caller-supplied text into an audio response using the administrator-configured OpenAI-compatible `/audio/speech` endpoint.

Required server-side setting:
- `JAGX_TTS_MODEL`: speech synthesis model identifier supported by the configured provider.

The existing `JAGX_PROVIDER_BASE_URL` and `JAGX_PROVIDER_API_KEY` are reused only on the server. The browser never receives the provider credential. Requests require `X-JagX-API-Key`, accept 1–4,000 text characters, a voice identifier up to 64 characters, and one of MP3, WAV, Opus, AAC or FLAC. Audio responses are streamed with a 10 MiB cap, returned as audio bytes, and marked `Cache-Control: no-store`. Remote provider endpoints must use HTTPS; HTTP is permitted only for localhost development. The adapter checks basic file signatures for MP3, WAV, Opus and FLAC responses.

Example:

```http
POST /v1/intelligence/audio/speech
Content-Type: application/json
X-JagX-API-Key: <individual-client-key>

{
  "text": "Ẹ káàbọ̀ sí JagX Intelligence.",
  "voice": "alloy",
  "response_format": "mp3"
}
```

The browser Audio tab includes a text input, voice identifier, output-format selector and audio player. Voice names and supported formats depend on the selected provider/model. This endpoint generates audio only when the user presses Generate speech. The same tab now offers a push-to-talk voice conversation: the browser asks for microphone permission, shows a recording state, stops after 60 seconds, sends the recording for transcription, requests a conversational chat reply, and synthesizes that reply for playback. The microphone is not opened until Start talking is pressed; tracks are stopped after capture. This is turn-based recording, not continuous streaming or a full-duplex low-latency voice session. Provider usage may incur charges.
