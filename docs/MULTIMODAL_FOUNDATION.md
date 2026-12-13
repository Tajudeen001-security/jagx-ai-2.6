# JagX Native Multimodal Foundation

This repository retains local image/document input contracts and safe local
parsers for text, PDF, DOCX and XLSX files. It does not currently contain
trained JagX vision, OCR, speech-recognition or speech-generation weights.

The native API deliberately returns HTTP 501 for image understanding, image
OCR, scanned-PDF OCR, audio transcription and speech generation until the
corresponding JagX-owned models exist. It never sends uploads to an external AI
service.

## Native development sequence

1. Train and evaluate the JagX 2B text foundation.
2. Build a JagX vision encoder and train it on licensed image/text data.
3. Develop OCR as a native vision capability and evaluate scripts, low-quality
   scans, tables and multilingual text.
4. Train JagX speech recognition on licensed audio/transcript pairs.
5. Train JagX speech generation with properly licensed voice data and consent.
6. Build video understanding on top of evaluated image and temporal models.

Each modality must have its own architecture, data card, model card, test set,
safety review and resource profile. No hosted model or external API key may be
used as a temporary fallback.
