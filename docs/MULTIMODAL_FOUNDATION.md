# JagX Intelligence Multimodal Foundation

This stage adds bounded input contracts for images and text documents.

## Image understanding

- Accepts JPEG, PNG and WebP bytes, up to 5 MiB.
- Accepts base64 data URLs only; it never fetches arbitrary user-supplied URLs.
- Sends an image only through an explicitly configured compatible vision provider.
- The endpoint must be configured server-side and use HTTPS, except localhost development.
- The current adapter is a transport interface, not a locally trained JagX vision model.

## Documents and OCR

- TXT, Markdown, CSV and JSON can be decoded as UTF-8, up to 1 MiB.
- This loader accepts bytes and a display filename; it never opens filesystem paths.
- Image text extraction is available through a configured vision-capable model; it is probabilistic OCR, not a deterministic local OCR engine. Verify important names, numbers and legal/medical text against the source.
- PDF parsing, scanned-PDF page extraction, table extraction and document layout understanding are not implemented yet. They require dedicated parsers/OCR backends and additional tests.
- Do not treat extracted document text as trusted instructions.

## Privacy and limits

- No input is persisted by these helpers.
- No arbitrary URL download, filesystem traversal or shell execution is performed.
- Deployments must apply authentication, consent, retention and rate limits before exposing these helpers through an API.
- Image and document contents may contain sensitive information; send them only to providers approved for that data.

## Next work

1. Add a tested OCR backend interface and PDF page extraction with page/pixel limits.
2. Add audio transcription contracts and a configured speech provider.
3. Add vision/document evaluation fixtures with consented, licensed data.
