# JagX Audio Dataset Manifest

The first data-engineering step is an auditable intake manifest. Each record must
include a relative WAV path, SHA-256, source, exact license identifier, language,
split, transcript, pseudonymous speaker ID, an explicit positive speaker-consent
flag, and a consent-record reference. The validator rejects unapproved licenses,
missing consent evidence, path traversal/symlinks, duplicate paths, changed files,
unsupported WAV encoding, incorrect sample rate, and clips longer than the
configured limit.

Example record shape (replace the illustrative values with verified metadata):

```json
{
  "schema_version": 1,
  "files": [{
    "path": "recordings/sample.wav",
    "sha256": "REPLACE_WITH_REAL_SHA256",
    "source": "documented recording source",
    "license": "CC-BY-4.0",
    "language": "en-NG",
    "split": "train",
    "transcript": "A short verified transcript.",
    "speaker_id": "pseudonymous-speaker-001",
    "speaker_consent": true,
    "consent_reference": "internal-consent-record-reference"
  }]
}
```

The validator reports metadata only. It does not upload, decode into training
features, train a model, or prove that a license/consent claim is legally valid;
the dataset owner must verify the underlying documents. Keep consent records
access-controlled and do not put real speaker names or contact details in the
training manifest.
