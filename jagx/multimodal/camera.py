"""Permission-aware camera frame contracts.

Device capture belongs in a client using the operating system camera APIs.
This module accepts already-captured frames; it never opens a camera.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from .contracts import ImageInput


@dataclass(frozen=True)
class CameraFrame:
    image: ImageInput
    captured_at: datetime
    sequence: int
    consent_granted: bool

    def __post_init__(self) -> None:
        if not self.consent_granted:
            raise PermissionError("camera access requires explicit user consent")
        if self.captured_at.tzinfo is None or self.captured_at.utcoffset() is None:
            raise ValueError("captured_at must be timezone-aware")
        if self.captured_at > datetime.now(timezone.utc):
            raise ValueError("captured_at cannot be in the future")
        if not isinstance(self.sequence, int) or self.sequence < 0:
            raise ValueError("sequence must be a non-negative integer")
        if not isinstance(self.image, ImageInput):
            raise ValueError("image must be a validated ImageInput")
