from dataclasses import dataclass


@dataclass(frozen=True)
class RecognitionResult:
    status: str
    plate_number: str | None = None
    confidence: float | None = None
    plate_color: str | None = None
    error_message: str | None = None

    @classmethod
    def no_plate(cls) -> "RecognitionResult":
        return cls(status="no_plate")

    @classmethod
    def error(cls, message: str) -> "RecognitionResult":
        return cls(status="error", error_message=message)
