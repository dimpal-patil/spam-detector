from pydantic import BaseModel
from typing import Optional
from datetime import datetime


class ScanRequest(BaseModel):
    subject: Optional[str] = ""
    body: str


class FeedbackRequest(BaseModel):
    feedback: str   # "correct" or "wrong"


class ScanResponse(BaseModel):
    id: int
    subject: str
    body: str
    is_spam: bool
    confidence: float
    label: str
    detector_used: str
    scanned_at: datetime
    feedback: Optional[str] = None

    class Config:
        from_attributes = True


class StatsResponse(BaseModel):
    total_scanned: int
    spam_count: int
    ham_count: int
    spam_rate: float
    avg_confidence: float
    accuracy_from_feedback: Optional[float]