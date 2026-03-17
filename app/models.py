from sqlalchemy import Column, Integer, String, Boolean, DateTime, Float, Text
from sqlalchemy.sql import func
from app.database import Base


class EmailScan(Base):
    __tablename__ = "email_scans"

    id              = Column(Integer, primary_key=True, index=True)
    subject         = Column(String, default="")
    body            = Column(Text, nullable=False)

    # AI result
    is_spam         = Column(Boolean, nullable=False)
    confidence      = Column(Float, nullable=False)       # 0.0 – 1.0
    label           = Column(String, nullable=False)      # "SPAM" or "HAM"
    detector_used   = Column(String, default="huggingface") # huggingface / ml_fallback

    # Metadata
    scanned_at      = Column(DateTime(timezone=True), server_default=func.now())
    feedback        = Column(String, nullable=True)       # user correction: "correct" / "wrong"