from fastapi import FastAPI, Depends, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from typing import List
from collections import defaultdict
import os

from app.database import engine, get_db, Base
from app.models import EmailScan
from app.schemas import ScanRequest, ScanResponse, FeedbackRequest, StatsResponse
from app.detector import detect_spam
from app.ml_model import predict, train_model

Base.metadata.create_all(bind=engine)

app = FastAPI(title="Spam Detector API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")


# ── Pages ─────────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return FileResponse(os.path.join(BASE_DIR, "static", "index.html"))


# ── Scan ──────────────────────────────────────────────────────────────────────

@app.post("/scan", response_model=ScanResponse)
def scan_email(payload: ScanRequest, db: Session = Depends(get_db)):
    """Scan an email — tries HuggingFace first, falls back to ML model."""

    if not payload.body.strip():
        raise HTTPException(status_code=400, detail="Email body cannot be empty.")

    # 1. Try HuggingFace model
    result = detect_spam(payload.subject or "", payload.body)

    # 2. Fall back to ML / rule-based if HuggingFace fails
    if result is None:
        result = predict(payload.subject or "", payload.body)

    # 3. Save to PostgreSQL
    scan = EmailScan(
        subject=payload.subject or "",
        body=payload.body,
        is_spam=result["is_spam"],
        confidence=result["confidence"],
        label=result["label"],
        detector_used=result["detector_used"],
    )
    db.add(scan)
    db.commit()
    db.refresh(scan)

    # 4. Retrain ML model with latest data
    _retrain(db)

    return scan


# ── History ───────────────────────────────────────────────────────────────────

@app.get("/scans", response_model=List[ScanResponse])
def get_scans(
    is_spam: bool | None = None,
    limit: int = 50,
    db: Session = Depends(get_db)
):
    """Get scan history with optional spam filter."""
    query = db.query(EmailScan)
    if is_spam is not None:
        query = query.filter(EmailScan.is_spam == is_spam)
    return query.order_by(EmailScan.scanned_at.desc()).limit(limit).all()


@app.get("/scans/{scan_id}", response_model=ScanResponse)
def get_scan(scan_id: int, db: Session = Depends(get_db)):
    scan = db.query(EmailScan).filter(EmailScan.id == scan_id).first()
    if not scan:
        raise HTTPException(status_code=404, detail="Scan not found")
    return scan


@app.patch("/scans/{scan_id}/feedback", response_model=ScanResponse)
def give_feedback(scan_id: int, payload: FeedbackRequest, db: Session = Depends(get_db)):
    """Let user mark detection as correct or wrong — improves ML model."""
    scan = db.query(EmailScan).filter(EmailScan.id == scan_id).first()
    if not scan:
        raise HTTPException(status_code=404, detail="Scan not found")
    if payload.feedback not in ("correct", "wrong"):
        raise HTTPException(status_code=400, detail="Feedback must be 'correct' or 'wrong'")
    scan.feedback = payload.feedback
    db.commit()
    db.refresh(scan)
    return scan


@app.delete("/scans/{scan_id}")
def delete_scan(scan_id: int, db: Session = Depends(get_db)):
    scan = db.query(EmailScan).filter(EmailScan.id == scan_id).first()
    if not scan:
        raise HTTPException(status_code=404, detail="Scan not found")
    db.delete(scan)
    db.commit()
    return {"message": f"Scan {scan_id} deleted"}


# ── Stats ─────────────────────────────────────────────────────────────────────

@app.get("/stats", response_model=StatsResponse)
def get_stats(db: Session = Depends(get_db)):
    scans = db.query(EmailScan).all()
    total = len(scans)
    spam_count = sum(1 for s in scans if s.is_spam)
    ham_count = total - spam_count
    confidences = [s.confidence for s in scans]

    # Accuracy from user feedback
    feedbacks = [s for s in scans if s.feedback]
    accuracy = None
    if feedbacks:
        correct = sum(1 for s in feedbacks if s.feedback == "correct")
        accuracy = round(correct / len(feedbacks), 2)

    return StatsResponse(
        total_scanned=total,
        spam_count=spam_count,
        ham_count=ham_count,
        spam_rate=round(spam_count / total, 2) if total else 0.0,
        avg_confidence=round(sum(confidences) / len(confidences), 2) if confidences else 0.0,
        accuracy_from_feedback=accuracy,
    )


# ── Helpers ───────────────────────────────────────────────────────────────────

def _retrain(db: Session):
    scans = db.query(EmailScan).all()
    data = [{"subject": s.subject, "body": s.body, "is_spam": s.is_spam} for s in scans]
    train_model(data)