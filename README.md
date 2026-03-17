# 🛡️ SpamShield — AI Spam Email Detector

Detects spam emails using HuggingFace AI (runs locally, **100% free, no API key needed**).
Built with Python, FastAPI, PostgreSQL, scikit-learn, and Docker.

---

## 🗂️ Project Structure

```
spam-detector/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── app/
│   ├── main.py          ← FastAPI routes
│   ├── detector.py      ← HuggingFace AI (mshenoda/roberta-spam)
│   ├── ml_model.py      ← scikit-learn TF-IDF fallback
│   ├── database.py      ← PostgreSQL connection
│   ├── models.py        ← DB table definitions
│   └── schemas.py       ← Pydantic validation
└── static/
    └── index.html       ← Frontend UI
```

---

## ⚙️ Setup

```bash
# 1. Build and start everything
docker-compose up --build

# 2. Open the app
# http://localhost:8000
```

**No API key needed!** The HuggingFace model downloads automatically on first run (~500MB).
First startup takes ~2 minutes. After that it's cached and starts instantly.

---

## 🚀 How It Works

```
User pastes email
       ↓
FastAPI receives request
       ↓
HuggingFace RoBERTa model (mshenoda/roberta-spam)
→ classifies as SPAM or HAM
→ returns confidence score
       ↓
If HuggingFace fails → scikit-learn TF-IDF fallback
→ trained on your scan history
→ improves over time
       ↓
Result saved to PostgreSQL
       ↓
User gives feedback → ML model retrains
```

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/scan` | Scan an email |
| GET | `/scans` | Get scan history |
| GET | `/scans/{id}` | Get one scan |
| PATCH | `/scans/{id}/feedback` | Mark result correct/wrong |
| DELETE | `/scans/{id}` | Delete a scan |
| GET | `/stats` | Statistics |
| GET | `/docs` | Swagger API docs |

---

## 🔧 Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| Backend | FastAPI | REST API |
| AI Model | HuggingFace Transformers | Spam classification |
| ML Fallback | scikit-learn TF-IDF | Backup classifier |
| Database | PostgreSQL | Store scan history |
| Container | Docker + Compose | One-command run |
| Frontend | HTML/CSS/JS | UI |