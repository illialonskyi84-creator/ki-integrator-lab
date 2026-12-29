from datetime import date
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
import re
import os
import httpx
import logging
import time

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("ki-integrator-lab")
app = FastAPI()


def verify_api_key(x_api_key: str | None = Header(default=None)):
    expected = os.getenv("API_KEY", "dev-secret-key")
    if x_api_key != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


class IncomingDocument(BaseModel):
    sender: str = Field(..., min_length=1, description="Absender (Behörde / Fachabteilung)")
    subject: str = Field(..., min_length=1, max_length=200)
    text: str = Field(..., min_length=1, description="Dokumententext")
    received_at: date
    aktenzeichen: str | None = Field(default=None, description="Aktenzeichen (Az.)")
    dms_object_id: str | None = Field(default=None, description="Objekt-ID im DMS (enaio)")

class AnalysisResponse(BaseModel):
    sender: str
    aktenzeichen: str | None
    dms_object_id: str | None = None
    urgent: bool
    urgency_reason: str
    deadlines: list[str]
    matched_norms: list[str]
    answer: str


@app.post("/analyze", response_model=AnalysisResponse, dependencies=[Depends(verify_api_key)])
def analyze_document(doc: IncomingDocument):
    start = time.perf_counter()

    try:
        from triage import triage_document
        from rag import ask_rag

        triage = triage_document(doc.subject, doc.text, doc.received_at.isoformat())
        rag_result = ask_rag(f"{doc.subject}. {doc.text}")
    except Exception as exc:
        logger.error("POST /analyze failed | sender=%s | error=%s", doc.sender, exc)
        raise HTTPException(status_code=503, detail=f"AI service unavailable: {exc}")

    duration_ms = int((time.perf_counter() - start) * 1000)
    logger.info(
        "POST /analyze ok | sender=%s | urgent=%s | norms=%d | duration_ms=%d",
        doc.sender, triage.urgent, len(rag_result["matched_norms"]), duration_ms,
    )

    return AnalysisResponse(
        sender=doc.sender,
        aktenzeichen=doc.aktenzeichen,
        dms_object_id=doc.dms_object_id,
        urgent=triage.urgent,
        urgency_reason=triage.urgency_reason.strip(),
        deadlines=triage.deadlines,
        matched_norms=rag_result["matched_norms"],
        answer=rag_result["answer"].strip(),
    )


def extract_deadlines(text: str) -> list[str]:
    return re.findall(r"\b\d{2}\.\d{2}\.\d{4}\b", text)


@app.get("/")
def read_root():
    return {"status": "ok", "message": "Service läuft"}


@app.post("/webhook")
def receive_webhook(doc: IncomingDocument):
    deadlines = extract_deadlines(doc.text)
    is_urgent = bool(deadlines) or "frist" in doc.text.lower() or "unterlagen" in doc.text.lower()
    return {
        "urgent": is_urgent,
        "sender": doc.sender,
        "aktenzeichen": doc.aktenzeichen,
        "deadlines": deadlines,
    }


def _check_service(url: str) -> str:
    try:
        resp = httpx.get(url, timeout=2.0)
        return "ok" if resp.status_code == 200 else f"error ({resp.status_code})"
    except httpx.HTTPError:
        return "unreachable"


@app.get("/health")
def health_check():
    qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
    ollama_base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    qdrant_status = _check_service(f"{qdrant_url}/collections")
    ollama_status = _check_service(f"{ollama_base}/api/tags")
    overall = "ok" if qdrant_status == "ok" and ollama_status == "ok" else "degraded"

    return {
        "status": overall,
        "services": {"qdrant": qdrant_status, "ollama": ollama_status},
    }