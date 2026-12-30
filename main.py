from datetime import date
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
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
    extraction_method: str | None = None
    urgent: bool
    urgency_reason: str
    deadlines: list[str]
    matched_norms: list[str]
    answer: str


class IngestResponse(BaseModel):
    source: str
    topic: str
    pages_processed: int
    chunks_indexed: int


class JobSubmittedResponse(BaseModel):
    job_id: str
    status: str
    created_at: str


class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    created_at: str
    finished_at: str | None = None
    result: AnalysisResponse | None = None
    error: str | None = None


def _run_analysis(
    *,
    sender: str,
    subject: str,
    text: str,
    received_at: date,
    aktenzeichen: str | None,
    dms_object_id: str | None,
    extraction_method: str,
    route_label: str,
) -> AnalysisResponse:
    start = time.perf_counter()

    try:
        from triage import triage_document
        from rag import ask_rag

        triage = triage_document(subject, text, received_at.isoformat())
        rag_result = ask_rag(f"{subject}. {text}")
    except Exception as exc:
        logger.error("%s failed | sender=%s | error=%s", route_label, sender, exc)
        raise HTTPException(status_code=503, detail=f"AI service unavailable: {exc}")

    duration_ms = int((time.perf_counter() - start) * 1000)
    logger.info(
        "%s ok | sender=%s | method=%s | urgent=%s | norms=%d | duration_ms=%d",
        route_label, sender, extraction_method, triage.urgent, len(rag_result["matched_norms"]), duration_ms,
    )

    return AnalysisResponse(
        sender=sender,
        aktenzeichen=aktenzeichen,
        dms_object_id=dms_object_id,
        extraction_method=extraction_method,
        urgent=triage.urgent,
        urgency_reason=triage.urgency_reason.strip(),
        deadlines=triage.deadlines,
        matched_norms=rag_result["matched_norms"],
        answer=rag_result["answer"].strip(),
    )


@app.post("/analyze", response_model=AnalysisResponse, dependencies=[Depends(verify_api_key)])
def analyze_document(doc: IncomingDocument):
    return _run_analysis(
        sender=doc.sender,
        subject=doc.subject,
        text=doc.text,
        received_at=doc.received_at,
        aktenzeichen=doc.aktenzeichen,
        dms_object_id=doc.dms_object_id,
        extraction_method="json",
        route_label="POST /analyze",
    )


@app.post("/analyze-pdf", response_model=AnalysisResponse, dependencies=[Depends(verify_api_key)])
async def analyze_pdf_document(
    file: UploadFile = File(...),
    sender: str = Form(..., min_length=1),
    subject: str = Form(..., min_length=1, max_length=200),
    received_at: date = Form(...),
    aktenzeichen: str | None = Form(default=None),
    dms_object_id: str | None = Form(default=None),
):
    pdf_bytes = await file.read()
    try:
        from pdf_utils import extract_text_from_pdf
        extracted_text, extraction_method = extract_text_from_pdf(pdf_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.error("POST /analyze-pdf extraction failed | sender=%s | error=%s", sender, exc)
        raise HTTPException(status_code=503, detail=f"PDF extraction unavailable: {exc}")

    return _run_analysis(
        sender=sender,
        subject=subject,
        text=extracted_text,
        received_at=received_at,
        aktenzeichen=aktenzeichen,
        dms_object_id=dms_object_id,
        extraction_method=extraction_method,
        route_label="POST /analyze-pdf",
    )


@app.post("/knowledge/ingest-pdf", response_model=IngestResponse, dependencies=[Depends(verify_api_key)])
async def ingest_knowledge_pdf(
    file: UploadFile = File(...),
    topic: str = Form(default="Allgemein", min_length=1, max_length=100),
):
    start = time.perf_counter()
    pdf_bytes = await file.read()
    source_name = file.filename or "unbekannt.pdf"

    try:
        from knowledge_ingest import index_knowledge_pdf
        result = index_knowledge_pdf(pdf_bytes, source_name=source_name, topic=topic)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.error("POST /knowledge/ingest-pdf failed | source=%s | error=%s", source_name, exc)
        raise HTTPException(status_code=503, detail=f"Knowledge indexing unavailable: {exc}")

    duration_ms = int((time.perf_counter() - start) * 1000)
    logger.info(
        "POST /knowledge/ingest-pdf ok | source=%s | topic=%s | chunks=%d | duration_ms=%d",
        source_name, topic, result["chunks_indexed"], duration_ms,
    )
    return IngestResponse(**result)


@app.post(
    "/jobs/analyze",
    status_code=202,
    response_model=JobSubmittedResponse,
    dependencies=[Depends(verify_api_key)],
)
def submit_analyze_job(doc: IncomingDocument):
    from jobs import submit_job

    job = submit_job(
        _run_analysis,
        sender=doc.sender,
        subject=doc.subject,
        text=doc.text,
        received_at=doc.received_at,
        aktenzeichen=doc.aktenzeichen,
        dms_object_id=doc.dms_object_id,
        extraction_method="json",
        route_label="JOB /jobs/analyze",
    )
    logger.info("POST /jobs/analyze queued | sender=%s | job_id=%s", doc.sender, job["job_id"])
    return JobSubmittedResponse(**job)


@app.get(
    "/jobs/{job_id}",
    response_model=JobStatusResponse,
    dependencies=[Depends(verify_api_key)],
)
def read_job_status(job_id: str):
    from jobs import get_job

    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobStatusResponse(**job)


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