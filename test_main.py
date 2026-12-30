from fastapi.testclient import TestClient
from main import app, extract_deadlines
import sys
from types import SimpleNamespace

client = TestClient(app)


def test_extract_deadlines():
    assert extract_deadlines("Bitte bis 15.01.2027 einreichen.") == ["15.01.2027"]
    assert extract_deadlines("Einfache Information ohne Datum.") == []


def test_webhook_urgent_document():
    payload = {
        "sender": "Sozialamt Tübingen",
        "subject": "Anfrage Unterlagen",
        "text": "Bitte senden Sie die Unterlagen bis zum 15.01.2027.",
        "received_at": "2026-12-18",
        "aktenzeichen": "5018.222128",
    }
    response = client.post("/webhook", json=payload)
    assert response.status_code == 200
    assert response.json()["urgent"] is True
    assert response.json()["deadlines"] == ["15.01.2027"]


def test_webhook_invalid_payload():
    payload = {
        "sender": "Sozialamt Tübingen",
        "subject": "Anfrage Unterlagen",
        "text": "Bitte senden Sie die Unterlagen bis zum 15.01.2027.",
        "received_at": "gestern",
        "aktenzeichen": "5018.222128",
    }
    response = client.post("/webhook", json=payload)
    assert response.status_code == 422

def test_analyze_with_mocked_ai(monkeypatch):
    fake_triage = SimpleNamespace(
        triage_document=lambda subject, text, received_at: SimpleNamespace(
            urgent=True,
            urgency_reason="Konkrete Einreichungsfrist genannt.",
            deadlines=["10.01.2027"],
        )
    )
    fake_rag = SimpleNamespace(
        ask_rag=lambda q: {
            "matched_norms": ["§ 165 Satz 3 SGB IX"],
            "answer": "Testantwort gemäß § 165 Satz 3 SGB IX.",
        }
    )
    monkeypatch.setitem(sys.modules, "triage", fake_triage)
    monkeypatch.setitem(sys.modules, "rag", fake_rag)

    payload = {
        "sender": "Landratsamt Tübingen",
        "subject": "Bewerbung 116/2026",
        "text": "Bitte Unterlagen bis 10.01.2027 einreichen.",
        "received_at": "2026-12-21",
        "aktenzeichen": "116/2026",
        "dms_object_id": "ENAIO-2026-004812",
    }
    response = client.post("/analyze", json=payload, headers={"X-API-Key": "dev-secret-key"})
    assert response.status_code == 200
    data = response.json()
    assert data["urgent"] is True
    assert data["urgency_reason"] == "Konkrete Einreichungsfrist genannt."
    assert data["deadlines"] == ["10.01.2027"]
    assert data["dms_object_id"] == "ENAIO-2026-004812"
    assert data["matched_norms"] == ["§ 165 Satz 3 SGB IX"]
    assert "§ 165" in data["answer"]


def test_analyze_implicit_deadline_no_norms(monkeypatch):
    fake_triage = SimpleNamespace(
        triage_document=lambda subject, text, received_at: SimpleNamespace(
            urgent=True,
            urgency_reason="Relative Frist von 14 Tagen mit drohendem Leistungsentzug.",
            deadlines=["innerhalb von 14 Tagen"],
        )
    )
    fake_rag = SimpleNamespace(
        ask_rag=lambda q: {
            "matched_norms": [],
            "answer": "Keine relevanten Rechtsnormen in der lokalen Wissensdatenbank gefunden.",
        }
    )
    monkeypatch.setitem(sys.modules, "triage", fake_triage)
    monkeypatch.setitem(sys.modules, "rag", fake_rag)

    payload = {
        "sender": "Sozialamt Tübingen",
        "subject": "Mitwirkung",
        "text": "Bitte reichen Sie Nachweise innerhalb von 14 Tagen nach.",
        "received_at": "2026-12-29",
    }
    response = client.post("/analyze", json=payload, headers={"X-API-Key": "dev-secret-key"})
    assert response.status_code == 200
    data = response.json()
    assert data["urgent"] is True
    assert data["deadlines"] == ["innerhalb von 14 Tagen"]
    assert data["matched_norms"] == []


def test_health_degraded(monkeypatch):
    monkeypatch.setattr("main._check_service", lambda url: "ok" if "6333" in url else "unreachable")
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "degraded",
        "services": {"qdrant": "ok", "ollama": "unreachable"},
    }

def test_analyze_unauthorized():
    payload = {
        "sender": "Sozialamt Tübingen",
        "subject": "Test",
        "text": "Test",
        "received_at": "2026-12-22",
    }
    response = client.post("/analyze", json=payload)
    assert response.status_code == 401


def _make_text_pdf(text: str) -> bytes:
    import pymupdf
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_analyze_pdf_text_layer(monkeypatch):
    fake_triage = SimpleNamespace(
        triage_document=lambda subject, text, received_at: SimpleNamespace(
            urgent=True,
            urgency_reason="Konkrete Frist im PDF-Dokument genannt.",
            deadlines=["15.01.2027"],
        )
    )
    fake_rag = SimpleNamespace(
        ask_rag=lambda q: {
            "matched_norms": ["§ 165 Satz 3 SGB IX"],
            "answer": "Testantwort aus PDF.",
        }
    )
    monkeypatch.setitem(sys.modules, "triage", fake_triage)
    monkeypatch.setitem(sys.modules, "rag", fake_rag)

    pdf_bytes = _make_text_pdf("Bitte reichen Sie die fehlenden Unterlagen bis zum 15.01.2027 ein.")
    response = client.post(
        "/analyze-pdf",
        headers={"X-API-Key": "dev-secret-key"},
        files={"file": ("schreiben.pdf", pdf_bytes, "application/pdf")},
        data={
            "sender": "Sozialamt Tübingen",
            "subject": "Fehlende Unterlagen",
            "received_at": "2026-12-29",
            "aktenzeichen": "5018.222128",
            "dms_object_id": "ENAIO-2026-009901",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["extraction_method"] == "text_layer"
    assert data["urgent"] is True
    assert data["deadlines"] == ["15.01.2027"]
    assert data["dms_object_id"] == "ENAIO-2026-009901"


def test_analyze_pdf_invalid_file():
    response = client.post(
        "/analyze-pdf",
        headers={"X-API-Key": "dev-secret-key"},
        files={"file": ("broken.pdf", b"not-a-valid-pdf", "application/pdf")},
        data={
            "sender": "Sozialamt Tübingen",
            "subject": "Test",
            "received_at": "2026-12-29",
        },
    )
    assert response.status_code == 400


def test_extract_text_from_scanned_pdf_triggers_ocr(monkeypatch):
    import pymupdf
    import pdf_utils

    doc = pymupdf.open()
    doc.new_page()  # blank page without text layer (simulates scan)
    scan_bytes = doc.tobytes()
    doc.close()

    monkeypatch.setattr(pdf_utils, "_ocr_page_with_ollama", lambda png: "Bitte innerhalb von 14 Tagen antworten.")
    text, method = pdf_utils.extract_text_from_pdf(scan_bytes)
    assert method == "ocr_vision"
    assert "14 Tagen" in text


def test_chunk_text_overlap():
    from knowledge_ingest import chunk_text

    text = " ".join([f"Satz Nummer {i} über Verwaltungsprozesse." for i in range(40)])
    chunks = chunk_text(text, chunk_size=200, overlap=40)
    assert len(chunks) > 3
    assert all(len(c) <= 200 for c in chunks)


def test_extract_pdf_chunks_preserves_page_and_source():
    import pymupdf
    from knowledge_ingest import extract_pdf_chunks

    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Erste Seite: Dienstanweisung zur Fristenkontrolle.")
    p2 = doc.new_page()
    p2.insert_text((72, 72), "Zweite Seite: Regelungen zur Wiedervorlage im DMS enaio.")
    pdf_bytes = doc.tobytes()
    doc.close()

    chunks, pages = extract_pdf_chunks(pdf_bytes, source_name="Dienstanweisung.pdf", topic="Fristen")
    assert pages == 2
    assert len(chunks) == 2
    assert chunks[0]["law"] == "Dienstanweisung.pdf, S. 1"
    assert chunks[1]["law"] == "Dienstanweisung.pdf, S. 2"
    # Deterministic IDs for idempotent re-ingestion
    chunks_again, _ = extract_pdf_chunks(pdf_bytes, source_name="Dienstanweisung.pdf", topic="Fristen")
    assert [c["id"] for c in chunks] == [c["id"] for c in chunks_again]


def test_knowledge_ingest_pdf_endpoint(monkeypatch):
    fake_ingest = SimpleNamespace(
        index_knowledge_pdf=lambda pdf_bytes, source_name, topic: {
            "source": source_name,
            "topic": topic,
            "pages_processed": 2,
            "chunks_indexed": 5,
        }
    )
    monkeypatch.setitem(sys.modules, "knowledge_ingest", fake_ingest)

    pdf_bytes = _make_text_pdf("Test-Dienstanweisung für die Wissensdatenbank.")
    response = client.post(
        "/knowledge/ingest-pdf",
        headers={"X-API-Key": "dev-secret-key"},
        files={"file": ("richtlinie.pdf", pdf_bytes, "application/pdf")},
        data={"topic": "Sozialrecht"},
    )
    assert response.status_code == 200
    assert response.json() == {
        "source": "richtlinie.pdf",
        "topic": "Sozialrecht",
        "pages_processed": 2,
        "chunks_indexed": 5,
    }


def test_async_job_analyze_flow(monkeypatch):
    import time

    fake_triage = SimpleNamespace(
        triage_document=lambda subject, text, received_at: SimpleNamespace(
            urgent=True,
            urgency_reason="Dringende Rückfrage im Stapelbetrieb.",
            deadlines=["innerhalb von 7 Tagen"],
        )
    )
    fake_rag = SimpleNamespace(
        ask_rag=lambda q: {
            "matched_norms": ["§ 41 VwVfG"],
            "answer": "Entwurf gemäß § 41 VwVfG.",
        }
    )
    monkeypatch.setitem(sys.modules, "triage", fake_triage)
    monkeypatch.setitem(sys.modules, "rag", fake_rag)

    payload = {
        "sender": "Landratsamt Tübingen",
        "subject": "Stapeltest",
        "text": "Bitte Rückmeldung innerhalb von 7 Tagen.",
        "received_at": "2026-12-30",
        "dms_object_id": "ENAIO-2026-010001",
    }
    submit_resp = client.post("/jobs/analyze", json=payload, headers={"X-API-Key": "dev-secret-key"})
    assert submit_resp.status_code == 202
    job_id = submit_resp.json()["job_id"]
    assert submit_resp.json()["status"] == "queued"

    status_data = None
    for _ in range(30):
        poll_resp = client.get(f"/jobs/{job_id}", headers={"X-API-Key": "dev-secret-key"})
        assert poll_resp.status_code == 200
        status_data = poll_resp.json()
        if status_data["status"] in ("done", "failed"):
            break
        time.sleep(0.05)

    assert status_data is not None
    assert status_data["status"] == "done"
    assert status_data["result"]["urgent"] is True
    assert status_data["result"]["deadlines"] == ["innerhalb von 7 Tagen"]
    assert status_data["result"]["dms_object_id"] == "ENAIO-2026-010001"


def test_async_job_not_found():
    response = client.get("/jobs/non-existent-id", headers={"X-API-Key": "dev-secret-key"})
    assert response.status_code == 404


def test_async_job_failure_recorded(monkeypatch):
    import time

    def broken_triage(*args, **kwargs):
        raise RuntimeError("Ollama offline")

    monkeypatch.setitem(sys.modules, "triage", SimpleNamespace(triage_document=broken_triage))
    monkeypatch.setitem(sys.modules, "rag", SimpleNamespace(ask_rag=lambda q: {"matched_norms": [], "answer": ""}))

    payload = {
        "sender": "Sozialamt Tübingen",
        "subject": "Fehlerfall",
        "text": "Testtext",
        "received_at": "2026-12-30",
    }
    submit_resp = client.post("/jobs/analyze", json=payload, headers={"X-API-Key": "dev-secret-key"})
    assert submit_resp.status_code == 202
    job_id = submit_resp.json()["job_id"]

    status_data = None
    for _ in range(30):
        poll_resp = client.get(f"/jobs/{job_id}", headers={"X-API-Key": "dev-secret-key"})
        status_data = poll_resp.json()
        if status_data["status"] in ("done", "failed"):
            break
        time.sleep(0.05)

    assert status_data is not None
    assert status_data["status"] == "failed"
    assert "Ollama offline" in status_data["error"]