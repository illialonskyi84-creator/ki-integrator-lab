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