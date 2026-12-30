# KI-Integrator Lab — Lokaler RAG-Microservice für Behördenpost

Prototyp eines lokal betriebenen REST-Service (FastAPI, Qdrant, Ollama) zur Vorprüfung eingehender Dokumente im öffentlichen Dienst. Der Service erkennt Fristen, bewertet die Dringlichkeit und ordnet passende Rechtsnormen per lokalem RAG zu — ohne Datenabfluss in externe Clouds.

## Architektur & DMS-Integration (z. B. enaio)

```text
[DMS enaio / RPA]
       │  POST /analyze (Header: X-API-Key, Body: dms_object_id + Text)
       ▼
[FastAPI Service] ──► Validierung (Pydantic) + API-Key-Schutz
       │
       ├──► [Ollama (lokal)]   KI-Triage mit Structured Output (urgent, Begründung, Fristen)
       ├──► [Qdrant (Docker)]  Semantische Normsuche (fastembed, 384d)
       └──► [Ollama (lokal)]   Antwortgenerierung nur bei gefundenen Normen (gemma3:12b)
       │
       ▼
[JSON-Antwort] → Wiedervorlage & Entwurf im DMS (Human-in-the-Loop)
```

## Endpunkte

| Methode | Pfad | Zweck | Schutz |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | Statusprüfung von Qdrant und Ollama (`ok` / `degraded`) | offen (Monitoring) |
| `POST` | `/analyze` | KI-Triage (Dringlichkeit & Fristen), Normsuche und RAG-Antwort für JSON-Text (inkl. `dms_object_id`) | `X-API-Key` (`401`) |
| `POST` | `/analyze-pdf` | Direkter PDF-Upload (Textschicht via PyMuPDF + lokaler Vision-OCR-Fallback über `gemma3:12b` für Scans) | `X-API-Key` (`401`) |
| `POST` | `/jobs/analyze` | Asynchrone Stapelverarbeitung (`202 Accepted` + `job_id`, begrenzte Worker-Queue ohne Timeouts) | `X-API-Key` (`401`) |
| `GET` | `/jobs/{job_id}` | Status- und Ergebnisabfrage für Hintergrundjobs (`queued` / `running` / `done` / `failed`) | `X-API-Key` (`401`) |
| `POST` | `/knowledge/ingest-pdf` | PDF-Dienstanweisungen automatisch chunken (inkl. Dateiname & Seitenzahl) und idempotent in Qdrant indexieren | `X-API-Key` (`401`) |
| `POST` | `/webhook` | Regelbasierte Fristen- und Dringlichkeitsprüfung ohne LLM (Vergleich/Demo) | offen (Demo) |

## Datenschutz & Betriebskonzept (DSGVO)

- **100 % lokale Verarbeitung:** Embeddings (`paraphrase-multilingual-MiniLM-L12-v2`), Vektordatenbank (`Qdrant`) und LLM (`Ollama`) laufen lokal. Es werden keine personenbezogenen Daten an Cloud-APIs übertragen.
- **Datensparsame Protokollierung (Art. 5 DSGVO):** Logs enthalten nur technische Metadaten (Absender, Dringlichkeit, Anzahl gefundener Normen, Laufzeit, Fehlerstatus) — niemals den Dokumententext.
- **Halluzinationsschutz:** Liefert die Vektorsuche keine Norm oberhalb des Schwellenwerts (`score_threshold = 0.45`), wird das LLM nicht aufgerufen.
- **Fehlertoleranz & Human-in-the-Loop:** Bei Ausfall von Qdrant oder Ollama antwortet `/analyze` sauber mit `503 Service Unavailable`. Der Service trifft keine Verwaltungsentscheidungen, sondern unterstützt die Sachbearbeitung.

## Lokal starten & testen

```powershell
# 1. Vektordatenbank starten und Beispielnormen laden
docker compose up -d qdrant
.\.venv\Scripts\python ingest.py

# 2. API lokal starten (Swagger unter http://127.0.0.1:8000/docs)
.\.venv\Scripts\uvicorn main:app --reload

# 3. Automatisierte Tests ausführen (ohne laufendes Ollama/Qdrant)
.\.venv\Scripts\pytest

# 4. Live-Qualitätstest der KI-Triage (10 typische Behördenschreiben, erfordert Ollama)
.\.venv\Scripts\python eval_triage.py
```

Standard-API-Key für lokale Tests: `dev-secret-key` (konfigurierbar über die Umgebungsvariable `API_KEY`).

## Ausblick (nächste Ausbaustufen für den Produktivbetrieb)

- **Persistente Job-Queue:** Ablösung der In-Memory-Queue (`jobs.py`) durch Redis/PostgreSQL für Multi-Instance-Betrieb und Neustart-Resistenz.
- **Kontinuierliche Evaluierung:** Ausbau von `eval_triage.py` auf 30–50 reale Testfälle zur Qualitätssicherung bei Modell- oder Prompt-Updates.