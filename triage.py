import os
import httpx
from pydantic import BaseModel, Field

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
LLM_MODEL = os.getenv("LLM_MODEL", "gemma3:12b")


class TriageResult(BaseModel):
    urgent: bool = Field(..., description="Ist das Dokument dringend?")
    urgency_reason: str = Field(..., description="Kurze Begründung auf Deutsch")
    deadlines: list[str] = Field(
        default_factory=list,
        description="Erkannte Fristen (konkrete Daten oder Zeitangaben wie 'innerhalb von 14 Tagen')",
    )


def triage_document(subject: str, text: str, received_at: str) -> TriageResult:
    prompt = (
        "Du bist ein Assistent für die Posteingangsprüfung einer deutschen Behörde.\n"
        "Analysiere das folgende Schreiben und bewerte:\n"
        "1. Ist es dringend (urgent)? Dringend sind Schreiben mit konkreten oder relativen Fristen "
        "(z. B. 'innerhalb von 14 Tagen', 'bis Ende nächster Woche'), Mahnungen, drohenden Nachteilen "
        "(z. B. Stromsperre, Leistungsentzug, Zwangsvollstreckung) oder dringenden Rückfragen.\n"
        "   Nicht dringend sind allgemeine Informationen oder Schreiben ohne Handlungsdruck.\n"
        "2. Gib eine kurze, sachliche Begründung auf Deutsch (urgency_reason).\n"
        "3. Liste nur echte, verbindliche Fristen oder Handlungszeiträume auf (deadlines) — "
        "keine bloßen Briefdaten aus der Vergangenheit und keine unverbindlichen Veranstaltungstermine "
        "(z. B. freiwillige Einladungen). Übernimm Fristen WÖRTLICH aus dem Text "
        "(z. B. '15.01.2027' oder 'innerhalb von zwei Wochen') und berechne NIEMALS selbst "
        "ein Kalenderdatum aus relativen Zeitangaben.\n\n"
        f"Eingangsdatum: {received_at}\n"
        f"Betreff: {subject}\n"
        f"Text: {text}"
    )

    response = httpx.post(
        OLLAMA_URL,
        json={
            "model": LLM_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "format": TriageResult.model_json_schema(),
            "options": {"temperature": 0},
        },
        timeout=120.0,
    )
    response.raise_for_status()
    content = response.json()["message"]["content"]
    return TriageResult.model_validate_json(content)


if __name__ == "__main__":
    sample = triage_document(
        subject="Dringende Mitteilung",
        text="Bitte reichen Sie die fehlenden Nachweise innerhalb von 14 Tagen nach, sonst wird die Leistung eingestellt.",
        received_at="2026-12-29",
    )
    print(sample.model_dump_json(indent=2))
