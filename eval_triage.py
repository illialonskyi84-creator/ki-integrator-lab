r"""Live-Evaluierung der KI-Triage anhand von 10 typischen Behördenschreiben.

Voraussetzung: laufende lokale Ollama-Instanz (z. B. gemma3:12b).
Aufruf: .\.venv\Scripts\python eval_triage.py
"""

import time
from triage import triage_document

EVAL_CASES = [
    {
        "name": "1. Relative Frist (2 Wochen + Ablehnungsdrohung)",
        "expected_urgent": True,
        "expect_empty_deadlines": False,
        "subject": "Rückfrage zum Antrag",
        "text": "Bitte reichen Sie die fehlenden Nachweise innerhalb von zwei Wochen nach, ansonsten müssen wir Ihren Antrag ablehnen.",
    },
    {
        "name": "2. Drohende Stromsperre (ohne Kalenderdatum)",
        "expected_urgent": True,
        "expect_empty_deadlines": False,
        "subject": "Hilfe benötigt",
        "text": "Unser Stromanbieter hat angekündigt, uns am Freitag den Strom abzustellen. Wir haben zwei kleine Kinder und brauchen dringend Unterstützung.",
    },
    {
        "name": "3. Bestätigung mit altem Briefdatum",
        "expected_urgent": False,
        "expect_empty_deadlines": True,
        "subject": "Bestätigung Ihres Schreibens",
        "text": "Vielen Dank für Ihre Mitteilung vom 12.11.2026. Wir haben Ihre neue Telefonnummer in unseren Akten vermerkt. Weitere Schritte sind nicht erforderlich.",
    },
    {
        "name": "4. Konkrete Frist für Unterlagen",
        "expected_urgent": True,
        "expect_empty_deadlines": False,
        "subject": "Fehlende Unterlagen",
        "text": "Für die Weiterbearbeitung Ihres Antrags benötigen wir Ihren aktuellen Mietvertrag bis zum 15.01.2027.",
    },
    {
        "name": "5. Widerspruchsfrist (Rechtsbehelfsbelehrung)",
        "expected_urgent": True,
        "expect_empty_deadlines": False,
        "subject": "Rechtsbehelfsbelehrung zum Bescheid",
        "text": "Gegen diesen Bescheid kann innerhalb eines Monats nach Bekanntgabe Widerspruch beim Sozialgericht eingelegt werden.",
    },
    {
        "name": "6. Allgemeine Anfrage ohne Handlungsdruck",
        "expected_urgent": False,
        "expect_empty_deadlines": True,
        "subject": "Öffnungszeiten Bürgerbüro",
        "text": "Guten Tag, könnten Sie mir bitte mitteilen, wann das Bürgerbüro donnerstags geöffnet hat? Vielen Dank im Voraus.",
    },
    {
        "name": "7. Unverbindliche Einladung (Zukunftsdatum, freiwillig)",
        "expected_urgent": False,
        "expect_empty_deadlines": True,
        "subject": "Einladung zur Fachtagung Digitalisierung",
        "text": "Wir laden Sie herzlich zur unverbindlichen Fachtagung am 20.03.2027 in Stuttgart ein. Eine Teilnahme ist freiwillig.",
    },
    {
        "name": "8. Letzte Mahnung ('unverzüglich', ohne Datum)",
        "expected_urgent": True,
        "expect_empty_deadlines": False,
        "subject": "Letzte Mahnung – offene Forderung",
        "text": "Trotz mehrfacher Erinnerung ist der Betrag noch offen. Bitte überweisen Sie den Betrag unverzüglich, da sonst die Vollstreckung eingeleitet wird.",
    },
    {
        "name": "9. Internes Protokoll zur Kenntnisnahme",
        "expected_urgent": False,
        "expect_empty_deadlines": True,
        "subject": "Protokoll Teamsitzung 05.12.2026",
        "text": "Anbei erhalten Sie das Protokoll unserer letzten Besprechung vom 05.12.2026 zur Kenntnisnahme. Es sind keine weiteren Aufgaben offen.",
    },
    {
        "name": "10. Zwei Daten: alter Bescheid + neue Frist",
        "expected_urgent": True,
        "expect_empty_deadlines": False,
        "subject": "Stellungnahme zum Bescheid vom 01.10.2026",
        "text": "Bezugnehmend auf unseren Bescheid vom 01.10.2026 bitten wir um Ihre schriftliche Stellungnahme bis spätestens 22.01.2027.",
    },
]


def main() -> None:
    urgent_ok = 0
    deadline_ok = 0
    total_ms = 0

    for case in EVAL_CASES:
        t0 = time.perf_counter()
        res = triage_document(case["subject"], case["text"], "2026-12-29")
        ms = int((time.perf_counter() - t0) * 1000)
        total_ms += ms

        u_pass = res.urgent == case["expected_urgent"]
        d_pass = (len(res.deadlines) == 0) if case["expect_empty_deadlines"] else (len(res.deadlines) > 0)
        if u_pass:
            urgent_ok += 1
        if d_pass:
            deadline_ok += 1

        status = "PASS" if (u_pass and d_pass) else "FAIL"
        print(f"[{status}] {case['name']} ({ms} ms)")
        print(f"       urgent={res.urgent} | deadlines={res.deadlines}")
        print(f"       reason={res.urgency_reason}")

    avg_ms = total_ms // len(EVAL_CASES)
    print(f"\nErgebnis: urgent={urgent_ok}/{len(EVAL_CASES)}, deadlines={deadline_ok}/{len(EVAL_CASES)}, avg={avg_ms} ms")


if __name__ == "__main__":
    main()
