import base64
import os
import pymupdf
import httpx

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
VISION_MODEL = os.getenv("VISION_MODEL", os.getenv("LLM_MODEL", "gemma3:12b"))
MAX_PDF_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_OCR_PAGES = 5
MIN_TEXT_LAYER_CHARS = 30


def _ocr_page_with_ollama(png_bytes: bytes) -> str:
    b64_image = base64.b64encode(png_bytes).decode("ascii")
    response = httpx.post(
        OLLAMA_URL,
        json={
            "model": VISION_MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Extrahiere den gesamten lesbaren Text aus diesem gescannten Behördendokument "
                        "möglichst wortgetreu. Gib ausschließlich den erkannten Text zurück, ohne "
                        "Kommentare oder Zusammenfassungen."
                    ),
                    "images": [b64_image],
                }
            ],
            "stream": False,
            "options": {"temperature": 0},
        },
        timeout=120.0,
    )
    response.raise_for_status()
    return response.json()["message"]["content"].strip()


def extract_text_from_pdf(pdf_bytes: bytes) -> tuple[str, str]:
    """Extracts text from a PDF. Uses native text layer first, falls back to local vision OCR."""
    if not pdf_bytes:
        raise ValueError("Die hochgeladene Datei ist leer.")
    if len(pdf_bytes) > MAX_PDF_BYTES:
        raise ValueError("Die PDF-Datei überschreitet das Limit von 10 MB.")

    try:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise ValueError("Ungültige oder beschädigte PDF-Datei.") from exc

    with doc:
        if doc.page_count == 0:
            raise ValueError("Die PDF-Datei enthält keine Seiten.")

        pages_text = [page.get_text("text").strip() for page in doc]
        combined_text = "\n\n".join(t for t in pages_text if t).strip()
        if len(combined_text) >= MIN_TEXT_LAYER_CHARS:
            return combined_text, "text_layer"

        # Fallback for scanned PDFs without embedded text layer
        ocr_chunks: list[str] = []
        for page_index in range(min(doc.page_count, MAX_OCR_PAGES)):
            pix = doc[page_index].get_pixmap(dpi=150)
            ocr_text = _ocr_page_with_ollama(pix.tobytes("png"))
            if ocr_text:
                ocr_chunks.append(ocr_text)

        ocr_combined = "\n\n".join(ocr_chunks).strip()
        if not ocr_combined:
            raise ValueError("Aus der PDF-Datei konnte kein lesbarer Text extrahiert werden.")
        return ocr_combined, "ocr_vision"
