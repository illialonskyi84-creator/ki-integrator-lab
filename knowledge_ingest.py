import uuid
import pymupdf

MAX_KNOWLEDGE_PDF_BYTES = 20 * 1024 * 1024  # 20 MB


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    """Splits text into overlapping chunks without breaking words in half."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Prefer cutting at sentence or word boundary
            split_pos = cleaned.rfind(". ", start, end)
            if split_pos > start + chunk_size // 2:
                end = split_pos + 1
            else:
                space_pos = cleaned.rfind(" ", start, end)
                if space_pos > start:
                    end = space_pos

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break
        start = max(end - overlap, start + 1)

    return chunks


def extract_pdf_chunks(
    pdf_bytes: bytes,
    source_name: str,
    topic: str = "Allgemein",
    chunk_size: int = 500,
    overlap: int = 80,
) -> tuple[list[dict], int]:
    """Extracts page-aware, idempotent chunks from a knowledge PDF."""
    if not pdf_bytes:
        raise ValueError("Die hochgeladene PDF-Datei ist leer.")
    if len(pdf_bytes) > MAX_KNOWLEDGE_PDF_BYTES:
        raise ValueError("Die PDF-Datei überschreitet das Limit von 20 MB.")

    try:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise ValueError("Ungültige oder beschädigte PDF-Datei.") from exc

    all_chunks: list[dict] = []
    with doc:
        page_count = doc.page_count
        if page_count == 0:
            raise ValueError("Die PDF-Datei enthält keine Seiten.")

        for page_idx, page in enumerate(doc, start=1):
            page_text = page.get_text("text")
            for chunk_idx, piece in enumerate(chunk_text(page_text, chunk_size=chunk_size, overlap=overlap)):
                point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_name}:p{page_idx}:c{chunk_idx}"))
                all_chunks.append(
                    {
                        "id": point_id,
                        "law": f"{source_name}, S. {page_idx}",
                        "source": source_name,
                        "page": page_idx,
                        "topic": topic,
                        "text": piece,
                    }
                )

    if not all_chunks:
        raise ValueError("Die PDF-Datei enthält keinen extrahierbaren Text.")

    return all_chunks, page_count


def index_knowledge_pdf(
    pdf_bytes: bytes,
    source_name: str,
    topic: str = "Allgemein",
) -> dict:
    """Chunks a PDF, computes local embeddings, and upserts points into Qdrant."""
    from qdrant_client.models import Distance, PointStruct, VectorParams
    from search import COLLECTION, client, model

    chunks, page_count = extract_pdf_chunks(pdf_bytes, source_name=source_name, topic=topic)

    if not client.collection_exists(COLLECTION):
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=384, distance=Distance.COSINE),
        )

    vectors = list(model.embed([c["text"] for c in chunks]))
    points = [
        PointStruct(id=c["id"], vector=vec.tolist(), payload=c)
        for c, vec in zip(chunks, vectors)
    ]
    client.upsert(collection_name=COLLECTION, points=points)

    return {
        "source": source_name,
        "topic": topic,
        "pages_processed": page_count,
        "chunks_indexed": len(points),
    }
