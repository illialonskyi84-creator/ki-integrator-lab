from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue
import os

COLLECTION = "behoerden_norms"

client = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))
model = TextEmbedding(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")


def search_norms(question: str, topic: str | None = None, limit: int = 2):
    query_vector = next(model.embed([question])).tolist()
    query_filter = None
    if topic:
        query_filter = Filter(
            must=[FieldCondition(key="topic", match=MatchValue(value=topic))]
        )

    result = client.query_points(
        collection_name=COLLECTION,
        query=query_vector,
        query_filter=query_filter,
        limit=limit,
    )
    for hit in result.points:
        print(f"[{hit.score:.3f}] {hit.payload['law']} ({hit.payload['topic']}): {hit.payload['text']}")


if __name__ == "__main__":
    print("--- Semantische Suche (Bewerbung / Schwerbehinderung) ---")
    search_norms("Muss ein öffentlicher Arbeitgeber schwerbehinderte Bewerber zum Vorstellungsgespräch einladen?")

    print("\n--- Semantische Suche mit Metadatenfilter topic='Fristen' ---")
    search_norms("Zustellung per Post", topic="Fristen")