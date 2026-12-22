from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

COLLECTION = "behoerden_norms"

client = QdrantClient(url="http://localhost:6333")
model = TextEmbedding(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

if not client.collection_exists(COLLECTION):
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=384, distance=Distance.COSINE),
    )

chunks = [
    {
        "id": 1,
        "law": "§ 41 VwVfG",
        "topic": "Fristen",
        "text": "Ein schriftlicher Verwaltungsakt gilt bei Übermittlung per Post am dritten Tag nach der Aufgabe zur Post als bekannt gegeben.",
    },
    {
        "id": 2,
        "law": "§ 83 Abs. 1 SGB XII",
        "topic": "Einkommen",
        "text": "Leistungen, die aufgrund öffentlich-rechtlicher Vorschriften zu einem ausdrücklich genannten Zweck erbracht werden, sind nur soweit als Einkommen zu berücksichtigen, als die Sozialhilfe im Einzelfall demselben Zweck dient.",
    },
    {
        "id": 3,
        "law": "§ 165 Satz 3 SGB IX",
        "topic": "Bewerbung",
        "text": "Öffentliche Arbeitgeber sind verpflichtet, schwerbehinderte Bewerber zu einem Vorstellungsgespräch einzuladen, sofern die fachliche Eignung nicht offensichtlich fehlt.",
    },
]

vectors = list(model.embed([c["text"] for c in chunks]))

points = [
    PointStruct(id=c["id"], vector=vec.tolist(), payload=c)
    for c, vec in zip(chunks, vectors)
]

client.upsert(collection_name=COLLECTION, points=points)
print(f"In Qdrant gespeichert: {len(points)} Chunks")