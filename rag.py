import httpx
import os
import httpx
from search import COLLECTION, client, model

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
LLM_MODEL = os.getenv("LLM_MODEL", "gemma3:12b")


def retrieve(question: str, limit: int = 2) -> list[dict]:
    query_vector = next(model.embed([question])).tolist()
    result = client.query_points(
        collection_name=COLLECTION,
        query=query_vector,
        limit=limit,
        score_threshold=0.45,
    )
    return [hit.payload for hit in result.points]


def ask_rag(question: str) -> dict:
    docs = retrieve(question)
    if not docs:
        return {
            "matched_norms": [],
            "answer": "В локальной базе норм нет релевантных данных по этому вопросу.",
        }

    context = "\n".join(f"- {d['law']}: {d['text']}" for d in docs)
    prompt = (
        "Ты ассистент для работы с немецкими ведомствами. "
        "Отвечай кратко, строго на основе контекста ниже, с указанием параграфа.\n\n"
        f"Контекст:\n{context}\n\nВопрос: {question}"
    )
    response = httpx.post(
        OLLAMA_URL,
        json={
            "model": LLM_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        },
        timeout=120.0,
    )
    response.raise_for_status()
    return {
        "matched_norms": [d["law"] for d in docs],
        "answer": response.json()["message"]["content"],
    }


if __name__ == "__main__":
    print(ask_rag("Обязаны ли в госучреждении пригласить на собеседование с инвалидностью?"))