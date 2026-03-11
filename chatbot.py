import os
from typing import List, Dict, Any

try:
    import google.generativeai as genai
except Exception:  # pragma: no cover - optional dependency
    genai = None


def _build_context(results: Dict[str, Any]) -> str:
    documents = results.get("documents") or [[]]
    metadatas = results.get("metadatas") or [[]]
    distances = results.get("distances") or [[]]

    lines: List[str] = []
    for i in range(len(documents[0])):
        doc = documents[0][i]
        meta = metadatas[0][i] if i < len(metadatas[0]) else {}
        score = 1 - (distances[0][i] if i < len(distances[0]) else 0)
        title = meta.get("title", "Untitled")
        price = meta.get("price", "0.00")
        category = meta.get("category", "Unknown")
        url = meta.get("url", "")

        lines.append(
            f"- Title: {title}\n"
            f"  Price: {price}\n"
            f"  Category: {category}\n"
            f"  Match: {score:.2f}\n"
            f"  URL: {url}\n"
            f"  Description: {doc}"
        )

    return "\n".join(lines)


def _fallback_response(message: str, results: Dict[str, Any]) -> str:
    if not results.get("documents"):
        return "I could not find products that match that request. Try a different query."
    context = _build_context(results)
    return (
        "I do not have an AI model configured, but here are the closest matches:\n\n"
        f"{context}\n\n"
        "If you want a conversational answer, set `GOOGLE_API_KEY` for Gemini."
    )


def generate_chat_response(message: str, collection) -> str:
    normalized = message.strip().lower()
    if normalized in {"total products", "total product", "count products", "product count"}:
        try:
            count = collection.count()
            return f"Total products in the collection: {count}."
        except Exception:
            pass

    results = collection.query(query_texts=[message], n_results=4)

    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key or genai is None:
        return _fallback_response(message, results)

    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-2.5-flash")

        context = _build_context(results)
        prompt = (
            "You are a helpful shopping assistant. Use only the product context below. "
            "If the answer is not in the context, say you don't know and suggest a search.\n\n"
            f"Product context:\n{context}\n\n"
            f"User question: {message}\n"
            "Answer:"
        )

        response = model.generate_content(prompt)
        return response.text
    except Exception:
        return _fallback_response(message, results)
