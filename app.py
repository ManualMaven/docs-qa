from pathlib import Path
import re
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DOCS_PATH = Path("docs")
MIN_SCORE = 0.10
TOP_K = 3


def normalize_text(text: str) -> str:
    text = text.lower().strip()

    replacements = {
        "authorise": "authorize",
        "authorised": "authorized",
        "authorisation": "authorization",
        "authorising": "authorizing",
        "authenticate": "authentication",
        "authenticating": "authentication",
        "auth": "authentication",
        "log in": "login",
        "sign in": "login",
        "api key": "apikey",
        "api keys": "apikeys",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    text = re.sub(r"[^a-z0-9\s-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_docs():
    documents = []
    for file_path in DOCS_PATH.glob("*.md"):
        text = file_path.read_text(encoding="utf-8").strip()
        documents.append(
            {
                "filename": file_path.name,
                "content": text,
            }
        )
    return documents


def split_into_chunks(text, chunk_size=350):
    words = text.split()
    if not words:
        return []

    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i : i + chunk_size]).strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def build_chunk_index(documents):
    all_chunks = []
    for doc in documents:
        chunks = split_into_chunks(doc["content"])
        for chunk in chunks:
            all_chunks.append(
                {
                    "filename": doc["filename"],
                    "chunk": chunk,
                    "normalized_chunk": normalize_text(chunk),
                }
            )
    return all_chunks


def search_docs(query, chunks, top_k=TOP_K):
    if not chunks:
        return []

    normalized_query = normalize_text(query)
    texts = [c["normalized_chunk"] for c in chunks]

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(texts + [normalized_query])

    query_vector = matrix[-1]
    doc_vectors = matrix[:-1]

    similarities = cosine_similarity(query_vector, doc_vectors).flatten()
    ranked_indices = similarities.argsort()[::-1]

    results = []
    for idx in ranked_indices[:top_k]:
        results.append(
            {
                "filename": chunks[idx]["filename"],
                "chunk": chunks[idx]["chunk"],
                "score": float(similarities[idx]),
            }
        )
    return results


st.set_page_config(page_title="Docs Q&A", layout="wide")
st.title("Docs Q&A Assistant")
st.write("Ask a question about the documentation and retrieve the most relevant answers.")

documents = load_docs()
chunks = build_chunk_index(documents)

query = st.text_input("Ask a question", placeholder="How do I authenticate?")

if query:
    results = search_docs(query, chunks)

    st.subheader("Suggested answer")
    if results and results[0]["score"] >= MIN_SCORE:
        best = results[0]
        st.write(best["chunk"])
        st.caption(f"Source: {best['filename']} · Similarity score: {best['score']:.3f}")
    else:
        st.write("I couldn't find a strong match in the docs. Try rephrasing your question.")

    if results:
        st.subheader("Top matches")
        for i, result in enumerate(results, start=1):
            st.markdown(f"### Result {i}")
            st.write(f"**Source:** {result['filename']}")
            st.write(f"**Similarity score:** {result['score']:.3f}")
            st.write(result["chunk"])
    else:
        st.info("No documentation chunks were indexed. Check that your docs folder contains non-empty .md files.")
