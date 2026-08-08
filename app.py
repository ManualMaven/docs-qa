from pathlib import Path
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DOCS_PATH = Path("docs")

def load_docs():
    documents = []
    for file_path in DOCS_PATH.glob("*.md"):
        text = file_path.read_text(encoding="utf-8")
        documents.append({
            "filename": file_path.name,
            "content": text
        })
    return documents

def split_into_chunks(text, chunk_size=350):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
    return chunks

def build_chunk_index(documents):
    all_chunks = []
    for doc in documents:
        chunks = split_into_chunks(doc["content"])
        for chunk in chunks:
            all_chunks.append({
                "filename": doc["filename"],
                "chunk": chunk
            })
    return all_chunks

def search_docs(query, chunks):
    texts = [c["chunk"] for c in chunks]
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(texts + [query])

    query_vector = matrix[-1]
    doc_vectors = matrix[:-1]

    similarities = cosine_similarity(query_vector, doc_vectors).flatten()
    ranked_indices = similarities.argsort()[::-1]

    results = []
    for idx in ranked_indices[:3]:
        results.append({
            "filename": chunks[idx]["filename"],
            "chunk": chunks[idx]["chunk"],
            "score": float(similarities[idx])
        })
    return results

st.set_page_config(page_title="Docs Q&A", layout="wide")
st.title("Docs Q&A Assistant")
st.write("Ask a question about the documentation and retrieve the most relevant answers.")

documents = load_docs()
chunks = build_chunk_index(documents)

query = st.text_input("Ask a question", placeholder="How do I authenticate?")

if query:
    results = search_docs(query, chunks)

    if results:
        best = results[0]
        st.subheader("Suggested answer")
        st.write(best["chunk"])

    st.subheader("Top matches")
    for i, result in enumerate(results, start=1):
        st.markdown(f"### Result {i}")
        st.write(f"**Source:** {result['filename']}")
        st.write(f"**Similarity score:** {result['score']:.3f}")
        st.write(result["chunk"])
