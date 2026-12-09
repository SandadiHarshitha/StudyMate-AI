
from src.embeddings import create_embeddings, model
from src.vector_store import (
    create_vector_store,
    search_similar_chunks
)
import re


def build_rag_pipeline(chunks):
    """
    Create embeddings and build the FAISS vector database.
    """

    if not chunks:
        raise ValueError("No PDF chunks available.")

    embeddings = create_embeddings(chunks)
    index = create_vector_store(embeddings)

    return index

def is_reference_chunk(text):
    text = text.lower()

    reference_terms = [
        "references",
        "bibliography",
        "proceedings",
        "intl. conf",
        "international conference",
        "prentice hall",
        "addison-wesley",
        "isbn",
        "vol.",
        "pp.",
        "focused tutorial",
        "immediate access",
        "state-of-the-art, proven design techniques",
        "high-powered design techniques",
        "low-voltage, low-power vlsi subsystems",
        "kiat-seng yeo",
        "kaushik roy",
        "ph.d."
    ]

    return any(term in text for term in reference_terms)
def retrieve_relevant_chunks(
    question,
    chunks,
    index,
    k=15,
    min_similarity=0.35,
    neighbor_window=0,
    max_results=5
):
    """
    Retrieve relevant PDF chunks using cosine similarity.
    Reject unrelated questions instead of forcing a match.
    """

    if not isinstance(question, str) or not question.strip():
        return []

    if not chunks or index is None or index.ntotal == 0:
        return []

    # STEP 1: Generate question embedding
    query_embedding = model.encode([question])[0]

    # STEP 2: Search FAISS
    scores, indices = search_similar_chunks(
        index,
        query_embedding,
        k
    )

    # STEP 3: Keep valid matches
    matched_chunks = []

    for score, chunk_index in zip(scores, indices):

        chunk_index = int(chunk_index)
        score = float(score)

        if chunk_index < 0 or chunk_index >= len(chunks):
            continue

        matched_chunks.append({
            "index": chunk_index,
            "score": score
        })

    if not matched_chunks:
        return []

    # STEP 4: Filter irrelevant matches
    relevant_matches = [
        item for item in matched_chunks
        if item["score"] >= min_similarity
    ]
    # Remove bibliography and reference-list chunks
    relevant_matches = [
    item for item in relevant_matches
    if not is_reference_chunk(
        chunks[item["index"]]["text"]
    )
    ]

    # Reject if no passage meets the minimum threshold
    if not relevant_matches:
        return []

    # STEP 5: Select the best matches
    relevant_matches.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    relevant_matches = relevant_matches[:max_results]

    # STEP 6: Prepare results
    results = []

    for item in relevant_matches:

        chunk = chunks[item["index"]].copy()

        chunk["retrieval_type"] = "direct_match"
        chunk["similarity_score"] = item["score"]

        results.append(chunk)

    return results
