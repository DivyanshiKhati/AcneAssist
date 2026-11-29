
import streamlit as st
import faiss
import json
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer

# Project directory
BASE_DIR = Path(__file__).resolve().parent


# Load resources only when required
@st.cache_resource
def load_resources():

    print("Loading embedding model...")

    # 1. Load embedding model
    model = SentenceTransformer("all-MiniLM-L6-v2")

    print("Loading FAISS index...")

    # 2. Load FAISS index
    index_path = BASE_DIR / "vectorstore" / "acne_index.faiss"
    index = faiss.read_index(str(index_path))

    print("Loading text chunks...")

    # 3. Load original text chunks
    chunks_path = BASE_DIR / "data" / "chunks.json"

    with open(chunks_path, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    print("All resources loaded successfully!")

    return model, index, chunks


# 4. Retrieve relevant chunks
def retrieve_context(question, top_k=3):

    # Load cached resources
    model, index, chunks = load_resources()

    # Convert question into embedding
    question_embedding = model.encode([question])

    # Convert to float32 NumPy array
    question_embedding = np.array(
        question_embedding,
        dtype="float32"
    )

    # Normalize embedding
    faiss.normalize_L2(question_embedding)

    # Avoid requesting more results than available
    k = min(top_k, index.ntotal)

    # Search FAISS index
    distances, indices = index.search(
        question_embedding,
        k
    )

    results = []

    for idx in indices[0]:

        if idx != -1 and idx < len(chunks):
            results.append(chunks[idx])

    return results


# 5. Test retrieval locally
if __name__ == "__main__":

    question = "What causes acne?"

    results = retrieve_context(question)

    for i, result in enumerate(results, 1):

        print(f"\nResult {i}:")
        print(result)
