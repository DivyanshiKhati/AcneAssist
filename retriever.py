
import faiss
import json
import numpy as np
from sentence_transformers import SentenceTransformer

# 1. Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# 2. Load the FAISS index
index = faiss.read_index("vectorstore/acne_index.faiss")

# 3. Load original text chunks
with open("data/chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)


# 4. Function to retrieve relevant chunks
def retrieve_context(question, top_k=3):

    # Convert question into embedding
    question_embedding = model.encode([question])

    # Convert to NumPy array
    question_embedding = np.array(
        question_embedding, dtype="float32"
    )

    # Normalize embedding
    faiss.normalize_L2(question_embedding)

    # Search FAISS index
    distances, indices = index.search(
        question_embedding, top_k
    )

    results = []

    for idx in indices[0]:
        if idx != -1:
            results.append(chunks[idx])

    return results


# 5. Test retrieval
if __name__ == "__main__":

    question = "What causes acne?"

    results = retrieve_context(question)

    for i, result in enumerate(results, 1):
        print(f"\nResult {i}:")
        print(result)
