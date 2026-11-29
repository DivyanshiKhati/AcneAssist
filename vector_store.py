
import json
import os
import numpy as np
import faiss

from sentence_transformers import SentenceTransformer


# File paths
CHUNKS_PATH = "data/chunks.json"
EMBEDDINGS_PATH = "data/embeddings.npy"

INDEX_PATH = "vectorstore/acne_index.faiss"

# Number of results to retrieve
TOP_K = 3


# Step 1: Load chunks and embeddings

with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
    chunks = json.load(file)

embeddings = np.load(EMBEDDINGS_PATH)

print("Chunks loaded:", len(chunks))
print("Embeddings shape:", embeddings.shape)


# Step 2: Check data consistency

if len(chunks) != len(embeddings):
    raise ValueError("Number of chunks and embeddings do not match!")


# Step 3: Create FAISS index

dimension = embeddings.shape[1]

index = faiss.IndexFlatIP(dimension)


# Step 4: Add embeddings to the index

index.add(embeddings.astype("float32"))

print("Vectors added to FAISS:", index.ntotal)


# Step 5: Save FAISS index

os.makedirs("vectorstore", exist_ok=True)

faiss.write_index(index, INDEX_PATH)

print("FAISS index saved successfully!")


# Step 6: Load the embedding model

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


# Step 7: Search function

def search_documents(query, top_k=TOP_K):

    # Convert question into embedding
    query_vector = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # Search FAISS index
    scores, indices = index.search(
        query_vector.astype("float32"),
        top_k
    )

    results = []

    # Retrieve original chunks
    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        results.append({
            "score": float(score),
            "chunk": chunks[idx]
        })

    return results


# Step 8: Test retrieval

if __name__ == "__main__":

    question = "Why does my pipmples look inflamed?"

    results = search_documents(question)

    print("\nUSER QUESTION:", question)

    for rank, result in enumerate(results, start=1):

        print("\n--------------------------")
        print("Rank:", rank)
        print("Similarity:", round(result["score"], 4))
        print("Page:", result["chunk"]["page"])
        print("Retrieved text:")
        print(result["chunk"]["text"])
