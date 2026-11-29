
import json
import numpy as np

from sentence_transformers import SentenceTransformer


# Step 1: Define paths
CHUNKS_PATH = "data/chunks.json"
EMBEDDINGS_PATH = "data/embeddings.npy"

# Step 2: Load our chunks
with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
    chunks = json.load(file)

print("Total chunks loaded:", len(chunks))


# Step 3: Load the pretrained embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


# Step 4: Extract text from chunks
texts = [chunk["text"] for chunk in chunks]


# Step 5: Generate embeddings
embeddings = model.encode(
    texts,
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=True
)


# Step 6: Save embeddings
np.save(EMBEDDINGS_PATH, embeddings)


# Step 7: Display results
print("\nEmbedding generation completed!")

print("Number of chunks:", len(chunks))
print("Embedding shape:", embeddings.shape)

print("\nFirst embedding:")
print(embeddings[0])

print("\nFirst embedding dimensions:")
print(len(embeddings[0]))
