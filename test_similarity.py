
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

sentences = [
    "Excess oil production can cause acne.",
    "Oily skin can contribute to pimples.",
    "The capital of India is New Delhi."
]

# Generate vectors
vectors = model.encode(
    sentences,
    normalize_embeddings=True
)

# Compare sentence 1 with the other sentences
similarities = cosine_similarity(
    [vectors[0]],
    vectors
)

for i, sentence in enumerate(sentences):

    print("\nSentence:", sentence)
    print("Similarity:", round(similarities[0][i], 4))
