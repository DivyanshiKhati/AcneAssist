
import json
from ingest import extract_text

# Configuration
CHUNK_SIZE = 250
CHUNK_OVERLAP = 50

PDF_PATH = "data/Acne-PIL-July-2024-.pdf"


def create_chunks(pages):

    all_chunks = []
    chunk_id = 1

    for page in pages:

        text = page["text"]

        # Convert page text into individual words
        words = text.split()

        start = 0

        while start < len(words):

            # Find the ending position
            end = start + CHUNK_SIZE

            # Extract words for this chunk
            chunk_words = words[start:end]

            # Convert words back into text
            chunk_text = " ".join(chunk_words)

            # Store chunk with metadata
            all_chunks.append({
                "chunk_id": chunk_id,
                "page": page["page"],
                "text": chunk_text,
                "word_count": len(chunk_words)
            })

            chunk_id += 1

            # Move forward, keeping overlap
            start += CHUNK_SIZE - CHUNK_OVERLAP

    return all_chunks


if __name__ == "__main__":

    # Step 1: Extract PDF text
    pages = extract_text(PDF_PATH)

    # Step 2: Generate chunks
    chunks = create_chunks(pages)

    # Step 3: Display results
    print("Total chunks:", len(chunks))

    for chunk in chunks[:3]:

        print("\n--------------------------")
        print("Chunk ID:", chunk["chunk_id"])
        print("Page:", chunk["page"])
        print("Word count:", chunk["word_count"])
        print("Text:", chunk["text"][:300])

    # Step 4: Save chunks
    with open("data/chunks.json", "w", encoding="utf-8") as file:

        json.dump(
            chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nChunks saved successfully!")
