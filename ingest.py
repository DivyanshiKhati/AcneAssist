
import fitz
import os

PDF_PATH = "data/Acne-PIL-July-2024-.pdf"


def extract_text(pdf_path):

    document = fitz.open(pdf_path)

    pages = []

    for page_number, page in enumerate(document):

        text = page.get_text("text")

        pages.append({
            "page": page_number + 1,
            "text": text
        })

    return pages


if __name__ == "__main__":

    pages = extract_text(PDF_PATH)

    print("Total pages:", len(pages))

    for page in pages:
        print("\nPAGE:", page["page"])
        print(page["text"][:500])
