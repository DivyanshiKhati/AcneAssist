
import os
from groq import Groq
from dotenv import load_dotenv

# Load .env for local development
# On Render, environment variables are loaded automatically.
load_dotenv()


def generate_answer(question, context):

    # Get API key
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing. Please configure it."
        )

    # Initialize Groq client when needed
    client = Groq(api_key=api_key)

    # Prepare prompt
    prompt = f"""
    You are AcneAssist, an educational acne information assistant.

    Answer the question using the provided context.

    If the answer is not present in the context,
    say that the document does not provide enough information.

    Do not diagnose diseases or prescribe medicines.

    CONTEXT:
    {context}

    QUESTION:
    {question}

    ANSWER:
    """

    # Generate response
    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.3
    )

    return response.choices[0].message.content
