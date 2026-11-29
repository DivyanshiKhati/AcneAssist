
import os
from groq import Groq
from dotenv import load_dotenv

# Load API key from .env file
load_dotenv()

# Initialize Groq
client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

def generate_answer(question, context):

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

    response = client.chat.completions.create(
       model="openai/gpt-oss-120b",
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.3
    )

    return response.choices[0].message.content
