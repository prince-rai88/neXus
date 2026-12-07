import os

from groq import Groq
from google import genai


# Initialize provider clients
groq_client = Groq(
    api_key=os.environ.get("GROQ_API_KEY")
)

google_client = genai.Client(
    api_key=os.environ.get("GOOGLE_API_KEY")
)


def generate_response(model_name, query):

    # Groq models
    if model_name.startswith(("llama-", "openai/")):
        response = groq_client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "user", "content": query}
            ]
        )

        generated_text = response.choices[0].message.content

    # Gemini models
    elif model_name.startswith("gemini-"):
        response = google_client.models.generate_content(
            model=model_name,
            contents=query
        )

        generated_text = response.text

    else:
        raise ValueError(f"Unsupported model: {model_name}")

    return {
        "model_name": model_name,
        "response": generated_text
    }