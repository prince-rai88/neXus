
import os
from abc import ABC, abstractmethod

from groq import Groq
from google import genai


# Custom exceptions
class UnsupportedModelError(Exception):
    pass


class ProviderError(Exception):
    pass


# Common provider interface
class BaseProvider(ABC):

    @abstractmethod
    def generate(self, model_name, query):
        pass


# Groq implementation
class GroqProvider(BaseProvider):

    def __init__(self):
        self.client = Groq(
            api_key=os.environ.get("GROQ_API_KEY")
        )

    def generate(self, model_name, query):
        try:
            response = self.client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "user", "content": query}
                ]
            )

            return response.choices[0].message.content

        except Exception as e:
            raise ProviderError(f"Groq error: {e}") from e


# Gemini implementation
class GeminiProvider(BaseProvider):

    def __init__(self):
        self.client = genai.Client(
            api_key=os.environ.get("GOOGLE_API_KEY")
        )

    def generate(self, model_name, query):
        try:
            response = self.client.models.generate_content(
                model=model_name,
                contents=query
            )

            return response.text

        except Exception as e:
            raise ProviderError(f"Gemini error: {e}") from e


# Initialize providers once
groq_provider = GroqProvider()
gemini_provider = GeminiProvider()


# Provider selection
def get_provider(model_name):

    if model_name.startswith(("llama-", "openai/")):
        return groq_provider

    elif model_name.startswith("gemini-"):
        return gemini_provider

    raise UnsupportedModelError(
        f"Model '{model_name}' is not supported."
    )


# Main service function
def generate_response(model_name, query):

    provider = get_provider(model_name)

    generated_text = provider.generate(
        model_name,
        query
    )

    return {
        "model_name": model_name,
        "response": generated_text
    }
