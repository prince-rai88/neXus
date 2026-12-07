
import os
from abc import ABC, abstractmethod

from groq import Groq
from google import genai
from groq import APITimeoutError



# Custom exceptions
class UnsupportedModelError(Exception):
    pass


class ProviderError(Exception):
    pass

class ProviderTimeoutError(Exception):
    pass


# Base provider interface
class BaseProvider(ABC):

    @abstractmethod
    def generate(self, model_name, query):
        pass


# Groq provider
class GroqProvider(BaseProvider):

    def __init__(self):
        self.client = Groq(
            api_key=os.environ.get("GROQ_API_KEY"),
            timeout=15  # Set a timeout for API requests
        )

    def generate(self, model_name, query):
        try:
            response = self.client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "user", "content": query}
                ]
            )

            usage = getattr(response, "usage", None)

            return {
                "response": response.choices[0].message.content,
                "usage": {
                    "prompt_tokens": getattr(usage, "prompt_tokens", None) if usage else None,
                    "completion_tokens": getattr(usage, "completion_tokens", None) if usage else None,
                    "total_tokens": getattr(usage, "total_tokens", None) if usage else None,
                }
            }
        except APITimeoutError as e:
            raise ProviderTimeoutError(f"Groq API timeout: {e}") from e

        except Exception as e:
            raise ProviderError(f"Groq error: {e}") from e


# Gemini provider
class GeminiProvider(BaseProvider):

    def __init__(self):
        self.client = genai.Client(
            api_key=os.environ.get("GOOGLE_API_KEY"),
        )

    def generate(self, model_name, query):
        try:
            response = self.client.models.generate_content(
                model=model_name,
                contents=query
            )

            usage = getattr(response, "usage_metadata", None)

            return {
                "response": response.text,
                "usage": {
                    "prompt_tokens": getattr(usage, "prompt_token_count", None) if usage else None,
                    "completion_tokens": getattr(usage, "candidates_token_count", None) if usage else None,
                    "total_tokens": getattr(usage, "total_token_count", None) if usage else None,
                }
            }

    
        except Exception as e:
            raise ProviderError(f"Gemini error: {e}") from e


# Initialize provider instances
groq_provider = GroqProvider()
gemini_provider = GeminiProvider()


# Model registry
MODEL_REGISTRY = {
    "openai/gpt-oss-120b": {
        "provider": groq_provider,
        "provider_name": "groq"
    },
    "gemini-3.5-flash-lite": {
        "provider": gemini_provider,
        "provider_name": "google"
    }
}


# Provider selection
def get_provider(model_name):

    model_config = MODEL_REGISTRY.get(model_name)

    if model_config is None:
        raise UnsupportedModelError(
            f"Model '{model_name}' is not supported."
        )

    return model_config


# Main generation function
def generate_response(model_name, query):

    model_config = get_provider(model_name)

    result = model_config["provider"].generate(
        model_name,
        query
    )

    return {
        "model": model_name,
        "provider": model_config["provider_name"],
        "response": result["response"],
        "usage": result["usage"]
    }
