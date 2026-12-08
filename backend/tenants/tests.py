from types import SimpleNamespace
from unittest.mock import patch

from django.urls import reverse
from groq import APITimeoutError
from rest_framework import status
from rest_framework.test import APITestCase

from .models import Tenant, UsageRecord
from .providers import gemini_provider, groq_provider
from .services import generate_api_key, record_usage


def _make_groq_response(text="Hello from Groq", prompt=10, completion=20, total=30):
    usage = (
        None
        if (prompt is None and completion is None and total is None)
        else SimpleNamespace(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=total,
        )
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=usage,
    )


def _make_gemini_response(text="Hello from Gemini", prompt=8, completion=12, total=20):
    usage_metadata = (
        None
        if (prompt is None and completion is None and total is None)
        else SimpleNamespace(
            prompt_token_count=prompt,
            candidates_token_count=completion,
            total_token_count=total,
        )
    )
    return SimpleNamespace(text=text, usage_metadata=usage_metadata)


class ServiceRequestTests(APITestCase):
    def setUp(self):
        self.url = reverse("service_request")
        self.tenant = Tenant.objects.create(name="Acme Corp", is_active=True)
        self.raw_key, self.api_key = generate_api_key(self.tenant, "default-key")
        self.valid_payload = {
            "model_name": "openai/gpt-oss-120b",
            "query": "Hello Nexus",
        }

    def test_valid_groq_request_persists_usage_and_returns_response(self):
        mock_sdk_response = _make_groq_response(
            text="Groq answer",
            prompt=10,
            completion=20,
            total=30,
        )
        with patch.object(
            groq_provider.client.chat.completions,
            "create",
            return_value=mock_sdk_response,
        ) as mock_create:
            response = self.client.post(
                self.url,
                data=self.valid_payload,
                format="json",
                headers={"X-API-KEY": self.raw_key},
            )

        mock_create.assert_called_once()
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(
            response.data,
            {
                "model": "openai/gpt-oss-120b",
                "provider": "groq",
                "response": "Groq answer",
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 20,
                    "total_tokens": 30,
                },
            },
        )
        self.assertEqual(response.renderer_context["request"].user, self.tenant)
        self.assertEqual(response.renderer_context["request"].auth, self.api_key)

        record = UsageRecord.objects.get()
        self.assertEqual(record.tenant, self.tenant)
        self.assertEqual(record.api_key, self.api_key)
        self.assertEqual(record.key_name, "default-key")
        self.assertEqual(record.model_name, "openai/gpt-oss-120b")
        self.assertEqual(record.provider, "groq")
        self.assertEqual(record.prompt_tokens, 10)
        self.assertEqual(record.completion_tokens, 20)
        self.assertEqual(record.total_tokens, 30)

    def test_valid_gemini_request_persists_usage_and_returns_response(self):
        mock_sdk_response = _make_gemini_response(
            text="Gemini answer",
            prompt=15,
            completion=25,
            total=40,
        )
        with patch.object(
            gemini_provider.client.models,
            "generate_content",
            return_value=mock_sdk_response,
        ) as mock_generate:
            response = self.client.post(
                self.url,
                data={"model_name": "gemini-3.5-flash-lite", "query": "Hi Gemini"},
                format="json",
                headers={"X-API-KEY": self.raw_key},
            )

        mock_generate.assert_called_once()
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data["model"], "gemini-3.5-flash-lite")
        self.assertEqual(response.data["provider"], "google")
        self.assertEqual(response.data["response"], "Gemini answer")
        self.assertEqual(
            response.data["usage"],
            {
                "prompt_tokens": 15,
                "completion_tokens": 25,
                "total_tokens": 40,
            },
        )

        record = UsageRecord.objects.get()
        self.assertEqual(record.tenant, self.tenant)
        self.assertEqual(record.api_key, self.api_key)
        self.assertEqual(record.key_name, "default-key")
        self.assertEqual(record.model_name, "gemini-3.5-flash-lite")
        self.assertEqual(record.provider, "google")
        self.assertEqual(record.prompt_tokens, 15)
        self.assertEqual(record.completion_tokens, 25)
        self.assertEqual(record.total_tokens, 40)

    def test_missing_api_key_is_rejected(self):
        response = self.client.post(
            self.url,
            data=self.valid_payload,
            format="json",
        )

        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)

    def test_invalid_api_key_is_rejected(self):
        response = self.client.post(
            self.url,
            data=self.valid_payload,
            format="json",
            headers={"X-API-KEY": "invalid-api-key"},
        )

        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)

    def test_inactive_api_key_is_rejected(self):
        self.api_key.is_active = False
        self.api_key.save()

        response = self.client.post(
            self.url,
            data=self.valid_payload,
            format="json",
            headers={"X-API-KEY": self.raw_key},
        )

        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)

    def test_inactive_tenant_is_rejected(self):
        self.tenant.is_active = False
        self.tenant.save()

        response = self.client.post(
            self.url,
            data=self.valid_payload,
            format="json",
            headers={"X-API-KEY": self.raw_key},
        )

        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)

    def test_missing_model_name_returns_bad_request(self):
        response = self.client.post(
            self.url,
            data={"query": "Hello Nexus"},
            format="json",
            headers={"X-API-KEY": self.raw_key},
        )

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertEqual(response.data, {"error": "model_name is required"})

    def test_missing_query_returns_bad_request(self):
        response = self.client.post(
            self.url,
            data={"model_name": "openai/gpt-oss-120b"},
            format="json",
            headers={"X-API-KEY": self.raw_key},
        )

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertEqual(response.data, {"error": "query is required"})

    def test_unsupported_model_returns_bad_request_without_usage_record(self):
        response = self.client.post(
            self.url,
            data={"model_name": "unsupported-model", "query": "Hello"},
            format="json",
            headers={"X-API-KEY": self.raw_key},
        )

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertEqual(
            response.data,
            {"error": "Model 'unsupported-model' is not supported."},
        )
        self.assertEqual(UsageRecord.objects.count(), 0)

    def test_provider_timeout_returns_504_without_usage_record(self):
        with patch.object(
            groq_provider.client.chat.completions,
            "create",
            side_effect=APITimeoutError(request=None),
        ):
            response = self.client.post(
                self.url,
                data=self.valid_payload,
                format="json",
                headers={"X-API-KEY": self.raw_key},
            )

        self.assertEqual(response.status_code, status.HTTP_504_GATEWAY_TIMEOUT)
        self.assertEqual(UsageRecord.objects.count(), 0)

    def test_provider_error_returns_502_without_usage_record(self):
        with patch.object(
            gemini_provider.client.models,
            "generate_content",
            side_effect=RuntimeError("Upstream failure"),
        ):
            response = self.client.post(
                self.url,
                data={"model_name": "gemini-3.5-flash-lite", "query": "Hello"},
                format="json",
                headers={"X-API-KEY": self.raw_key},
            )

        self.assertEqual(response.status_code, status.HTTP_502_BAD_GATEWAY)
        self.assertEqual(UsageRecord.objects.count(), 0)

    def test_missing_usage_metadata_handled_safely(self):
        mock_sdk_response = _make_gemini_response(
            text="No usage returned",
            prompt=None,
            completion=None,
            total=None,
        )
        with patch.object(
            gemini_provider.client.models,
            "generate_content",
            return_value=mock_sdk_response,
        ):
            response = self.client.post(
                self.url,
                data={"model_name": "gemini-3.5-flash-lite", "query": "Hello"},
                format="json",
                headers={"X-API-KEY": self.raw_key},
            )

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        record = UsageRecord.objects.get()
        self.assertEqual(record.prompt_tokens, 0)
        self.assertEqual(record.completion_tokens, 0)
        self.assertEqual(record.total_tokens, 0)

    def test_record_usage_handles_none_api_key_and_partial_tokens(self):
        record = record_usage(
            tenant=self.tenant,
            api_key=None,
            response_data={
                "model": "openai/gpt-oss-120b",
                "provider": "groq",
                "usage": {
                    "prompt_tokens": 12,
                    "completion_tokens": None,
                    "total_tokens": None,
                },
            },
        )

        self.assertIsNone(record.api_key)
        self.assertIsNone(record.key_name)
        self.assertEqual(record.prompt_tokens, 12)
        self.assertEqual(record.completion_tokens, 0)
        self.assertEqual(record.total_tokens, 12)
