import datetime
import threading
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import patch

from django.db import connections
from django.test import TestCase, override_settings
from django.urls import reverse
from django.utils import timezone
from groq import APITimeoutError
from rest_framework import status
from rest_framework.test import APIClient, APITestCase, APITransactionTestCase

from .models import Tenant, UsageRecord, UsageReservation
from .pricing import (
    PricingConfigurationError,
    calculate_token_cost,
    estimate_request_cost,
    get_model_pricing,
)
from .providers import gemini_provider, groq_provider
from .services import generate_api_key, get_month_window, record_usage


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
        self.assertEqual(response.data["provider"], "google")
        self.assertEqual(response.data["response"], "Gemini answer")
        record = UsageRecord.objects.get()
        self.assertEqual(record.provider, "google")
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
        self.assertEqual(record.total_cost, Decimal("0.00000000"))
        self.assertEqual(record.cost_source, UsageRecord.CostSource.ESTIMATED_MISSING_USAGE)
        self.assertIsNone(record.actual_provider_cost)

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
        self.assertEqual(record.cost_source, UsageRecord.CostSource.ESTIMATED_MISSING_USAGE)
        self.assertEqual(record.input_cost, Decimal("0.00000180"))
        self.assertEqual(record.output_cost, Decimal("0.00000000"))
        self.assertEqual(record.total_cost, Decimal("0.00000180"))

    def test_groq_and_gemini_requests_persist_calculated_costs(self):
        with patch.object(
            groq_provider.client.chat.completions,
            "create",
            return_value=_make_groq_response(prompt=1000, completion=500, total=1500),
        ):
            response = self.client.post(
                self.url,
                data=self.valid_payload,
                format="json",
                headers={"X-API-KEY": self.raw_key},
            )
        self.assertEqual(response.status_code, status.HTTP_200_OK)

        with patch.object(
            gemini_provider.client.models,
            "generate_content",
            return_value=_make_gemini_response(prompt=2000, completion=1000, total=3000),
        ):
            response = self.client.post(
                self.url,
                data={"model_name": "gemini-3.5-flash-lite", "query": "Hi"},
                format="json",
                headers={"X-API-KEY": self.raw_key},
            )
        self.assertEqual(response.status_code, status.HTTP_200_OK)

        groq_record = UsageRecord.objects.get(provider="groq")
        # 1000 * 0.15 / 1e6 = 0.00015000; 500 * 0.60 / 1e6 = 0.00030000
        self.assertEqual(groq_record.input_cost, Decimal("0.00015000"))
        self.assertEqual(groq_record.output_cost, Decimal("0.00030000"))
        self.assertEqual(groq_record.total_cost, Decimal("0.00045000"))
        self.assertEqual(groq_record.cost_source, UsageRecord.CostSource.ESTIMATED)
        self.assertEqual(groq_record.effective_cost, Decimal("0.00045000"))

        gemini_record = UsageRecord.objects.get(provider="google")
        # 2000 * 0.10 / 1e6 = 0.00020000; 1000 * 0.40 / 1e6 = 0.00040000
        self.assertEqual(gemini_record.input_cost, Decimal("0.00020000"))
        self.assertEqual(gemini_record.output_cost, Decimal("0.00040000"))
        self.assertEqual(gemini_record.total_cost, Decimal("0.00060000"))
        self.assertEqual(gemini_record.cost_source, UsageRecord.CostSource.ESTIMATED)

    @override_settings(MODEL_PRICING={})
    def test_missing_pricing_config_blocks_provider_call(self):
        with patch.object(
            groq_provider.client.chat.completions,
            "create",
        ) as mock_create:
            response = self.client.post(
                self.url,
                data=self.valid_payload,
                format="json",
                headers={"X-API-KEY": self.raw_key},
            )

        mock_create.assert_not_called()
        self.assertEqual(response.status_code, status.HTTP_500_INTERNAL_SERVER_ERROR)
        self.assertEqual(UsageRecord.objects.count(), 0)


class CostCalculationTests(TestCase):
    def test_calculate_token_cost_for_supported_models(self):
        groq_cost = calculate_token_cost("openai/gpt-oss-120b", 100_000, 50_000)
        self.assertEqual(groq_cost.input_cost, Decimal("0.01500000"))
        self.assertEqual(groq_cost.output_cost, Decimal("0.03000000"))
        self.assertEqual(groq_cost.total_cost, Decimal("0.04500000"))
        self.assertEqual(groq_cost.cost_source, "estimated")
        self.assertIsNone(groq_cost.actual_provider_cost)
        self.assertTrue(groq_cost.has_complete_usage)

        gemini_cost = calculate_token_cost("gemini-3.5-flash-lite", 250_000, 100_000)
        self.assertEqual(gemini_cost.input_cost, Decimal("0.02500000"))
        self.assertEqual(gemini_cost.output_cost, Decimal("0.04000000"))
        self.assertEqual(gemini_cost.total_cost, Decimal("0.06500000"))

    @override_settings(
        MODEL_PRICING={
            "openai/gpt-oss-120b": {
                "input_per_million": Decimal("0.33"),
                "output_per_million": Decimal("0.77"),
            }
        }
    )
    def test_decimal_rounding_and_configurable_pricing(self):
        # 1 token at 0.33 / 1e6 = 0.00000033
        # 15 tokens at 0.33 / 1e6 = 0.00000495
        # 1 token at 0.77 / 1e6 = 0.00000077
        # 1 * (1/3) style fractional rounding check:
        # 17 * 0.33 / 1e6 = 0.00000561; test half-up at 9th decimal:
        # with rate 0.15 / 1e6 -> 1 token = 0.00000015 (exact)
        # with rate 0.015 / 1e6 -> 1 token = 0.000000015 -> rounds HALF_UP to 0.00000002
        breakdown = calculate_token_cost("openai/gpt-oss-120b", 15, 7)
        self.assertIsInstance(breakdown.input_cost, Decimal)
        self.assertIsInstance(breakdown.output_cost, Decimal)
        self.assertIsInstance(breakdown.total_cost, Decimal)
        self.assertEqual(breakdown.input_cost, Decimal("0.00000495"))
        self.assertEqual(breakdown.output_cost, Decimal("0.00000539"))
        self.assertEqual(breakdown.total_cost, Decimal("0.00001034"))

    @override_settings(
        MODEL_PRICING={
            "openai/gpt-oss-120b": {
                "input_per_million": Decimal("0.015"),
                "output_per_million": Decimal("0.025"),
            }
        }
    )
    def test_rounding_half_up_to_8_decimal_places(self):
        # 1 * 0.015 / 1e6 = 0.000000015 -> 0.00000002
        # 1 * 0.025 / 1e6 = 0.000000025 -> 0.00000003
        breakdown = calculate_token_cost("openai/gpt-oss-120b", 1, 1)
        self.assertEqual(breakdown.input_cost, Decimal("0.00000002"))
        self.assertEqual(breakdown.output_cost, Decimal("0.00000003"))
        self.assertEqual(breakdown.total_cost, Decimal("0.00000005"))

    def test_missing_usage_metadata_marks_estimated_missing_usage(self):
        breakdown = calculate_token_cost("openai/gpt-oss-120b", None, None)
        self.assertEqual(breakdown.input_cost, Decimal("0.00000000"))
        self.assertEqual(breakdown.output_cost, Decimal("0.00000000"))
        self.assertEqual(breakdown.total_cost, Decimal("0.00000000"))
        self.assertEqual(breakdown.cost_source, "estimated_missing_usage")
        self.assertFalse(breakdown.has_complete_usage)

    def test_actual_provider_cost_distinguished_from_estimated_cost(self):
        breakdown = calculate_token_cost(
            "openai/gpt-oss-120b",
            1000,
            500,
            actual_provider_cost=Decimal("0.00050000"),
        )
        self.assertEqual(breakdown.total_cost, Decimal("0.00045000"))
        self.assertEqual(breakdown.actual_provider_cost, Decimal("0.00050000"))
        self.assertEqual(breakdown.cost_source, "provider_billed")

    def test_unsupported_or_invalid_pricing_configurations_raise(self):
        with self.assertRaises(PricingConfigurationError):
            get_model_pricing("nonexistent-model")

        with override_settings(
            MODEL_PRICING={
                "openai/gpt-oss-120b": {
                    "input_per_million": 0.15,  # float disallowed
                    "output_per_million": Decimal("0.60"),
                }
            }
        ):
            with self.assertRaises(PricingConfigurationError):
                get_model_pricing("openai/gpt-oss-120b")

        with override_settings(
            MODEL_PRICING={
                "openai/gpt-oss-120b": {
                    "input_per_million": Decimal("-0.10"),
                    "output_per_million": Decimal("0.60"),
                }
            }
        ):
            with self.assertRaises(PricingConfigurationError):
                get_model_pricing("openai/gpt-oss-120b")

        with override_settings(
            MODEL_PRICING={
                "openai/gpt-oss-120b": {
                    "input_per_million": Decimal("0.10"),
                }
            }
        ):
            with self.assertRaises(PricingConfigurationError):
                get_model_pricing("openai/gpt-oss-120b")


class UsageLimitTests(APITestCase):
    def setUp(self):
        self.url = reverse("service_request")
        self.tenant_a = Tenant.objects.create(
            name="Limited Tenant",
            is_active=True,
            token_limit=100,
        )
        self.raw_key_a, self.api_key_a = generate_api_key(self.tenant_a, "key-a")

        self.tenant_b = Tenant.objects.create(
            name="Generous Tenant",
            is_active=True,
            token_limit=1000,
        )
        self.raw_key_b, self.api_key_b = generate_api_key(self.tenant_b, "key-b")

    def test_normal_usage_allowed_within_limit_and_rejected_once_reached(self):
        with patch.object(
            groq_provider.client.chat.completions,
            "create",
            return_value=_make_groq_response(prompt=40, completion=60, total=100),
        ) as mock_create:
            first = self.client.post(
                self.url,
                data={"model_name": "openai/gpt-oss-120b", "query": "Hi"},
                format="json",
                headers={"X-API-KEY": self.raw_key_a},
            )
            second = self.client.post(
                self.url,
                data={"model_name": "openai/gpt-oss-120b", "query": "Hi"},
                format="json",
                headers={"X-API-KEY": self.raw_key_a},
            )

        self.assertEqual(first.status_code, status.HTTP_200_OK)
        self.assertEqual(second.status_code, status.HTTP_403_FORBIDDEN)
        self.assertEqual(second.data["code"], "usage_limit_exceeded")
        self.assertEqual(second.data["token_limit"], 100)
        self.assertEqual(second.data["tokens_used"], 100)
        # Provider must only be called once; rejected request never calls provider.
        self.assertEqual(mock_create.call_count, 1)

    def test_boundary_conditions_zero_limit_and_exact_remaining_capacity(self):
        zero_tenant = Tenant.objects.create(name="Zero Limit", is_active=True, token_limit=0)
        zero_key, _ = generate_api_key(zero_tenant, "zero")

        with patch.object(
            groq_provider.client.chat.completions,
            "create",
            return_value=_make_groq_response(prompt=1, completion=0, total=1),
        ) as mock_create:
            zero_resp = self.client.post(
                self.url,
                data={"model_name": "openai/gpt-oss-120b", "query": "Hi"},
                format="json",
                headers={"X-API-KEY": zero_key},
            )
        self.assertEqual(zero_resp.status_code, status.HTTP_403_FORBIDDEN)
        mock_create.assert_not_called()

        # Pre-seed 99 tokens used out of 100 limit
        UsageRecord.objects.create(
            tenant=self.tenant_a,
            api_key=self.api_key_a,
            key_name="key-a",
            model_name="openai/gpt-oss-120b",
            provider="groq",
            prompt_tokens=50,
            completion_tokens=49,
            total_tokens=99,
        )

        # Prompt estimating 3 tokens exceeds 100 limit (99 + 3 > 100)
        with patch.object(
            groq_provider.client.chat.completions,
            "create",
        ) as mock_create:
            over_resp = self.client.post(
                self.url,
                data={"model_name": "openai/gpt-oss-120b", "query": "Hello world!"},
                format="json",
                headers={"X-API-KEY": self.raw_key_a},
            )
        self.assertEqual(over_resp.status_code, status.HTTP_403_FORBIDDEN)
        mock_create.assert_not_called()

        # Prompt estimating 1 token ("Hi") fits exact remaining capacity (99 + 1 == 100)
        with patch.object(
            groq_provider.client.chat.completions,
            "create",
            return_value=_make_groq_response(prompt=1, completion=0, total=1),
        ) as mock_create:
            exact_resp = self.client.post(
                self.url,
                data={"model_name": "openai/gpt-oss-120b", "query": "Hi"},
                format="json",
                headers={"X-API-KEY": self.raw_key_a},
            )
        self.assertEqual(exact_resp.status_code, status.HTTP_200_OK)
        mock_create.assert_called_once()

    def test_tenant_isolation_and_ignores_client_supplied_tenant_id(self):
        # Exhaust tenant A
        UsageRecord.objects.create(
            tenant=self.tenant_a,
            api_key=self.api_key_a,
            key_name="key-a",
            model_name="openai/gpt-oss-120b",
            provider="groq",
            total_tokens=100,
        )

        with patch.object(
            groq_provider.client.chat.completions,
            "create",
            return_value=_make_groq_response(prompt=10, completion=10, total=20),
        ):
            # Tenant A tries spoofing tenant_b's ID in payload -> still rejected as tenant A
            spoof_resp = self.client.post(
                self.url,
                data={
                    "model_name": "openai/gpt-oss-120b",
                    "query": "Hi",
                    "tenant_id": self.tenant_b.id,
                    "tenant": self.tenant_b.id,
                },
                format="json",
                headers={"X-API-KEY": self.raw_key_a},
            )
            # Tenant B remains unaffected
            b_resp = self.client.post(
                self.url,
                data={"model_name": "openai/gpt-oss-120b", "query": "Hi"},
                format="json",
                headers={"X-API-KEY": self.raw_key_b},
            )

        self.assertEqual(spoof_resp.status_code, status.HTTP_403_FORBIDDEN)
        self.assertEqual(b_resp.status_code, status.HTTP_200_OK)
        self.assertEqual(UsageRecord.objects.filter(tenant=self.tenant_b).count(), 1)

    def test_provider_failure_releases_token_reservation(self):
        UsageRecord.objects.create(
            tenant=self.tenant_a,
            api_key=self.api_key_a,
            key_name="key-a",
            model_name="openai/gpt-oss-120b",
            provider="groq",
            total_tokens=95,
        )

        with patch.object(
            groq_provider.client.chat.completions,
            "create",
            side_effect=RuntimeError("Upstream outage"),
        ):
            failed = self.client.post(
                self.url,
                data={"model_name": "openai/gpt-oss-120b", "query": "x" * 20},
                format="json",
                headers={"X-API-KEY": self.raw_key_a},
            )
        self.assertEqual(failed.status_code, status.HTTP_502_BAD_GATEWAY)
        self.assertEqual(
            UsageReservation.objects.filter(
                tenant=self.tenant_a,
                status=UsageReservation.Status.ACTIVE,
            ).count(),
            0,
        )
        self.assertEqual(
            UsageReservation.objects.filter(
                tenant=self.tenant_a,
                status=UsageReservation.Status.RELEASED,
            ).count(),
            1,
        )

        # Capacity is freed and subsequent request succeeds
        with patch.object(
            groq_provider.client.chat.completions,
            "create",
            return_value=_make_groq_response(prompt=5, completion=0, total=5),
        ):
            retried = self.client.post(
                self.url,
                data={"model_name": "openai/gpt-oss-120b", "query": "x" * 20},
                format="json",
                headers={"X-API-KEY": self.raw_key_a},
            )
        self.assertEqual(retried.status_code, status.HTTP_200_OK)


class ConcurrentUsageLimitTests(APITransactionTestCase):
    def setUp(self):
        self.url = reverse("service_request")
        self.tenant = Tenant.objects.create(
            name="Concurrent Limit Tenant",
            is_active=True,
            token_limit=10,
        )
        self.raw_key, _ = generate_api_key(self.tenant, "concurrent-key")

    def test_concurrent_requests_cannot_oversubscribe_token_limit(self):
        # 24 chars -> 6 estimated prompt tokens. Only 1 request fits in token_limit=10 (6+6=12 > 10).
        query = "x" * 24
        barrier = threading.Barrier(2)
        provider_entered = threading.Event()
        release_provider = threading.Event()

        def slow_create(*args, **kwargs):
            provider_entered.set()
            release_provider.wait(timeout=5)
            return _make_groq_response(prompt=6, completion=4, total=10)

        def send_request():
            try:
                client = APIClient()
                barrier.wait(timeout=5)
                return client.post(
                    self.url,
                    data={"model_name": "openai/gpt-oss-120b", "query": query},
                    format="json",
                    headers={"X-API-KEY": self.raw_key},
                ).status_code
            finally:
                connections.close_all()

        with patch.object(
            groq_provider.client.chat.completions,
            "create",
            side_effect=slow_create,
        ):
            with ThreadPoolExecutor(max_workers=2) as pool:
                fut1 = pool.submit(send_request)
                fut2 = pool.submit(send_request)
                # Ensure the winning thread enters provider and second thread hits DB lock/check
                self.assertTrue(provider_entered.wait(timeout=5))
                release_provider.set()
                statuses = sorted([fut1.result(timeout=5), fut2.result(timeout=5)])

        self.assertEqual(statuses, [status.HTTP_200_OK, status.HTTP_403_FORBIDDEN])
        self.assertEqual(UsageRecord.objects.filter(tenant=self.tenant).count(), 1)


class MonthlyBudgetTests(APITestCase):
    def setUp(self):
        self.url = reverse("service_request")
        # For openai/gpt-oss-120b with default 512 completion tokens & "Hi" (1 prompt token):
        # estimated_cost = (1 * 0.15 + 512 * 0.60) / 1e6 = 0.00030735
        self.tenant_a = Tenant.objects.create(
            name="Budget Tenant A",
            is_active=True,
            monthly_budget=Decimal("0.00050000"),
        )
        self.raw_key_a, self.api_key_a = generate_api_key(self.tenant_a, "budget-a")

        self.tenant_b = Tenant.objects.create(
            name="Budget Tenant B",
            is_active=True,
            monthly_budget=Decimal("0.01000000"),
        )
        self.raw_key_b, self.api_key_b = generate_api_key(self.tenant_b, "budget-b")

    def test_reservation_reconciliation_and_budget_exhaustion(self):
        # Request 1 reserves ~0.00030735, actual usage is 100 prompt + 500 completion = 0.00031500
        # Wait: let's return smaller actual usage (10 prompt + 10 completion = 0.00000750)
        # so reconciliation frees unused reservation, allowing a second request!
        seen_active_reservations = []

        def inspect_reservation_during_call(*args, **kwargs):
            active = UsageReservation.objects.filter(
                tenant=self.tenant_a,
                status=UsageReservation.Status.ACTIVE,
            ).first()
            seen_active_reservations.append(active.reserved_cost if active else None)
            return _make_groq_response(prompt=10, completion=10, total=20)

        with patch.object(
            groq_provider.client.chat.completions,
            "create",
            side_effect=inspect_reservation_during_call,
        ):
            first = self.client.post(
                self.url,
                data={"model_name": "openai/gpt-oss-120b", "query": "Hi"},
                format="json",
                headers={"X-API-KEY": self.raw_key_a},
            )

        self.assertEqual(first.status_code, status.HTTP_200_OK)
        expected_estimate = estimate_request_cost("openai/gpt-oss-120b", "Hi")
        self.assertEqual(seen_active_reservations, [expected_estimate])

        resv = UsageReservation.objects.get(tenant=self.tenant_a)
        self.assertEqual(resv.status, UsageReservation.Status.COMMITTED)
        self.assertEqual(resv.reserved_cost, expected_estimate)
        self.assertEqual(resv.reconciled_cost, Decimal("0.00000750"))

        # Remaining budget is 0.00050000 - 0.00000750 = 0.00049250 (> 0.00030735),
        # so a second request succeeds and spends 0.00030000 (total 0.00030750).
        with patch.object(
            groq_provider.client.chat.completions,
            "create",
            return_value=_make_groq_response(prompt=0, completion=500, total=500),
        ):
            second = self.client.post(
                self.url,
                data={"model_name": "openai/gpt-oss-120b", "query": "Hi"},
                format="json",
                headers={"X-API-KEY": self.raw_key_a},
            )
        self.assertEqual(second.status_code, status.HTTP_200_OK)

        # Remaining budget is now 0.00019250 (< 0.00030735 estimated cost) -> rejected before provider call!
        with patch.object(
            groq_provider.client.chat.completions,
            "create",
        ) as mock_create:
            third = self.client.post(
                self.url,
                data={"model_name": "openai/gpt-oss-120b", "query": "Hi"},
                format="json",
                headers={"X-API-KEY": self.raw_key_a},
            )
        self.assertEqual(third.status_code, status.HTTP_403_FORBIDDEN)
        self.assertEqual(third.data["code"], "monthly_budget_exceeded")
        mock_create.assert_not_called()

    def test_failed_provider_call_releases_budget_reservation(self):
        with patch.object(
            groq_provider.client.chat.completions,
            "create",
            side_effect=APITimeoutError(request=None),
        ):
            failed = self.client.post(
                self.url,
                data={"model_name": "openai/gpt-oss-120b", "query": "Hi"},
                format="json",
                headers={"X-API-KEY": self.raw_key_a},
            )

        self.assertEqual(failed.status_code, status.HTTP_504_GATEWAY_TIMEOUT)
        resv = UsageReservation.objects.get(tenant=self.tenant_a)
        self.assertEqual(resv.status, UsageReservation.Status.RELEASED)
        self.assertIsNone(resv.reconciled_cost)
        self.assertEqual(UsageRecord.objects.filter(tenant=self.tenant_a).count(), 0)

        # Released budget is available for subsequent request
        with patch.object(
            groq_provider.client.chat.completions,
            "create",
            return_value=_make_groq_response(prompt=10, completion=10, total=20),
        ):
            retried = self.client.post(
                self.url,
                data={"model_name": "openai/gpt-oss-120b", "query": "Hi"},
                format="json",
                headers={"X-API-KEY": self.raw_key_a},
            )
        self.assertEqual(retried.status_code, status.HTTP_200_OK)

    def test_month_transition_resets_logically_without_deleting_history(self):
        # Create a usage record in the previous calendar month that exceeds monthly_budget
        current_month_start, _ = get_month_window()
        prev_month_dt = current_month_start - datetime.timedelta(seconds=1)

        old_record = UsageRecord.objects.create(
            tenant=self.tenant_a,
            api_key=self.api_key_a,
            key_name="budget-a",
            model_name="openai/gpt-oss-120b",
            provider="groq",
            total_cost=Decimal("5.00000000"),
        )
        UsageRecord.objects.filter(pk=old_record.pk).update(created_at=prev_month_dt)

        with patch.object(
            groq_provider.client.chat.completions,
            "create",
            return_value=_make_groq_response(prompt=10, completion=10, total=20),
        ):
            resp = self.client.post(
                self.url,
                data={"model_name": "openai/gpt-oss-120b", "query": "Hi"},
                format="json",
                headers={"X-API-KEY": self.raw_key_a},
            )

        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        # Historical record is preserved, new record added
        self.assertTrue(UsageRecord.objects.filter(pk=old_record.pk).exists())
        self.assertEqual(UsageRecord.objects.filter(tenant=self.tenant_a).count(), 2)

    def test_timezone_and_year_boundary_month_window(self):
        # 2026-12-31 20:00:00 UTC is still Dec 2026 in UTC,
        # but is already 2027-01-01 01:30:00 in Asia/Kolkata (+05:30).
        boundary_utc = datetime.datetime(2026, 12, 31, 20, 0, 0, tzinfo=datetime.timezone.utc)

        with override_settings(TIME_ZONE="UTC"):
            timezone.deactivate()
            start_utc, end_utc = get_month_window(boundary_utc)
            self.assertEqual(start_utc.year, 2026)
            self.assertEqual(start_utc.month, 12)
            self.assertEqual(end_utc.year, 2027)
            self.assertEqual(end_utc.month, 1)

        with override_settings(TIME_ZONE="Asia/Kolkata"):
            timezone.deactivate()
            start_ist, end_ist = get_month_window(boundary_utc)
            self.assertEqual(start_ist.year, 2027)
            self.assertEqual(start_ist.month, 1)
            self.assertEqual(end_ist.year, 2027)
            self.assertEqual(end_ist.month, 2)

            # A record at 2026-12-31 19:00:00 UTC (2027-01-01 00:30:00 IST) counts in Jan 2027 IST
            rec = UsageRecord.objects.create(
                tenant=self.tenant_a,
                api_key=self.api_key_a,
                key_name="budget-a",
                model_name="openai/gpt-oss-120b",
                provider="groq",
                total_cost=Decimal("0.00050000"),
            )
            UsageRecord.objects.filter(pk=rec.pk).update(created_at=boundary_utc)

            with patch("tenants.services.timezone.now", return_value=boundary_utc):
                with patch.object(
                    groq_provider.client.chat.completions,
                    "create",
                ) as mock_create:
                    resp = self.client.post(
                        self.url,
                        data={"model_name": "openai/gpt-oss-120b", "query": "Hi"},
                        format="json",
                        headers={"X-API-KEY": self.raw_key_a},
                    )
            self.assertEqual(resp.status_code, status.HTTP_403_FORBIDDEN)
            mock_create.assert_not_called()

    def test_budget_tenant_isolation(self):
        # Exhaust tenant A's budget
        UsageRecord.objects.create(
            tenant=self.tenant_a,
            api_key=self.api_key_a,
            key_name="budget-a",
            model_name="openai/gpt-oss-120b",
            provider="groq",
            total_cost=Decimal("0.00050000"),
        )

        with patch.object(
            groq_provider.client.chat.completions,
            "create",
            return_value=_make_groq_response(prompt=10, completion=10, total=20),
        ):
            a_resp = self.client.post(
                self.url,
                data={"model_name": "openai/gpt-oss-120b", "query": "Hi"},
                format="json",
                headers={"X-API-KEY": self.raw_key_a},
            )
            b_resp = self.client.post(
                self.url,
                data={"model_name": "openai/gpt-oss-120b", "query": "Hi"},
                format="json",
                headers={"X-API-KEY": self.raw_key_b},
            )

        self.assertEqual(a_resp.status_code, status.HTTP_403_FORBIDDEN)
        self.assertEqual(b_resp.status_code, status.HTTP_200_OK)


class ConcurrentMonthlyBudgetTests(APITransactionTestCase):
    def setUp(self):
        self.url = reverse("service_request")
        # Budget 0.00040000 allows ONE reservation (~0.00030735) and rejects a concurrent second!
        self.tenant = Tenant.objects.create(
            name="Concurrent Budget Tenant",
            is_active=True,
            monthly_budget=Decimal("0.00040000"),
        )
        self.raw_key, _ = generate_api_key(self.tenant, "concurrent-budget-key")

    def test_concurrent_requests_cannot_overspend_monthly_budget(self):
        barrier = threading.Barrier(2)
        provider_entered = threading.Event()
        release_provider = threading.Event()

        def slow_create(*args, **kwargs):
            provider_entered.set()
            release_provider.wait(timeout=5)
            return _make_groq_response(prompt=100, completion=500, total=600)

        def send_request():
            try:
                client = APIClient()
                barrier.wait(timeout=5)
                return client.post(
                    self.url,
                    data={"model_name": "openai/gpt-oss-120b", "query": "Hi"},
                    format="json",
                    headers={"X-API-KEY": self.raw_key},
                ).status_code
            finally:
                connections.close_all()

        with patch.object(
            groq_provider.client.chat.completions,
            "create",
            side_effect=slow_create,
        ):
            with ThreadPoolExecutor(max_workers=2) as pool:
                fut1 = pool.submit(send_request)
                fut2 = pool.submit(send_request)
                self.assertTrue(provider_entered.wait(timeout=5))
                release_provider.set()
                statuses = sorted([fut1.result(timeout=5), fut2.result(timeout=5)])

        self.assertEqual(statuses, [status.HTTP_200_OK, status.HTTP_403_FORBIDDEN])
        self.assertEqual(UsageRecord.objects.filter(tenant=self.tenant).count(), 1)
        resvs = UsageReservation.objects.filter(tenant=self.tenant)
        self.assertEqual(resvs.count(), 1)
        self.assertEqual(resvs.first().status, UsageReservation.Status.COMMITTED)
