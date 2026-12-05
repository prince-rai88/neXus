from django.urls import reverse
from rest_framework import status
from rest_framework.test import APITestCase

from .models import Tenant
from .services import generate_api_key


class ServiceRequestTests(APITestCase):
    def setUp(self):
        self.url = reverse("service_request")
        self.tenant = Tenant.objects.create(name="Acme Corp", is_active=True)
        self.raw_key, self.api_key = generate_api_key(self.tenant, "default-key")
        self.valid_payload = {
            "model_name": "gpt-4",
            "query": "Hello Nexus",
        }

    def test_valid_api_key_and_valid_request_returns_mock_response(self):
        response = self.client.post(
            self.url,
            data=self.valid_payload,
            format="json",
            headers={"X-API-KEY": self.raw_key},
        )

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(
            response.data,
            {
                "model_name": "gpt-4",
                "query": "Hello Nexus",
                "response": "Processed request for model 'gpt-4' with query 'Hello Nexus'",
            },
        )
        self.assertEqual(response.renderer_context["request"].user, self.tenant)
        self.assertEqual(response.renderer_context["request"].auth, self.api_key)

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
        self.assertEqual(
            response.data,
            {"error": "Both 'model_name' and 'query' are required."},
        )

    def test_missing_query_returns_bad_request(self):
        response = self.client.post(
            self.url,
            data={"model_name": "gpt-4"},
            format="json",
            headers={"X-API-KEY": self.raw_key},
        )

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertEqual(
            response.data,
            {"error": "Both 'model_name' and 'query' are required."},
        )
