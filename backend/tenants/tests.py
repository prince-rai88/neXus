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
