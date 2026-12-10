from django.db import models
from django.db.models import Q


class Tenant(models.Model):
    name = models.CharField(max_length=255, unique=True)
    is_active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.name

class APIKey(models.Model):
  
    key_hash = models.CharField(max_length=64, unique=True, editable=False)
    key_name = models.CharField(max_length=255)
    is_active = models.BooleanField(default=True)
    tenant = models.ForeignKey(Tenant, on_delete=models.CASCADE, related_name="api_keys")
    created_at = models.DateTimeField(auto_now_add=True)


    def __str__(self):
        return f"{self.key_name} - {self.tenant.name}"

class UsageRecord(models.Model):
    tenant = models.ForeignKey(
        Tenant,
        on_delete=models.PROTECT,
        related_name="usage_records"
    )

    api_key = models.ForeignKey(
        APIKey,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="usage_records"
    )

    key_name = models.CharField(max_length=255, null=True, blank=True)

    model_name = models.CharField(max_length=255)
    provider = models.CharField(max_length=50)

    prompt_tokens = models.PositiveIntegerField(default=0)
    completion_tokens = models.PositiveIntegerField(default=0)
    total_tokens = models.PositiveIntegerField(default=0)

    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.model_name} - {self.tenant.name}"

