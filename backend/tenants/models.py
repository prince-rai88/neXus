from django.db import models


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