import hashlib
from .models import APIKey
from rest_framework.authentication import BaseAuthentication
from rest_framework.exceptions import AuthenticationFailed


class TenantAPIKeyAuthentication(BaseAuthentication):
    def authenticate(self, request):
        api_key = request.headers.get("X-API-KEY")

        if not api_key:
            return None

        key_hash = hashlib.sha256(api_key.encode()).hexdigest()

        try:
            api_key_obj = APIKey.objects.get(
                key_hash=key_hash,
                is_active=True
            )
        except APIKey.DoesNotExist:
            raise AuthenticationFailed("Invalid API key.")

        tenant = api_key_obj.tenant

        if not tenant.is_active:
            raise AuthenticationFailed("Tenant is inactive.")

        return (tenant, api_key_obj)
    
    def  authenticate_header(self, request):
        return 'X-API-KEY'

    