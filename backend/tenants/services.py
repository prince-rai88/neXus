import secrets
import hashlib
from .models import APIKey


def generate_api_key(tenant, key_name):
    # Generate a secure random API key
    raw_key = secrets.token_hex(32)

    # Hash the raw key
    key_hash = hashlib.sha256(raw_key.encode()).hexdigest()

    # Store only the hash
    api_key = APIKey.objects.create(
        key_hash=key_hash,
        key_name=key_name,
        tenant=tenant
    )

    # Return raw key once, along with the database object
    return raw_key, api_key

from .models import UsageRecord


def record_usage(tenant, api_key, response_data):
    usage = response_data["usage"]

    UsageRecord.objects.create(
        tenant=tenant,
        api_key=api_key,
        key_name=api_key.key_name,
        model_name=response_data["model"],
        provider=response_data["provider"],
        prompt_tokens=usage["prompt_tokens"] or 0,
        completion_tokens=usage["completion_tokens"] or 0,
        total_tokens=usage["total_tokens"] or 0
    )
