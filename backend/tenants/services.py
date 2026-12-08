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
    usage = response_data.get("usage") or {}
    raw_prompt = usage.get("prompt_tokens")
    raw_completion = usage.get("completion_tokens")
    raw_total = usage.get("total_tokens")

    prompt_tokens = raw_prompt if raw_prompt is not None else 0
    completion_tokens = raw_completion if raw_completion is not None else 0
    total_tokens = (
        raw_total
        if raw_total is not None
        else (prompt_tokens + completion_tokens)
    )

    return UsageRecord.objects.create(
        tenant=tenant,
        api_key=api_key,
        key_name=api_key.key_name if api_key else None,
        model_name=response_data["model"],
        provider=response_data["provider"],
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )
