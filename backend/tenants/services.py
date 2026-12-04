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