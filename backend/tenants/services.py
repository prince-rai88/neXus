import hashlib
import secrets
from decimal import Decimal
from django.db import transaction
from django.db.models import DecimalField, Sum
from django.db.models.functions import Coalesce
from django.utils import timezone
from .models import APIKey, Tenant, UsageRecord, UsageReservation
from .pricing import (
    ZERO_COST,
    calculate_token_cost,
    estimate_prompt_tokens,
    estimate_request_cost,
)


class UsageLimitExceededError(Exception):
    def __init__(self, token_limit, tokens_used, reserved_tokens=0):
        self.token_limit = token_limit
        self.tokens_used = tokens_used
        self.reserved_tokens = reserved_tokens
        super().__init__(
            f"Tenant token usage limit exceeded ({tokens_used}/{token_limit} tokens used)."
        )


class MonthlyBudgetExceededError(Exception):
    def __init__(self, monthly_budget, monthly_spent, monthly_reserved, estimated_cost):
        self.monthly_budget = monthly_budget
        self.monthly_spent = monthly_spent
        self.monthly_reserved = monthly_reserved
        self.estimated_cost = estimated_cost
        super().__init__(
            f"Monthly budget exceeded ({monthly_spent} spent, {monthly_reserved} reserved of {monthly_budget} budget)."
        )


def get_month_window(dt=None):
    """Return [month_start, next_month_start) in the active Django timezone."""
    local_now = timezone.localtime(dt or timezone.now())
    month_start = local_now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    if month_start.month == 12:
        next_month_start = month_start.replace(year=month_start.year + 1, month=1)
    else:
        next_month_start = month_start.replace(month=month_start.month + 1)
    return month_start, next_month_start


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


def record_usage(tenant, api_key, response_data):
    usage = response_data.get("usage") or {}
    raw_prompt = usage.get("prompt_tokens")
    raw_completion = usage.get("completion_tokens")
    raw_total = usage.get("total_tokens")
    actual_provider_cost = response_data.get("actual_provider_cost")

    prompt_tokens = raw_prompt if raw_prompt is not None else 0
    completion_tokens = raw_completion if raw_completion is not None else 0
    total_tokens = (
        raw_total
        if raw_total is not None
        else (prompt_tokens + completion_tokens)
    )

    cost = calculate_token_cost(
        model_name=response_data["model"],
        prompt_tokens=raw_prompt,
        completion_tokens=raw_completion,
        actual_provider_cost=actual_provider_cost,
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
        input_cost=cost.input_cost,
        output_cost=cost.output_cost,
        total_cost=cost.total_cost,
        actual_provider_cost=cost.actual_provider_cost,
        cost_source=cost.cost_source,
    )


def get_monthly_spend(tenant, month_start=None, next_month_start=None):
    if month_start is None or next_month_start is None:
        month_start, next_month_start = get_month_window()
    return UsageRecord.objects.filter(
        tenant=tenant,
        created_at__gte=month_start,
        created_at__lt=next_month_start,
    ).aggregate(
        total=Coalesce(
            Sum(Coalesce("actual_provider_cost", "total_cost")),
            ZERO_COST,
            output_field=DecimalField(max_digits=16, decimal_places=8),
        )
    )["total"]


def reserve_usage_capacity(tenant, model_name, query):
    """
    Atomically verify per-tenant token limits and monthly budget under a tenant
    row lock and create an active reservation before calling an LLM provider.
    """
    estimated_tokens = estimate_prompt_tokens(query)

    with transaction.atomic():
        locked_tenant = Tenant.objects.select_for_update().get(pk=tenant.pk)

        should_reserve = False
        reserved_tokens = 0
        reserved_cost = ZERO_COST
        billing_year = None
        billing_month = None

        if locked_tenant.token_limit is not None:
            tokens_used = (
                UsageRecord.objects.filter(tenant=locked_tenant).aggregate(
                    total=Coalesce(Sum("total_tokens"), 0)
                )["total"]
            )
            active_reserved_tokens = (
                UsageReservation.objects.filter(
                    tenant=locked_tenant,
                    status=UsageReservation.Status.ACTIVE,
                ).aggregate(total=Coalesce(Sum("reserved_tokens"), 0))["total"]
            )

            projected_total = tokens_used + active_reserved_tokens + estimated_tokens
            if (
                tokens_used + active_reserved_tokens >= locked_tenant.token_limit
                or projected_total > locked_tenant.token_limit
            ):
                raise UsageLimitExceededError(
                    token_limit=locked_tenant.token_limit,
                    tokens_used=tokens_used,
                    reserved_tokens=active_reserved_tokens,
                )

            should_reserve = True
            reserved_tokens = estimated_tokens

        if locked_tenant.monthly_budget is not None:
            estimated_cost = estimate_request_cost(model_name, query)
            month_start, next_month_start = get_month_window()
            monthly_spent = get_monthly_spend(
                locked_tenant, month_start, next_month_start
            )
            monthly_reserved = UsageReservation.objects.filter(
                tenant=locked_tenant,
                status=UsageReservation.Status.ACTIVE,
                billing_year=month_start.year,
                billing_month=month_start.month,
            ).aggregate(
                total=Coalesce(
                    Sum("reserved_cost"),
                    ZERO_COST,
                    output_field=DecimalField(max_digits=16, decimal_places=8),
                )
            )["total"]

            if (
                monthly_spent + monthly_reserved >= locked_tenant.monthly_budget
                or (monthly_spent + monthly_reserved + estimated_cost)
                > locked_tenant.monthly_budget
            ):
                raise MonthlyBudgetExceededError(
                    monthly_budget=locked_tenant.monthly_budget,
                    monthly_spent=monthly_spent,
                    monthly_reserved=monthly_reserved,
                    estimated_cost=estimated_cost,
                )

            should_reserve = True
            reserved_cost = estimated_cost
            billing_year = month_start.year
            billing_month = month_start.month

        if should_reserve:
            return UsageReservation.objects.create(
                tenant=locked_tenant,
                reserved_tokens=reserved_tokens,
                reserved_cost=reserved_cost,
                billing_year=billing_year,
                billing_month=billing_month,
                status=UsageReservation.Status.ACTIVE,
            )

        return None


def commit_usage(reservation, tenant, api_key, response_data):
    """
    Persist usage record and reconcile any active reservation with the actual
    calculated cost inside a transaction.
    """
    with transaction.atomic():
        record = record_usage(
            tenant=tenant,
            api_key=api_key,
            response_data=response_data,
        )
        if reservation is not None:
            locked_resv = UsageReservation.objects.select_for_update().get(
                pk=reservation.pk
            )
            if locked_resv.status == UsageReservation.Status.ACTIVE:
                locked_resv.status = UsageReservation.Status.COMMITTED
                locked_resv.usage_record = record
                locked_resv.reconciled_cost = record.effective_cost
                locked_resv.save(
                    update_fields=[
                        "status",
                        "usage_record",
                        "reconciled_cost",
                        "updated_at",
                    ]
                )
        return record


def release_usage_reservation(reservation):
    """Release an active reservation when provider execution fails."""
    if reservation is None:
        return
    with transaction.atomic():
        locked_resv = UsageReservation.objects.select_for_update().get(
            pk=reservation.pk
        )
        if locked_resv.status == UsageReservation.Status.ACTIVE:
            locked_resv.status = UsageReservation.Status.RELEASED
            locked_resv.save(update_fields=["status", "updated_at"])
