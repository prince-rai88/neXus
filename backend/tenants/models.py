from decimal import Decimal
from django.db import models
from django.db.models import Q


class Tenant(models.Model):
    name = models.CharField(max_length=255, unique=True)
    is_active = models.BooleanField(default=True)
    token_limit = models.PositiveBigIntegerField(null=True, blank=True)
    monthly_budget = models.DecimalField(
        max_digits=16,
        decimal_places=8,
        null=True,
        blank=True,
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        constraints = [
            models.CheckConstraint(
                condition=Q(monthly_budget__isnull=True) | Q(monthly_budget__gte=Decimal("0")),
                name="chk_tenant_monthly_budget_non_negative",
            ),
        ]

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
    class CostSource(models.TextChoices):
        ESTIMATED = "estimated", "Estimated from token pricing"
        ESTIMATED_MISSING_USAGE = "estimated_missing_usage", "Estimated (missing usage metadata)"
        PROVIDER_BILLED = "provider_billed", "Actual provider-billed cost"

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

    input_cost = models.DecimalField(
        max_digits=16,
        decimal_places=8,
        default=Decimal("0.00000000"),
    )
    output_cost = models.DecimalField(
        max_digits=16,
        decimal_places=8,
        default=Decimal("0.00000000"),
    )
    total_cost = models.DecimalField(
        max_digits=16,
        decimal_places=8,
        default=Decimal("0.00000000"),
    )
    actual_provider_cost = models.DecimalField(
        max_digits=16,
        decimal_places=8,
        null=True,
        blank=True,
    )
    cost_source = models.CharField(
        max_length=32,
        choices=CostSource.choices,
        default=CostSource.ESTIMATED,
    )

    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        indexes = [
            models.Index(fields=["tenant", "created_at"], name="idx_usage_tenant_created"),
        ]
        constraints = [
            models.CheckConstraint(
                condition=Q(input_cost__gte=Decimal("0")),
                name="chk_usage_input_cost_non_negative",
            ),
            models.CheckConstraint(
                condition=Q(output_cost__gte=Decimal("0")),
                name="chk_usage_output_cost_non_negative",
            ),
            models.CheckConstraint(
                condition=Q(total_cost__gte=Decimal("0")),
                name="chk_usage_total_cost_non_negative",
            ),
            models.CheckConstraint(
                condition=Q(actual_provider_cost__isnull=True) | Q(actual_provider_cost__gte=Decimal("0")),
                name="chk_usage_actual_cost_non_negative",
            ),
        ]

    @property
    def effective_cost(self):
        return (
            self.actual_provider_cost
            if self.actual_provider_cost is not None
            else self.total_cost
        )

    def __str__(self):
        return f"{self.model_name} - {self.tenant.name}"


class UsageReservation(models.Model):
    class Status(models.TextChoices):
        ACTIVE = "active", "Active"
        COMMITTED = "committed", "Committed"
        RELEASED = "released", "Released"

    tenant = models.ForeignKey(
        Tenant,
        on_delete=models.CASCADE,
        related_name="usage_reservations",
    )
    reserved_tokens = models.PositiveIntegerField(default=0)
    reserved_cost = models.DecimalField(
        max_digits=16,
        decimal_places=8,
        default=Decimal("0.00000000"),
    )
    reconciled_cost = models.DecimalField(
        max_digits=16,
        decimal_places=8,
        null=True,
        blank=True,
    )
    billing_year = models.PositiveSmallIntegerField(null=True, blank=True)
    billing_month = models.PositiveSmallIntegerField(null=True, blank=True)
    status = models.CharField(
        max_length=16,
        choices=Status.choices,
        default=Status.ACTIVE,
    )
    usage_record = models.OneToOneField(
        UsageRecord,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="reservation",
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        indexes = [
            models.Index(fields=["tenant", "status"], name="idx_resv_tenant_status"),
            models.Index(
                fields=["tenant", "status", "billing_year", "billing_month"],
                name="idx_resv_tenant_month",
            ),
        ]
        constraints = [
            models.CheckConstraint(
                condition=Q(reserved_cost__gte=Decimal("0")),
                name="chk_resv_reserved_cost_non_negative",
            ),
            models.CheckConstraint(
                condition=Q(reconciled_cost__isnull=True) | Q(reconciled_cost__gte=Decimal("0")),
                name="chk_resv_reconciled_cost_non_negative",
            ),
        ]

    def __str__(self):
        return f"Reservation({self.tenant.name}, {self.status})"