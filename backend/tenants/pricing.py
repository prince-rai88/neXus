from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Optional

from django.conf import settings

TOKENS_PER_MILLION = Decimal("1000000")
COST_QUANTUM = Decimal("0.00000001")
ZERO_COST = Decimal("0.00000000")


class PricingConfigurationError(Exception):
    """Raised when pricing configuration for a model is missing or invalid."""


@dataclass(frozen=True)
class ModelPricing:
    input_per_million: Decimal
    output_per_million: Decimal


@dataclass(frozen=True)
class CostBreakdown:
    input_cost: Decimal
    output_cost: Decimal
    total_cost: Decimal
    actual_provider_cost: Optional[Decimal]
    cost_source: str
    has_complete_usage: bool


def _to_non_negative_decimal(value, field_name: str) -> Decimal:
    if isinstance(value, (bool, float)) or value is None:
        raise PricingConfigurationError(
            f"Pricing field '{field_name}' must be a Decimal, int, or numeric string."
        )
    try:
        dec = value if isinstance(value, Decimal) else Decimal(value)
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise PricingConfigurationError(
            f"Invalid decimal value for '{field_name}': {value!r}"
        ) from exc

    if not dec.is_finite() or dec < Decimal("0"):
        raise PricingConfigurationError(
            f"Pricing field '{field_name}' must be finite and non-negative."
        )
    return dec


def quantize_cost(amount: Decimal) -> Decimal:
    return amount.quantize(COST_QUANTUM, rounding=ROUND_HALF_UP)


def get_model_pricing(model_name: str) -> ModelPricing:
    pricing_map = getattr(settings, "MODEL_PRICING", None)
    if not isinstance(pricing_map, dict) or model_name not in pricing_map:
        raise PricingConfigurationError(
            f"Pricing is not configured for model '{model_name}'."
        )

    entry = pricing_map[model_name]
    if not isinstance(entry, dict):
        raise PricingConfigurationError(
            f"Invalid pricing configuration entry for model '{model_name}'."
        )

    if "input_per_million" not in entry or "output_per_million" not in entry:
        raise PricingConfigurationError(
            f"Model '{model_name}' pricing must define 'input_per_million' and 'output_per_million'."
        )

    return ModelPricing(
        input_per_million=_to_non_negative_decimal(
            entry["input_per_million"], "input_per_million"
        ),
        output_per_million=_to_non_negative_decimal(
            entry["output_per_million"], "output_per_million"
        ),
    )


def calculate_token_cost(
    model_name: str,
    prompt_tokens: Optional[int],
    completion_tokens: Optional[int],
    actual_provider_cost: Optional[Decimal] = None,
) -> CostBreakdown:
    """
    Calculate estimated input, output, and total costs in USD using Decimal arithmetic.

    Separates estimated costs (derived from configured model pricing and token counts)
    from actual provider-billed costs (if supplied by an upstream provider).
    """
    pricing = get_model_pricing(model_name)

    has_complete_usage = (
        prompt_tokens is not None and completion_tokens is not None
    )

    safe_prompt = max(0, int(prompt_tokens)) if prompt_tokens is not None else 0
    safe_completion = (
        max(0, int(completion_tokens)) if completion_tokens is not None else 0
    )

    input_cost = quantize_cost(
        (Decimal(safe_prompt) * pricing.input_per_million) / TOKENS_PER_MILLION
    )
    output_cost = quantize_cost(
        (Decimal(safe_completion) * pricing.output_per_million) / TOKENS_PER_MILLION
    )
    total_cost = quantize_cost(input_cost + output_cost)

    parsed_actual = None
    if actual_provider_cost is not None:
        parsed_actual = quantize_cost(
            _to_non_negative_decimal(actual_provider_cost, "actual_provider_cost")
        )
        cost_source = "provider_billed"
    elif has_complete_usage:
        cost_source = "estimated"
    else:
        cost_source = "estimated_missing_usage"

    return CostBreakdown(
        input_cost=input_cost,
        output_cost=output_cost,
        total_cost=total_cost,
        actual_provider_cost=parsed_actual,
        cost_source=cost_source,
        has_complete_usage=has_complete_usage,
    )


def estimate_prompt_tokens(query: str) -> int:
    """Conservative character-to-token heuristic (~1 token per 4 chars, min 1)."""
    return max(1, (len(query) + 3) // 4)


def estimate_request_cost(model_name: str, query: str) -> Decimal:
    """
    Estimate upper-bound cost for pre-execution budget reservation.
    """
    estimated_prompt_tokens = estimate_prompt_tokens(query)
    estimated_completion_tokens = int(
        getattr(settings, "DEFAULT_ESTIMATED_COMPLETION_TOKENS", 512)
    )
    breakdown = calculate_token_cost(
        model_name=model_name,
        prompt_tokens=estimated_prompt_tokens,
        completion_tokens=estimated_completion_tokens,
    )
    return breakdown.total_cost
