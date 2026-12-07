
from rest_framework.decorators import api_view, authentication_classes, permission_classes
from rest_framework.response import Response
from rest_framework import status

from .authentication import TenantAPIKeyAuthentication
from .permissions import IsTenantAuthenticated
from .pricing import PricingConfigurationError, get_model_pricing
from .providers import (
    generate_response,
    get_provider,
    UnsupportedModelError,
    ProviderTimeoutError,
    ProviderError,
)
from .services import (
    MonthlyBudgetExceededError,
    UsageLimitExceededError,
    commit_usage,
    release_usage_reservation,
    reserve_usage_capacity,
)


@api_view(["POST"])
@authentication_classes([TenantAPIKeyAuthentication])
@permission_classes([IsTenantAuthenticated])
def service_request(request):
    model_name = request.data.get("model_name")
    query = request.data.get("query")

    if not model_name:
        return Response(
            {"error": "model_name is required"},
            status=status.HTTP_400_BAD_REQUEST
        )

    if not query:
        return Response(
            {"error": "query is required"},
            status=status.HTTP_400_BAD_REQUEST
        )

    try:
        get_provider(model_name)
        get_model_pricing(model_name)
        reservation = reserve_usage_capacity(request.user, model_name, query)
    except UnsupportedModelError as e:
        return Response(
            {"error": str(e)},
            status=status.HTTP_400_BAD_REQUEST
        )
    except PricingConfigurationError as e:
        return Response(
            {"error": str(e)},
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )
    except UsageLimitExceededError as e:
        return Response(
            {
                "error": str(e),
                "code": "usage_limit_exceeded",
                "token_limit": e.token_limit,
                "tokens_used": e.tokens_used,
            },
            status=status.HTTP_403_FORBIDDEN
        )
    except MonthlyBudgetExceededError as e:
        return Response(
            {
                "error": str(e),
                "code": "monthly_budget_exceeded",
                "monthly_budget": str(e.monthly_budget),
                "monthly_spent": str(e.monthly_spent),
                "monthly_reserved": str(e.monthly_reserved),
                "estimated_cost": str(e.estimated_cost),
            },
            status=status.HTTP_403_FORBIDDEN
        )

    try:
        result = generate_response(model_name, query)
    except ProviderTimeoutError as e:
        release_usage_reservation(reservation)
        return Response(
            {"error": str(e)},
            status=status.HTTP_504_GATEWAY_TIMEOUT
        )
    except ProviderError as e:
        release_usage_reservation(reservation)
        return Response(
            {"error": str(e)},
            status=status.HTTP_502_BAD_GATEWAY
        )
    except Exception:
        release_usage_reservation(reservation)
        raise

    commit_usage(
        reservation=reservation,
        tenant=request.user,
        api_key=request.auth,
        response_data=result
    )

    return Response(result, status=status.HTTP_200_OK)
