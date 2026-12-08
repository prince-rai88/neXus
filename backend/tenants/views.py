
from rest_framework.decorators import api_view, authentication_classes, permission_classes
from rest_framework.response import Response
from rest_framework import status

from .authentication import TenantAPIKeyAuthentication
from .permissions import IsTenantAuthenticated
from .providers import (
    generate_response,
    UnsupportedModelError,
    ProviderTimeoutError,
    ProviderError,
)
from .services import record_usage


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
        result = generate_response(model_name, query)

    except UnsupportedModelError as e:
        return Response(
            {"error": str(e)},
            status=status.HTTP_400_BAD_REQUEST
        )

    except ProviderTimeoutError as e:
        return Response(
            {"error": str(e)},
            status=status.HTTP_504_GATEWAY_TIMEOUT
        )

    except ProviderError as e:
        return Response(
            {"error": str(e)},
            status=status.HTTP_502_BAD_GATEWAY
        )

    record_usage(
        tenant=request.user,
        api_key=request.auth,
        response_data=result
    )

    return Response(result, status=status.HTTP_200_OK)
