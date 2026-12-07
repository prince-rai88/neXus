from rest_framework.decorators import api_view, authentication_classes, permission_classes
from rest_framework.response import Response
from .authentication import TenantAPIKeyAuthentication
from .permissions import IsTenantAuthenticated
from .providers import UnsupportedModelError, generate_response, ProviderError

# Create your views here.

@api_view(['POST'])
@authentication_classes([TenantAPIKeyAuthentication])
@permission_classes([IsTenantAuthenticated])
def service_request(request):
    model_name = request.data.get('model_name')
    query = request.data.get('query')
    if not model_name or not query:
        return Response({"error": "Both 'model_name' and 'query' are required."}, status=400)
    try:
        response = generate_response(model_name, query)
    except UnsupportedModelError as e:
        return Response({"error": str(e)}, status=400)#bad request 
    except ProviderError as e:
        return Response({"error": str(e)}, status=502)#bad gateway
    return Response(response)
