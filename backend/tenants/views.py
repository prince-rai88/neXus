from rest_framework.decorators import api_view, authentication_classes, permission_classes
from rest_framework.response import Response
from .authentication import TenantAPIKeyAuthentication
from .permissions import IsTenantAuthenticated
from .providers import generate_response


# Create your views here.

@api_view(['POST'])
@authentication_classes([TenantAPIKeyAuthentication])
@permission_classes([IsTenantAuthenticated])
def service_request(request):
    model_name = request.data.get('model_name')
    query = request.data.get('query')
    if not model_name or not query:
        return Response({"error": "Both 'model_name' and 'query' are required."}, status=400)
    response = generate_response(model_name, query)
    return Response(response)
