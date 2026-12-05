from rest_framework.permissions import BasePermission


class IsTenantAuthenticated(BasePermission):
    def has_permission(self, request, view):
        return (
            request.user is not None
            and hasattr(request.user, "is_active")
            and request.user.is_active
        )