"""Internal bearer token authentication middleware."""
import hmac

from fastapi import HTTPException, Request, status

from app.config import settings


async def require_internal_token(request: Request) -> None:
    """
    Dependency that validates internal bearer token.
    Uses constant-time comparison (hmac.compare_digest) to prevent timing attacks.

    Raises:
        HTTPException: 401 if token is missing or invalid.
    """
    auth = request.headers.get("authorization", "")

    if not auth.lower().startswith("bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized",
        )

    token = auth[7:].strip()
    expected = settings.internal_auth_token

    # Constant-time comparison to prevent timing-based attacks
    if not hmac.compare_digest(
        token.encode("utf-8"),
        expected.encode("utf-8"),
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized",
        )
