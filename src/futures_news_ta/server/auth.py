"""Single operator login and short-lived bearer credentials."""

import os
import secrets
from datetime import datetime, timedelta, timezone
from typing import Annotated, Literal

import jwt
from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, SecretStr

router = APIRouter(tags=["Авторизация"])
bearer = HTTPBearer(
    auto_error=False,
    description="Получите access_token через POST /token и вставьте в Authorize.",
)


class Login(BaseModel):
    username: str
    password: SecretStr


class Token(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int = 1800


def secret() -> str:
    key = os.getenv("JWT_SECRET", "")
    if len(key.encode()) < 32:
        raise HTTPException(503, "JWT secret not configured")
    return key


def denied() -> HTTPException:
    return HTTPException(
        401, "Invalid or missing credentials", headers={"WWW-Authenticate": "Bearer"}
    )


@router.post(
    "/token",
    responses={
        401: {"description": "Неверные учётные данные"},
        503: {"description": "Авторизация не настроена"},
    },
)
def issue_token(login: Login) -> Token:
    """Введите имя admin и пароль из ADMIN_PASSWORD. Токен действует 30 минут."""
    password = os.getenv("ADMIN_PASSWORD")
    if not password:
        raise HTTPException(503, "Admin login not configured")
    if login.username != "admin" or not secrets.compare_digest(
        login.password.get_secret_value().encode(), password.encode()
    ):
        raise denied()
    now = datetime.now(timezone.utc)
    claims = {"sub": "admin", "iat": now, "exp": now + timedelta(minutes=30)}
    return Token(access_token=jwt.encode(claims, secret(), algorithm="HS256"))


def require_admin(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> None:
    if credentials is None:
        raise denied()
    try:
        claims = jwt.decode(
            credentials.credentials,
            secret(),
            algorithms=["HS256"],
            options={"require": ["exp", "sub", "iat"]},
        )
    except jwt.InvalidTokenError as exc:
        raise denied() from exc
    if claims["sub"] != "admin":
        raise HTTPException(403, "Admin access required")
