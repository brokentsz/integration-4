"""Registration, login and JWT access control (Practice 2)."""

from datetime import datetime, timedelta, timezone

import jwt
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pwdlib import PasswordHash
from pwdlib.hashers.argon2 import Argon2Hasher
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from . import config, models, schemas
from .database import get_db

# The signing key comes ONLY from the Docker secret; no default, no env
# fallback. Importing this module without the secret raises RuntimeError,
# so the application fails at startup (R3.1).
JWT_SECRET_KEY = config.read_secret("jwt_secret_key")

# Argon2id (memory-hard, OWASP recommendation), salt is generated per hash.
password_hash = PasswordHash((Argon2Hasher(),))

# tokenUrl must match the login route: the Swagger "Authorize" dialog uses it.
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")

router = APIRouter(prefix="/auth", tags=["auth"])

INVALID_CREDENTIALS = "Incorrect username or password"


def _unauthorized(detail: str = "Could not validate credentials") -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def create_access_token(username: str) -> str:
    now = datetime.now(timezone.utc)
    claims = {
        "sub": username,
        "iat": now,
        "exp": now + timedelta(minutes=config.ACCESS_TOKEN_EXPIRE_MINUTES),
    }
    return jwt.encode(claims, JWT_SECRET_KEY, algorithm=config.JWT_ALGORITHM)


def get_current_user(
    token: str = Depends(oauth2_scheme),
    db: Session = Depends(get_db),
) -> models.User:
    """Validate the bearer token and return the active user, or 401."""
    try:
        # Explicit algorithm whitelist: protects against "alg: none" and
        # algorithm confusion attacks. exp/iat/sub are required.
        payload = jwt.decode(
            token,
            JWT_SECRET_KEY,
            algorithms=[config.JWT_ALGORITHM],
            options={"require": ["exp", "iat", "sub"]},
        )
    except jwt.PyJWTError:
        raise _unauthorized()

    username = payload.get("sub")
    user = db.scalar(select(models.User).where(models.User.username == username))
    if user is None or not user.is_active:
        raise _unauthorized()
    return user


@router.post(
    "/register",
    response_model=schemas.UserOut,
    status_code=status.HTTP_201_CREATED,
)
def register(data: schemas.UserCreate, db: Session = Depends(get_db)):
    user = models.User(
        username=data.username,
        hashed_password=password_hash.hash(data.password),
    )
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail="Username already taken.")
    db.refresh(user)
    return user


@router.post("/login", response_model=schemas.Token)
def login(
    form: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db),
):
    user = db.scalar(select(models.User).where(models.User.username == form.username))
    # Identical error for "unknown user" and "wrong password" (prevents
    # username enumeration). verify() is called even for unknown users so
    # that the response time does not reveal the difference either.
    if user is None:
        password_hash.verify(form.password, _DUMMY_HASH)
        raise _unauthorized(INVALID_CREDENTIALS)
    if not password_hash.verify(form.password, user.hashed_password) or not user.is_active:
        raise _unauthorized(INVALID_CREDENTIALS)
    return schemas.Token(access_token=create_access_token(user.username))


@router.get("/me", response_model=schemas.UserOut)
def me(current_user: models.User = Depends(get_current_user)):
    return current_user


_DUMMY_HASH = password_hash.hash("dummy-password-for-timing")
