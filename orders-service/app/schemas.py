from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class OrderCreate(BaseModel):
    """Request schema for creating a new order."""

    client_name: str = Field(
        min_length=2,
        max_length=120,
        description="Client name.",
    )

    gr_liv_area: float = Field(
        gt=0,
        le=10_000,
        description="Above-ground living area in square feet.",
    )

    total_bsmt_sf: float = Field(
        ge=0,
        le=10_000,
        description="Total basement area in square feet.",
    )

    garage_area: float = Field(
        ge=0,
        le=2_000,
        description="Garage area in square feet.",
    )

    year_built: int = Field(
        ge=1872,
        le=2010,
        description="Original construction year.",
    )

    overall_qual: int = Field(
        ge=1,
        le=10,
        description="Overall material and finish quality, rated from 1 to 10.",
    )

    ms_zoning: str = Field(
        min_length=1,
        max_length=10,
        description="General zoning classification.",
    )


class OrderUpdate(BaseModel):
    """Request schema for PATCH: only the provided fields are updated.

    Property parameters have the same constraints as in ``OrderCreate``.
    Changing any of them triggers a new request to the forecast service.
    """

    client_name: str | None = Field(
        default=None,
        min_length=2,
        max_length=120,
        description="Updated client name.",
    )

    gr_liv_area: float | None = Field(
        default=None, gt=0, le=10_000,
        description="Above-ground living area in square feet.",
    )
    total_bsmt_sf: float | None = Field(
        default=None, ge=0, le=10_000,
        description="Total basement area in square feet.",
    )
    garage_area: float | None = Field(
        default=None, ge=0, le=2_000,
        description="Garage area in square feet.",
    )
    year_built: int | None = Field(
        default=None, ge=1872, le=2010,
        description="Original construction year.",
    )
    overall_qual: int | None = Field(
        default=None, ge=1, le=10,
        description="Overall material and finish quality, rated from 1 to 10.",
    )
    ms_zoning: str | None = Field(
        default=None, min_length=1, max_length=10,
        description="General zoning classification.",
    )

    @model_validator(mode="after")
    def _no_explicit_nulls(self) -> "OrderUpdate":
        """All order fields are NOT NULL in the DB, so ``{"x": null}`` is invalid.

        Omitting a field means "do not change it"; sending null is an error.
        """
        nulls = [
            name for name in self.model_fields_set
            if getattr(self, name) is None
        ]
        if nulls:
            raise ValueError(f"Fields cannot be null: {sorted(nulls)}")
        return self


class OrderRead(BaseModel):
    """Response schema representing an order."""

    model_config = {"from_attributes": True}

    id: int
    client_name: str

    gr_liv_area: float
    total_bsmt_sf: float
    garage_area: float
    year_built: int
    overall_qual: int
    ms_zoning: str

    predicted_price: float | None
    model_version: str | None
    status: str
    created_at: datetime


# --------------------------------------------------------------------------
# Users and authentication (Practice 2)
# --------------------------------------------------------------------------

class UserCreate(BaseModel):
    """Registration input. ``extra="forbid"``: privilege-related fields
    (e.g. ``is_active``, ``is_admin``) are rejected with 422."""

    model_config = {"extra": "forbid"}

    username: str = Field(
        min_length=3,
        max_length=64,
        pattern=r"^[A-Za-z0-9_.-]+$",
    )
    password: str = Field(description="8-72 bytes (bcrypt-compatible limit).")

    @field_validator("password")
    @classmethod
    def _password_bytes(cls, value: str) -> str:
        size = len(value.encode("utf-8"))
        if not 8 <= size <= 72:
            raise ValueError("Password must be 8-72 bytes long.")
        return value


class UserOut(BaseModel):
    """Public user representation: never contains ``hashed_password``."""

    model_config = {"from_attributes": True}

    id: int
    username: str
    is_active: bool
    created_at: datetime


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"


# --------------------------------------------------------------------------
# Batch processing (Practice 3)
# --------------------------------------------------------------------------

class BatchItemResult(BaseModel):
    index: int
    order_id: int
    status: Literal["priced", "failed"]
    predicted_price: float | None = None
    model_version: str | None = None
    error: str | None = None


class BatchResult(BaseModel):
    total: int
    priced: int
    failed: int
    results: list[BatchItemResult]
