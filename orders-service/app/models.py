from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, Integer, String, func, true
from sqlalchemy.orm import Mapped, mapped_column

from .database import Base


class Order(Base):
    """Database model representing a house pricing order."""

    __tablename__ = "orders"

    id: Mapped[int] = mapped_column(primary_key=True)

    client_name: Mapped[str] = mapped_column(
        String(120),
        nullable=False,
    )

    gr_liv_area: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    total_bsmt_sf: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    garage_area: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    year_built: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    overall_qual: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    ms_zoning: Mapped[str] = mapped_column(
        String(10),
        nullable=False,
    )

    predicted_price: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    # Practice 4: registry version of the model that priced the order
    model_version: Mapped[str | None] = mapped_column(
        String(32),
        nullable=True,
    )

    # Practice 3: pending -> priced | failed
    status: Mapped[str] = mapped_column(
        String(16),
        nullable=False,
        default="pending",
        server_default="pending",
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )


class User(Base):
    """Registered user of the Orders API (Practice 2)."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    username: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        unique=True,
        index=True,
    )

    hashed_password: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        server_default=true(),
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
