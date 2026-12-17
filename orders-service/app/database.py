from sqlalchemy import URL, create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from . import config

# The DSN is built programmatically: URL.create escapes special characters
# of the password (e.g. '/', '+', '=' produced by `openssl rand -base64`).
DATABASE_URL = URL.create(
    drivername="postgresql+psycopg",
    username=config.POSTGRES_USER,
    password=config.read_secret("db_password"),
    host=config.POSTGRES_HOST,
    port=config.POSTGRES_PORT,
    database=config.POSTGRES_DB,
)

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
)

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    expire_on_commit=False,
)


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""
    pass


def get_db():
    """Provide a database session for a request."""
    db = SessionLocal()

    try:
        yield db
    finally:
        db.close()
