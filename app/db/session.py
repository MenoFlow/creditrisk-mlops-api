"""Moteur et sessions SQLAlchemy (une session par requête)."""
from collections.abc import Iterator

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings

_engine: Engine | None = None
_SessionLocal: sessionmaker[Session] | None = None


def get_engine() -> Engine:
    global _engine, _SessionLocal
    if _engine is None:
        s = get_settings()
        kwargs: dict = {"echo": s.db_echo, "pool_pre_ping": True, "future": True}
        if s.database_url.startswith("mysql"):
            kwargs.update(pool_size=s.db_pool_size, max_overflow=s.db_max_overflow, pool_recycle=3600)
        _engine = create_engine(s.database_url, **kwargs)
        _SessionLocal = sessionmaker(bind=_engine, autoflush=False, expire_on_commit=False)
    return _engine


def get_sessionmaker() -> sessionmaker[Session]:
    get_engine()
    assert _SessionLocal is not None
    return _SessionLocal


def get_db() -> Iterator[Session]:
    """Dépendance FastAPI : ouvre une session, commit en cas de succès, rollback sinon."""
    db = get_sessionmaker()()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
