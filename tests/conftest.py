import pytest


@pytest.fixture
def anyio_backend():
    """Le serveur Uvicorn de production utilise asyncio, pas Trio."""
    return "asyncio"
