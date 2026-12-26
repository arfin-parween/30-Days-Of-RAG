"""Shared setup for the API tests: one app, loaded once, with the Day 28 documents."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the day's code folder, for ask_my_docs

from ask_my_docs.api import Settings, create_app  # noqa: E402

TOKENS = {"test-token-employee": "employee", "test-token-hr": "hr"}


def auth(user: str) -> dict:
    token = next(t for t, u in TOKENS.items() if u == user)
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    app = create_app(Settings(tokens=TOKENS, security_docs=True), background=False)
    with TestClient(app) as test_client:  # "with" runs the startup: documents, index, models
        yield test_client
