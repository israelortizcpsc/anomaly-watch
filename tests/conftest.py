"""Shared fixtures: a single seeded dataset reused across tests."""

from __future__ import annotations

import pytest
from data.simulate import simulate


@pytest.fixture(scope="session")
def df():
    """The canonical seeded dataset (kept small-ish but realistic)."""
    return simulate()
