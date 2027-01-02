"""Fixtures for tests that run in a REAL Home Assistant.

Apart from `tests/`, which needs no Home Assistant. These need
`pytest-homeassistant-custom-component`; CI runs them in their own job.
"""
from __future__ import annotations

import pathlib

import pytest

# The harness has a `custom_components` package of its own, first on the
# import path. Let Home Assistant find this repository's integration too.
import custom_components as _custom_components

_OURS = str(pathlib.Path(__file__).resolve().parents[1] / "custom_components")
if _OURS not in _custom_components.__path__:
    _custom_components.__path__.insert(0, _OURS)


@pytest.fixture(autouse=True)
def auto_enable_custom_integrations(enable_custom_integrations):
    yield
