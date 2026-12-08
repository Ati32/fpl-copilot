"""Fixtures shared by every test file (pytest loads this file automatically).

A "fixture" is a function that prepares something a test needs; a test asks
for it by using its name as an argument. See
ai_engineering_skill/python-testing/SKILL.md for the patterns used here.
"""

import pytest
import requests


@pytest.fixture(autouse=True)
def no_internet(request, monkeypatch):
    """Make any real download fail loudly, unless the test is marked `online`.

    autouse=True means it runs for every test without being asked for.
    Tests must stay fast and work offline, so downloads get replaced by
    fake functions. The rare `@pytest.mark.online` test is allowed through.
    """
    if request.node.get_closest_marker("online"):
        return

    def _blocked(*args, **kwargs):
        raise RuntimeError("Tests must not use the network: pass or monkeypatch a fake download.")

    monkeypatch.setattr(requests.Session, "get", _blocked)
