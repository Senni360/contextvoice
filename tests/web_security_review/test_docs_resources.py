"""Default API documentation must not import privileged third-party browser code."""

from html.parser import HTMLParser
from urllib.parse import urlsplit

import pytest
from fastapi.testclient import TestClient


class Resources(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "script" and attributes.get("src"):
            self.urls.append(attributes["src"])
        if tag == "link" and attributes.get("href"):
            self.urls.append(attributes["href"])


@pytest.mark.parametrize("path", ["/docs", "/redoc"])
@pytest.mark.xfail(strict=True, reason="R1: default API docs import third-party code without CSP")
def test_api_documentation_resources_stay_local(boundary_app, path):
    build, pipeline, _ = boundary_app
    with TestClient(build(), base_url="http://127.0.0.1:8765") as client:
        response = client.get(path)
        if response.status_code == 404:
            return  # Disabling documentation is a valid owner fix.
        assert response.status_code == 200
        resources = Resources()
        resources.feed(response.text)
        foreign = [
            url for url in resources.urls if urlsplit(url).netloc not in {"", "127.0.0.1:8765"}
        ]
        assert not foreign, f"Privileged API page imports external resources: {foreign}"
        assert "script-src 'self'" in response.headers.get("content-security-policy", "")
    assert pipeline.collections == pipeline.transcriptions == 0
