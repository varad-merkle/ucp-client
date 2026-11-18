import httpx
import pytest
from fastapi.testclient import TestClient

import auth
import client
from conftest import PASSWORD, USER


def authenticated_client():
    test_client = TestClient(client.app)
    token = auth.login(USER, PASSWORD)
    test_client.headers["Authorization"] = f"Bearer {token}"
    return test_client


def test_location_uses_rightmost_forwarded_ip_without_heroku_guard(monkeypatch):
    monkeypatch.setenv("IPGEOLOCATION_API_KEY", "test-api-key")
    monkeypatch.delenv("DYNO", raising=False)

    def provider_response(request):
        assert str(request.url) == (
            "https://api.ipgeolocation.io/v3/ipgeo?apiKey=test-api-key&ip=8.8.8.8"
        )
        return httpx.Response(
            200,
            json={
                "location": {
                    "city": "Montreal",
                    "country_code2": "ca",
                    "state_code": "CA-QC",
                    "zipcode": "H2Y 1A9",
                },
                "currency": {"code": "cad"},
            },
            request=request,
        )

    transport = httpx.MockTransport(provider_response)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        client.httpx,
        "AsyncClient",
        lambda **kwargs: real_async_client(transport=transport, **kwargs),
    )

    response = authenticated_client().get(
        "/api/auto-detect-location",
        headers={
            "X-Forwarded-For": "203.0.113.10, 8.8.8.8",
            "Accept-Language": "en-US,en;q=0.9",
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "city": "Montreal",
        "country": "CA",
        "preferred_currency": "CAD",
        "language": "en-US",
        "region": "Montreal",
        "postal_code": "H2Y 1A9",
    }


def test_location_uses_browser_language(monkeypatch):
    monkeypatch.setenv("IPGEOLOCATION_API_KEY", "test-api-key")

    def provider_response(request):
        assert str(request.url) == (
            "https://api.ipgeolocation.io/v3/ipgeo?apiKey=test-api-key&ip=8.8.8.8"
        )
        return httpx.Response(
            200,
            json={
                "location": {
                    "city": "Montreal",
                    "country_code2": "ca",
                    "state_code": "CA-QC",
                    "zipcode": "H2Y 1A9",
                },
                "currency": {"code": "cad"},
            },
            request=request,
        )

    transport = httpx.MockTransport(provider_response)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        client.httpx,
        "AsyncClient",
        lambda **kwargs: real_async_client(transport=transport, **kwargs),
    )

    response = authenticated_client().get(
        "/api/auto-detect-location",
        headers={
            "X-Forwarded-For": "8.8.8.8",
            "Accept-Language": "fr-CA,fr;q=0.9",
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "city": "Montreal",
        "country": "CA",
        "preferred_currency": "CAD",
        "language": "fr-CA",
        "region": "Montreal",
        "postal_code": "H2Y 1A9",
    }


def test_location_skips_non_public_forwarded_ip(monkeypatch):
    monkeypatch.setenv("IPGEOLOCATION_API_KEY", "test-api-key")

    def unexpected_provider_call(request):
        raise AssertionError("Provider should not be called for a private IP")

    transport = httpx.MockTransport(unexpected_provider_call)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        client.httpx,
        "AsyncClient",
        lambda **kwargs: real_async_client(transport=transport, **kwargs),
    )

    response = authenticated_client().get(
        "/api/auto-detect-location",
        headers={"X-Forwarded-For": "127.0.0.1"},
    )

    assert response.status_code == 200
    assert response.json()["country"] == ""


def test_location_requires_authentication():
    response = TestClient(client.app).get(
        "/api/auto-detect-location",
    )

    assert response.status_code == 401


@pytest.mark.parametrize(
    ("provider_location", "expected_region"),
    [
        ({"district": "Old Montreal", "state_code": "CA-QC"}, "Old Montreal"),
        ({"state_code": "CA-QC"}, "QC"),
        ({"state_prov": "Quebec"}, "Quebec"),
    ],
)
def test_location_region_falls_back_to_district_then_state(
    monkeypatch, provider_location, expected_region
):
    monkeypatch.setenv("IPGEOLOCATION_API_KEY", "test-api-key")

    def provider_response(request):
        return httpx.Response(
            200,
            json={
                "location": {"country_code2": "ca", **provider_location},
                "currency": {"code": "cad"},
            },
            request=request,
        )

    transport = httpx.MockTransport(provider_response)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        client.httpx,
        "AsyncClient",
        lambda **kwargs: real_async_client(transport=transport, **kwargs),
    )

    response = authenticated_client().get(
        "/api/auto-detect-location",
        headers={"X-Forwarded-For": "8.8.8.8"},
    )

    assert response.status_code == 200
    assert response.json()["region"] == expected_region


