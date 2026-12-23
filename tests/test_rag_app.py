from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import httpx
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "ui" / "rag_app.py"


class FakeResponse:
    def __init__(self, value: dict) -> None:
        self._value = value

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._value


def test_rag_app_renders_with_local_api(monkeypatch):
    def fake_get(url: str, **_: object) -> FakeResponse:
        if url.endswith("/v1/rag/stats"):
            return FakeResponse(
                {
                    "chunks": 2,
                    "modele_llm": "local-test",
                    "local": True,
                }
            )
        return FakeResponse(
            {
                "paths": {
                    "/v1/rag/ask": {
                        "post": {
                            "requestBody": {
                                "content": {
                                    "application/json": {
                                        "schema": {
                                            "anyOf": [
                                                {
                                                    "$ref": "#/components/schemas/AskRequest"
                                                },
                                                {"type": "null"},
                                            ]
                                        }
                                    }
                                }
                            }
                        }
                    }
                },
                "components": {
                    "schemas": {
                        "AskRequest": {
                            "properties": {
                                "question": {},
                                "k": {},
                                "tp": {},
                            }
                        }
                    }
                },
            }
        )

    monkeypatch.setenv("API_URL", "http://127.0.0.1:8000")
    monkeypatch.setattr(httpx, "get", fake_get)

    app = AppTest.from_file(str(APP), default_timeout=15).run()

    assert not app.exception
    assert [tab.label for tab in app.tabs] == ["Interroger", "Corpus"]
    assert any("API joignable" in item.value for item in app.sidebar.success)
    assert any("Limiter à un TP" in item.label for item in app.text_input)
    assert any(item.label == "Nombre de passages (k)" for item in app.slider)


def test_rag_app_does_not_contact_nonlocal_api(monkeypatch):
    def reject_remote_api(*_: object, **__: object) -> SimpleNamespace:
        raise AssertionError("A remote API must not be contacted.")

    monkeypatch.setenv("API_URL", "https://example.org")
    monkeypatch.setattr(httpx, "get", reject_remote_api)

    app = AppTest.from_file(str(APP), default_timeout=15).run()

    assert not app.exception
    assert any("API doit être sur localhost" in item.value for item in app.sidebar.error)
