import os

from app.llm.client import ChatLLMClient, LLMConfig


class FakeGeminiClient(ChatLLMClient):
    def __init__(self, config):
        super().__init__(config)
        self.calls = []

    def _post_json(self, url, payload, headers):
        self.calls.append((url, payload, headers))
        return {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": '{"verdict":"possible_dependency","direction":"source_to_target","confidence":0.72,"revised_risk_score":0.70,"rationale":"Q1 states the fact used by Q2.","shared_clues":["shared fact"]}'
                            }
                        ],
                        "role": "model",
                    }
                }
            ]
        }


class FakeFailFirstGeminiClient(FakeGeminiClient):
    def _post_json(self, url, payload, headers):
        self.calls.append((url, payload, headers))
        if len(self.calls) == 1:
            from app.llm.client import LLMClientError

            raise LLMClientError("LLM request failed with HTTP 400: unsupported JSON field")
        return {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": '{"verdict":"unrelated","direction":"none","confidence":0.20,"revised_risk_score":0.10,"rationale":"No clue.","shared_clues":[]}'
                            }
                        ]
                    }
                }
            ]
        }


def test_gemini_client_builds_generate_content_request_with_query_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    client = FakeGeminiClient(
        LLMConfig(
            provider="gemini",
            model="gemini-2.5-pro",
            base_url="https://aiplatform.googleapis.com/v1/publishers/google/models",
            api_key_env="GEMINI_API_KEY",
            gemini_json_mode="response_mime_type",
        )
    )

    result = client.complete_json("system prompt", "user prompt")

    assert result["verdict"] == "possible_dependency"
    url, payload, headers = client.calls[0]
    assert url == "https://aiplatform.googleapis.com/v1/publishers/google/models/gemini-2.5-pro:generateContent?key=test-key"
    assert headers["Content-Type"] == "application/json"
    assert "x-goog-api-key" not in headers
    assert payload["systemInstruction"]["parts"][0]["text"] == "system prompt"
    assert payload["contents"][0]["parts"][0]["text"] == "user prompt"
    assert payload["generationConfig"]["responseMimeType"] == "application/json"


def test_gemini_client_can_use_header_auth(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "header-key")
    client = FakeGeminiClient(
        LLMConfig(
            provider="gemini",
            model="gemini-2.5-pro",
            base_url="https://generativelanguage.googleapis.com/v1beta/models",
            api_key_env="GEMINI_API_KEY",
            gemini_auth_style="header",
            gemini_json_mode="plain",
        )
    )

    client.complete_json("system", "user")

    url, payload, headers = client.calls[0]
    assert url == "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent"
    assert headers["x-goog-api-key"] == "header-key"
    assert "responseMimeType" not in payload["generationConfig"]


def test_gemini_client_auto_retries_when_json_mode_is_not_supported(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "retry-key")
    client = FakeFailFirstGeminiClient(
        LLMConfig(
            provider="gemini",
            model="gemini-2.5-pro",
            base_url="https://aiplatform.googleapis.com/v1/publishers/google/models",
            api_key_env="GEMINI_API_KEY",
            gemini_json_mode="auto",
        )
    )

    result = client.complete_json("system", "user")

    assert result["verdict"] == "unrelated"
    assert len(client.calls) == 2
    assert "responseMimeType" in client.calls[0][1]["generationConfig"]
    assert "responseFormat" in client.calls[1][1]["generationConfig"]

class FakeAiplatformAuthFailThenDeveloperSuccess(ChatLLMClient):
    def __init__(self, config):
        super().__init__(config)
        self.calls = []

    def _post_json(self, url, payload, headers):
        self.calls.append((url, payload, headers))
        from app.llm.client import LLMClientError

        if "aiplatform.googleapis.com" in url:
            raise LLMClientError(
                "LLM request failed with HTTP 401: API keys are not supported by this API. Expected OAuth2 access token."
            )
        return {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": '{"verdict":"possible_dependency","direction":"source_to_target","confidence":0.70,"revised_risk_score":0.70,"rationale":"Developer API fallback worked.","shared_clues":["fact"]}'
                            }
                        ]
                    }
                }
            ]
        }


def test_gemini_client_retries_developer_api_when_aiplatform_rejects_api_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_DEVELOPER_API_FALLBACK", "true")
    client = FakeAiplatformAuthFailThenDeveloperSuccess(
        LLMConfig(
            provider="gemini",
            model="gemini-2.5-pro",
            base_url="https://aiplatform.googleapis.com/v1",
            api_key_env="GEMINI_API_KEY",
            gemini_json_mode="plain",
        )
    )

    result = client.complete_json("system", "user")

    assert result["verdict"] == "possible_dependency"
    assert any("aiplatform.googleapis.com" in call[0] for call in client.calls)
    assert any("generativelanguage.googleapis.com" in call[0] for call in client.calls)
