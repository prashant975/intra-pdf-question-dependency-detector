from app.llm.client import ChatLLMClient, LLMConfig


class CapturingGeminiClient(ChatLLMClient):
    def __init__(self, config):
        super().__init__(config)
        self.calls = []

    def _post_json(self, url, payload, headers):
        self.calls.append({"url": url, "payload": payload, "headers": headers})
        return {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": '{"verdict":"possible_dependency","direction":"source_to_target","confidence":0.77,"revised_risk_score":0.74,"rationale":"useful clue","shared_clues":["shared fact"]}'
                            }
                        ]
                    }
                }
            ]
        }


def test_gemini_client_builds_vertex_express_generate_content_request(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_API_KEY_LOCATION", "query")

    client = CapturingGeminiClient(
        LLMConfig(
            provider="gemini",
            model="gemini-2.5-pro",
            base_url="https://aiplatform.googleapis.com/v1",
        )
    )

    result = client.complete_json("system prompt", "user prompt")

    assert result["verdict"] == "possible_dependency"
    assert client.calls[0]["url"] == (
        "https://aiplatform.googleapis.com/v1/"
        "publishers/google/models/gemini-2.5-pro:generateContent?key=test-key"
    )
    assert client.calls[0]["payload"]["systemInstruction"]["parts"][0]["text"] == "system prompt"
    assert client.calls[0]["payload"]["contents"][0]["parts"][0]["text"] == "user prompt"
    assert client.calls[0]["payload"]["generationConfig"]["responseMimeType"] == "application/json"


def test_gemini_client_can_use_x_goog_api_key_header(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "header-key")
    monkeypatch.setenv("GEMINI_API_KEY_LOCATION", "header")

    client = CapturingGeminiClient(
        LLMConfig(
            provider="gemini",
            model="gemini-2.5-pro",
            base_url="https://aiplatform.googleapis.com/v1/publishers/google/models",
        )
    )

    client.complete_json("system prompt", "user prompt")

    assert client.calls[0]["url"] == (
        "https://aiplatform.googleapis.com/v1/"
        "publishers/google/models/gemini-2.5-pro:generateContent"
    )
    assert client.calls[0]["headers"]["x-goog-api-key"] == "header-key"
