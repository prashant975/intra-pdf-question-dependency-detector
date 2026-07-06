"""Check whether the Gemini configuration in .env is working.

Run:
    python check_gemini_connection.py

This script sends one tiny JSON-only request. It prints a clear message if your
curl-style aiplatform URL rejects API-key auth and the Developer API fallback is
needed or fails.
"""

from __future__ import annotations

from app.config import DEFAULT_LLM_BASE_URL, DEFAULT_LLM_MAX_OUTPUT_TOKENS, DEFAULT_LLM_MODEL, DEFAULT_LLM_PROVIDER, DEFAULT_LLM_TIMEOUT
from app.llm.client import ChatLLMClient, LLMConfig, LLMClientError


def main() -> None:
    config = LLMConfig(
        provider=DEFAULT_LLM_PROVIDER,
        model=DEFAULT_LLM_MODEL,
        base_url=DEFAULT_LLM_BASE_URL,
        api_key_env="GEMINI_API_KEY",
        timeout=DEFAULT_LLM_TIMEOUT,
        temperature=0.0,
        gemini_json_mode="plain",
        max_output_tokens=DEFAULT_LLM_MAX_OUTPUT_TOKENS,
    )
    client = ChatLLMClient(config)
    try:
        result = client.complete_json(
            "Return only JSON.",
            'Reply with exactly this JSON shape: {"ok": true, "provider": "gemini"}',
        )
    except LLMClientError as exc:
        print("Gemini check failed.")
        print(str(exc))
        print("\nFix checklist:")
        print("1. Copy .env.example to .env.")
        print("2. Put a NEW valid Gemini API key in GEMINI_API_KEY.")
        print("3. Keep GEMINI_DEVELOPER_API_FALLBACK=true.")
        print("4. If aiplatform still says API keys are unsupported, use an AI Studio Gemini key or OAuth/service-account credentials.")
        raise SystemExit(1) from exc

    print("Gemini check succeeded.")
    print(result)


if __name__ == "__main__":
    main()
