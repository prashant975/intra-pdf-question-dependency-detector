from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, Protocol


class JSONChatClient(Protocol):
    """Small protocol used by tests and the LLM dependency judge."""

    def complete_json(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        ...


@dataclass
class LLMConfig:
    """Configuration for the optional second-stage LLM reviewer.

    Supported providers:
    - ``gemini``: Google Gemini ``generateContent`` REST API.
    - ``openai-compatible``: APIs exposing ``/chat/completions``.
    - ``ollama``: local Ollama server exposing ``/api/chat``.
    - ``heuristic``: offline deterministic reviewer used by tests/demos.
    """

    provider: str = "gemini"
    model: str = "gemini-2.5-pro"
    base_url: str | None = None
    api_key_env: str | None = None
    temperature: float = 0.0
    timeout: int = 90
    gemini_auth_style: str | None = None  # query or header
    gemini_json_mode: str | None = None  # auto, response_mime_type, response_mime_type_snake, response_format, plain
    max_output_tokens: int = 700


class LLMClientError(RuntimeError):
    """Raised when the LLM reviewer cannot call or parse the configured model."""


class ChatLLMClient:
    """Minimal stdlib-only chat client returning parsed JSON.

    This avoids SDK-specific setup problems. The detector remains usable offline
    with deterministic parsing + embeddings; the LLM is called only when
    ``--llm-review`` is enabled.
    """

    GEMINI_PROVIDERS = {"gemini", "google", "google-gemini", "vertex", "vertex-ai", "vertex-gemini"}
    OPENAI_COMPATIBLE_PROVIDERS = {"openai", "openai-compatible", "openai_compatible"}

    def __init__(self, config: LLMConfig | None = None):
        self.config = config or LLMConfig()

    def complete_json(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        provider = self.config.provider.strip().lower().replace("_", "-")
        if provider in {item.replace("_", "-") for item in self.GEMINI_PROVIDERS}:
            content = self._complete_gemini(system_prompt, user_prompt)
        elif provider in {"openai", "openai-compatible"}:
            content = self._complete_openai_compatible(system_prompt, user_prompt)
        elif provider == "ollama":
            content = self._complete_ollama(system_prompt, user_prompt)
        else:
            raise LLMClientError(
                "llm provider must be one of: 'gemini', 'openai-compatible', 'ollama', or 'heuristic'"
            )

        return self._parse_json_object(content)

    # ------------------------------------------------------------------
    # Provider implementations
    # ------------------------------------------------------------------

    def _complete_gemini(self, system_prompt: str, user_prompt: str) -> str:
        """Call Google Gemini generateContent and return the model text.

        Supports the URL style shared by the user:
        https://aiplatform.googleapis.com/v1/publishers/google/models/{model}:generateContent?key=...

        Also supports the standard Gemini API URL:
        https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent
        """

        api_key_env = self.config.api_key_env or os.getenv("GEMINI_API_KEY_ENV") or "GEMINI_API_KEY"
        api_key = self._clean_secret(os.getenv(api_key_env, ""))
        if self._looks_placeholder_secret(api_key):
            raise LLMClientError(f"Gemini API key in {api_key_env!r} still looks like a placeholder. Paste your real key in .env.")
        if not api_key and not self._configured_gemini_url_contains_key():
            raise LLMClientError(f"Missing Gemini API key. Set {api_key_env!r} in your .env file.")

        headers = {"Content-Type": "application/json"}
        key_location = self._gemini_auth_style()
        if key_location in {"header", "x-goog-api-key", "x_goog_api_key"} and api_key:
            headers["x-goog-api-key"] = api_key

        json_mode = self._gemini_json_mode()
        payload_style = self._gemini_payload_style()
        if payload_style in {"simple", "curl"}:
            modes = ["simple"]
        elif json_mode == "auto":
            # Try the documented GenerateContent JSON mode first, then older/newer
            # variants, then plain, then a minimal curl-style body. This makes the
            # client tolerant of both Google AI and Vertex-style endpoints.
            modes = ["response_mime_type", "response_format", "response_mime_type_snake", "plain"]
            if payload_style == "auto":
                modes.append("simple")
        else:
            modes = [json_mode]

        errors: list[str] = []
        for url in self._candidate_gemini_urls(api_key=api_key):
            for mode in modes:
                payload = self._build_gemini_payload(system_prompt, user_prompt, mode)
                try:
                    data = self._post_json(url, payload, headers=headers)
                    return self._extract_gemini_text(data)
                except LLMClientError as exc:
                    message = str(exc)
                    errors.append(f"{self._safe_url_label(url)} {mode}: {message[:700]}")

                    # Retry payload modes for field/schema compatibility. Retry
                    # endpoint only when the configured aiplatform URL rejects
                    # API-key auth; the next URL is the standard Gemini Developer
                    # API endpoint.
                    if any(code in message for code in ["HTTP 400", "HTTP 404"]):
                        continue
                    if self._should_try_next_gemini_url(url, message):
                        break
                    raise LLMClientError("Gemini request failed. Attempts: " + " | ".join(errors)) from exc

        raise LLMClientError("Gemini request failed. Attempts: " + " | ".join(errors))

    def _build_gemini_payload(self, system_prompt: str, user_prompt: str, json_mode: str) -> Dict[str, Any]:
        if json_mode == "simple":
            combined_prompt = (
                f"{system_prompt.strip()}\n\n"
                "Return exactly one valid JSON object. Do not include Markdown.\n\n"
                f"{user_prompt.strip()}"
            )
            return {
                "contents": [
                    {
                        "role": "user",
                        "parts": [{"text": combined_prompt}],
                    }
                ]
            }

        generation_config: Dict[str, Any] = {
            "temperature": self.config.temperature,
            "maxOutputTokens": self.config.max_output_tokens,
        }

        if json_mode == "response_mime_type":
            generation_config.update(
                {
                    "responseMimeType": "application/json",
                    "responseSchema": self._gemini_dependency_schema(),
                }
            )
        elif json_mode == "response_mime_type_snake":
            generation_config.update(
                {
                    "response_mime_type": "application/json",
                    "response_schema": self._gemini_dependency_schema(),
                }
            )
        elif json_mode == "response_format":
            # Kept for compatibility with newer interaction-style APIs if a user
            # explicitly selects it. For generateContent, responseMimeType is the
            # recommended mode.
            generation_config.update(
                {
                    "responseFormat": [
                        {
                            "type": "text",
                            "mimeType": "application/json",
                            "schema": self._gemini_dependency_schema(),
                        }
                    ]
                }
            )
        elif json_mode == "plain":
            pass
        else:
            raise LLMClientError(
                "GEMINI_JSON_MODE must be auto, response_mime_type, response_mime_type_snake, response_format, plain, or simple"
            )

        return {
            "systemInstruction": {
                "parts": [{"text": system_prompt}],
            },
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": user_prompt}],
                }
            ],
            "generationConfig": generation_config,
        }

    @staticmethod
    def _gemini_dependency_schema() -> Dict[str, Any]:
        return {
            "type": "OBJECT",
            "properties": {
                "verdict": {
                    "type": "STRING",
                    "enum": ["strong_dependency", "possible_dependency", "same_topic_only", "unrelated"],
                },
                "direction": {
                    "type": "STRING",
                    "enum": ["source_to_target", "target_to_source", "bidirectional", "none"],
                },
                "confidence": {"type": "NUMBER"},
                "revised_risk_score": {"type": "NUMBER"},
                "rationale": {"type": "STRING"},
                "shared_clues": {"type": "ARRAY", "items": {"type": "STRING"}},
            },
            "required": ["verdict", "direction", "confidence", "revised_risk_score", "rationale", "shared_clues"],
        }

    @staticmethod
    def _extract_gemini_text(data: Dict[str, Any]) -> str:
        # GenerateContent response shape.
        try:
            parts = data["candidates"][0]["content"].get("parts", [])
            text_parts = [str(part.get("text", "")) for part in parts if isinstance(part, dict) and part.get("text")]
            if text_parts:
                return "\n".join(text_parts).strip()
        except Exception:
            pass

        # Interactions-style response shape, useful if the user switches to that
        # endpoint later.
        output_text = data.get("output_text") or data.get("outputText")
        if output_text:
            return str(output_text).strip()

        try:
            candidate = data["candidates"][0]
            finish_reason = candidate.get("finishReason") or candidate.get("finish_reason")
            safety = candidate.get("safetyRatings") or candidate.get("safety_ratings")
            raise LLMClientError(
                f"Gemini returned no text. finishReason={finish_reason}; safetyRatings={safety}; response={data}"
            )
        except LLMClientError:
            raise
        except Exception as exc:
            raise LLMClientError(f"Unexpected Gemini response shape: {data}") from exc

    def _complete_openai_compatible(self, system_prompt: str, user_prompt: str) -> str:
        base_url = (self.config.base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        api_key_env = self.config.api_key_env or "OPENAI_API_KEY"
        api_key = self._clean_secret(os.getenv(api_key_env, ""))

        is_local = "localhost" in base_url or "127.0.0.1" in base_url
        if not api_key and not is_local:
            raise LLMClientError(
                f"Missing API key. Set environment variable {api_key_env!r} "
                "or use --llm-provider ollama for a local model."
            )

        payload = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.config.temperature,
            "response_format": {"type": "json_object"},
        }
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        data = self._post_json(f"{base_url}/chat/completions", payload, headers=headers)
        try:
            return str(data["choices"][0]["message"]["content"])
        except Exception as exc:
            raise LLMClientError(f"Unexpected openai-compatible response shape: {data}") from exc

    def _complete_ollama(self, system_prompt: str, user_prompt: str) -> str:
        base_url = (self.config.base_url or os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434").rstrip("/")
        payload = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "format": "json",
            "options": {"temperature": self.config.temperature},
        }
        data = self._post_json(f"{base_url}/api/chat", payload, headers={"Content-Type": "application/json"})
        try:
            return str(data["message"]["content"])
        except Exception as exc:
            raise LLMClientError(f"Unexpected ollama response shape: {data}") from exc

    # ------------------------------------------------------------------
    # HTTP helpers
    # ------------------------------------------------------------------

    def _build_gemini_url(self, api_key: str) -> str:
        """Build a generateContent URL from flexible .env values.

        Supported base URL values include:
        - https://aiplatform.googleapis.com/v1
        - https://aiplatform.googleapis.com/v1/publishers/google/models
        - https://generativelanguage.googleapis.com/v1beta
        - https://generativelanguage.googleapis.com/v1beta/models
        - a full URL already ending in :generateContent
        """

        base_url = (
            self.config.base_url
            or os.getenv("GEMINI_BASE_URL")
            or os.getenv("GOOGLE_AI_BASE_URL")
            or "https://generativelanguage.googleapis.com/v1beta"
        ).strip().strip("'\"").rstrip("/")

        if ":generateContent" in base_url:
            url = base_url
        else:
            model = (self.config.model or os.getenv("GEMINI_MODEL") or "gemini-2.5-pro").strip().strip("/")
            model_path = self._normalise_gemini_model_path(base_url=base_url, model=model)
            url = f"{base_url}/{model_path}:generateContent"

        if self._gemini_auth_style() in {"header", "x-goog-api-key", "x_goog_api_key"}:
            return url

        parsed = urllib.parse.urlsplit(url)
        query = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
        if not any(key == "key" for key, _ in query):
            query.append(("key", api_key))
        return urllib.parse.urlunsplit(
            (parsed.scheme, parsed.netloc, parsed.path, urllib.parse.urlencode(query), parsed.fragment)
        )

    def _candidate_gemini_urls(self, api_key: str) -> list[str]:
        """Return primary URL plus safe Gemini API fallback URLs.

        Many users paste a Vertex/AI Platform style URL with ``?key=...``.
        Some Google endpoints reject API keys and require OAuth. When that exact
        error happens, this client automatically retries the standard Gemini
        Developer API endpoint using the same key.
        """

        urls = [self._build_gemini_url(api_key=api_key)]
        if not self._developer_api_fallback_enabled():
            return urls

        primary = urls[0]
        if "generativelanguage.googleapis.com" in primary:
            return urls
        if self._gemini_auth_style() in {"header", "x-goog-api-key", "x_goog_api_key"}:
            return urls

        model = (self.config.model or os.getenv("GEMINI_MODEL") or "gemini-2.5-pro").strip().strip("/")
        if model.startswith(("publishers/", "projects/")):
            model = model.split("/")[-1]
        for api_version in ("v1beta", "v1"):
            url = f"https://generativelanguage.googleapis.com/{api_version}/models/{model}:generateContent"
            parsed = urllib.parse.urlsplit(url)
            query = urllib.parse.urlencode({"key": api_key})
            candidate = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, query, parsed.fragment))
            if candidate not in urls:
                urls.append(candidate)
        return urls

    @staticmethod
    def _developer_api_fallback_enabled() -> bool:
        return os.getenv("GEMINI_DEVELOPER_API_FALLBACK", "true").strip().lower() not in {"0", "false", "no", "off"}

    @staticmethod
    def _should_try_next_gemini_url(url: str, message: str) -> bool:
        lowered = (message or "").lower()
        if "aiplatform.googleapis.com" not in url:
            return False
        return (
            "api keys are not supported" in lowered
            or "credentials_missing" in lowered
            or "expected oauth2" in lowered
            or "unauthenticated" in lowered
        )

    @staticmethod
    def _safe_url_label(url: str) -> str:
        parsed = urllib.parse.urlsplit(url)
        path = parsed.path
        if path.endswith(":generateContent"):
            path = path[:-len(":generateContent")] + ":generateContent"
        return f"{parsed.netloc}{path}"

    @staticmethod
    def _normalise_gemini_model_path(base_url: str, model: str) -> str:
        if model.startswith(("publishers/", "models/", "projects/")):
            return model
        if base_url.endswith("/models"):
            return model
        if "generativelanguage.googleapis.com" in base_url:
            return f"models/{model}"
        return f"publishers/google/models/{model}"

    def _configured_gemini_url_contains_key(self) -> bool:
        base_url = self.config.base_url or os.getenv("GEMINI_BASE_URL") or os.getenv("GOOGLE_AI_BASE_URL") or ""
        return "key=" in base_url

    @staticmethod
    def _looks_like_placeholder_key(api_key: str) -> bool:
        value = (api_key or "").strip().lower()
        return not value or "paste_your" in value or "your_" in value or value in {"changeme", "change-me", "none"}

    def _gemini_auth_style(self) -> str:
        return (
            self.config.gemini_auth_style
            or os.getenv("GEMINI_AUTH_STYLE")
            or os.getenv("GEMINI_API_KEY_LOCATION")
            or "query"
        ).strip().lower()

    def _gemini_json_mode(self) -> str:
        return (self.config.gemini_json_mode or os.getenv("GEMINI_JSON_MODE") or "auto").strip().lower()

    @staticmethod
    def _gemini_payload_style() -> str:
        value = os.getenv("GEMINI_PAYLOAD_STYLE", "auto").strip().lower()
        if value not in {"auto", "full", "structured", "simple", "curl"}:
            return "auto"
        if value in {"full", "structured"}:
            return "full"
        return value

    def _post_json(self, url: str, payload: Dict[str, Any], headers: Dict[str, str]) -> Dict[str, Any]:
        request = urllib.request.Request(
            url=url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise LLMClientError(f"LLM request failed with HTTP {exc.code}: {body[:1500]}") from exc
        except Exception as exc:
            raise LLMClientError(f"LLM request failed: {exc}") from exc

        try:
            return json.loads(body)
        except json.JSONDecodeError as exc:
            raise LLMClientError(f"LLM server did not return valid JSON: {body[:1000]}") from exc

    # ------------------------------------------------------------------
    # JSON cleanup
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_json_object(content: str) -> Dict[str, Any]:
        content = (content or "").strip()
        if not content:
            raise LLMClientError("LLM returned an empty response")

        # Gemini/OpenAI/Ollama can still wrap JSON in Markdown despite strict
        # instructions. Recover the first JSON object so reports do not fail.
        if content.startswith("```"):
            content = content.strip("`").strip()
            if content.lower().startswith("json"):
                content = content[4:].strip()

        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            start = content.find("{")
            end = content.rfind("}")
            if start == -1 or end == -1 or end <= start:
                raise LLMClientError(f"LLM response did not contain a JSON object: {content[:1000]}")
            parsed = json.loads(content[start : end + 1])

        if not isinstance(parsed, dict):
            raise LLMClientError(f"LLM response must be a JSON object, got: {type(parsed).__name__}")
        return parsed

    @staticmethod
    def _clean_secret(value: str) -> str:
        return (value or "").strip().strip("'\"")

    @staticmethod
    def _looks_placeholder_secret(value: str) -> bool:
        value = (value or "").strip().lower()
        return (
            not value
            or "paste_your" in value
            or "your_new" in value
            or "your_real" in value
            or value in {"changeme", "change_me", "your_api_key", "api_key_here"}
        )
