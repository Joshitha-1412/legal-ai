"""Multi-provider LLM service using the current google-genai SDK with fallbacks."""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

try:
    from google import genai as google_genai

    HAS_GOOGLE_GENAI = True
except ImportError:
    google_genai = None
    HAS_GOOGLE_GENAI = False

# Current recommended Gemini models (legacy 1.5/2.0/2.5/gemini-pro are deprecated)
GEMINI_MODELS: Dict[str, Dict[str, str]] = {
    "gemini-helium": {
        "provider": "google",
        "label": "Gemini Helium",
        "role": "Default fast, token-efficient legal analysis & chat",
        "context_window": "1M tokens",
    },
    "gemini-4-neon": {
        "provider": "google",
        "label": "Gemini 4 Neon",
        "role": "Frontier-level fast contract reasoning",
        "context_window": "1M tokens",
    },
    "gemini-4-carbon": {
        "provider": "google",
        "label": "Gemini 4 Carbon",
        "role": "Deepest legal review & multi-clause auditing",
        "context_window": "1M tokens",
    },
    "gemini-3.5-flash-lite": {
        "provider": "google",
        "label": "Gemini 3.5 Flash-Lite",
        "role": "High-throughput extraction & JSON parsing",
        "context_window": "1M tokens",
    },
    "gemini-3.1-flash-lite": {
        "provider": "google",
        "label": "Gemini 3.1 Flash-Lite",
        "role": "Lightweight high-frequency queries",
        "context_window": "1M tokens",
    },
}

GEMINI_EMBEDDING_MODELS: List[str] = [
    "gemini-embedding-001",
    "gemini-embedding-2",
]

OPTIONAL_PROVIDER_MODELS: Dict[str, Dict[str, str]] = {
    "gpt-4.1-mini": {
        "provider": "openai",
        "label": "OpenAI GPT-4.1 Mini",
        "role": "Fast OpenAI fallback when OPENAI_API_KEY is configured",
        "env_key": "OPENAI_API_KEY",
    },
    "claude-sonnet-4-20250514": {
        "provider": "anthropic",
        "label": "Claude Sonnet 4",
        "role": "Anthropic legal reasoning when ANTHROPIC_API_KEY is configured",
        "env_key": "ANTHROPIC_API_KEY",
    },
    "llama-3.3-70b-versatile": {
        "provider": "groq",
        "label": "Llama 3.3 70B (Groq)",
        "role": "Low-latency open-weight LLM when GROQ_API_KEY is configured",
        "env_key": "GROQ_API_KEY",
    },
    "llama3.1": {
        "provider": "ollama",
        "label": "Ollama Local (llama3.1)",
        "role": "Local offline LLM when OLLAMA_BASE_URL is configured",
        "env_key": "OLLAMA_BASE_URL",
    },
}

GEMINI_FALLBACK_ORDER = [
    "gemini-helium",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-4-neon",
    "gemini-4-carbon",
]


def _extract_interaction_text(interaction: Any) -> Optional[str]:
    """Extract text from both google-genai >=3.x (output_text) and 1.x (outputs)."""
    if interaction is None:
        return None
    text = getattr(interaction, "output_text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()

    outputs = getattr(interaction, "outputs", None)
    if outputs:
        parts = []
        for item in outputs:
            item_text = getattr(item, "text", None)
            if isinstance(item_text, str) and item_text.strip():
                parts.append(item_text.strip())
        if parts:
            return "\n".join(parts)

    # generate_content fallback attribute
    cand_text = getattr(interaction, "text", None)
    if isinstance(cand_text, str) and cand_text.strip():
        return cand_text.strip()
    return None


class LLMService:
    """Unified gateway for Gemini (google-genai), optional LLM APIs, and ML fallback."""

    def __init__(self, gemini_api_key: Optional[str] = None, default_model: Optional[str] = None) -> None:
        self.gemini_api_key = (
            gemini_api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
            or ""
        ).strip()
        self.openai_api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        self.anthropic_api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        self.groq_api_key = os.environ.get("GROQ_API_KEY", "").strip()
        self.ollama_base_url = os.environ.get("OLLAMA_BASE_URL", "").strip().rstrip("/")

        self.default_model = (default_model or os.environ.get("GEMINI_MODEL") or "gemini-helium").strip()
        if self.default_model not in GEMINI_MODELS and self.default_model not in OPTIONAL_PROVIDER_MODELS:
            self.default_model = "gemini-helium"

        self.gemini_client = None
        if HAS_GOOGLE_GENAI and self.gemini_api_key:
            try:
                self.gemini_client = google_genai.Client(api_key=self.gemini_api_key)
                logger.info("Initialized google-genai Client (default model: %s)", self.default_model)
            except Exception as exc:
                logger.error("Failed initializing google-genai Client: %s", exc)
        elif not HAS_GOOGLE_GENAI:
            logger.warning("google-genai SDK not installed; LLM will use optional providers or ML fallback.")
        else:
            logger.warning("GEMINI_API_KEY not set; Gemini calls will use optional providers or ML fallback.")

    # ------------------------------------------------------------------
    # Provider helpers
    # ------------------------------------------------------------------
    def _call_gemini(self, prompt: str, model_name: str, system_instruction: Optional[str] = None) -> Optional[str]:
        if not self.gemini_client:
            return None

        # 1) Modern Interactions API
        try:
            kwargs: Dict[str, Any] = {"model": model_name, "input": prompt}
            if system_instruction:
                kwargs["system_instruction"] = system_instruction
            interaction = self.gemini_client.interactions.create(**kwargs)
            text = _extract_interaction_text(interaction)
            if text:
                return text
        except Exception as exc:
            logger.warning("Gemini interactions.create failed for %s: %s", model_name, exc)

        # 2) Fallback to client.models.generate_content (same google-genai SDK)
        try:
            contents = f"{system_instruction}\n\n{prompt}" if system_instruction else prompt
            resp = self.gemini_client.models.generate_content(model=model_name, contents=contents)
            text = _extract_interaction_text(resp)
            if text:
                return text
        except Exception as exc:
            logger.warning("Gemini models.generate_content failed for %s: %s", model_name, exc)

        return None

    def _http_json_post(self, url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout: int = 30) -> Optional[Dict[str, Any]]:
        try:
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError) as exc:
            logger.warning("HTTP LLM call failed (%s): %s", url, exc)
            return None

    def _call_openai(self, prompt: str, model_name: str = "gpt-4.1-mini", system_instruction: Optional[str] = None) -> Optional[str]:
        if not self.openai_api_key:
            return None
        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})
        res = self._http_json_post(
            "https://api.openai.com/v1/chat/completions",
            {"Content-Type": "application/json", "Authorization": f"Bearer {self.openai_api_key}"},
            {"model": model_name, "messages": messages},
        )
        try:
            return res["choices"][0]["message"]["content"].strip() if res else None
        except (KeyError, IndexError, TypeError):
            return None

    def _call_groq(self, prompt: str, model_name: str = "llama-3.3-70b-versatile", system_instruction: Optional[str] = None) -> Optional[str]:
        if not self.groq_api_key:
            return None
        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})
        res = self._http_json_post(
            "https://api.groq.com/openai/v1/chat/completions",
            {"Content-Type": "application/json", "Authorization": f"Bearer {self.groq_api_key}"},
            {"model": model_name, "messages": messages},
        )
        try:
            return res["choices"][0]["message"]["content"].strip() if res else None
        except (KeyError, IndexError, TypeError):
            return None

    def _call_anthropic(self, prompt: str, model_name: str = "claude-sonnet-4-20250514", system_instruction: Optional[str] = None) -> Optional[str]:
        if not self.anthropic_api_key:
            return None
        payload: Dict[str, Any] = {
            "model": model_name,
            "max_tokens": 1200,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system_instruction:
            payload["system"] = system_instruction
        res = self._http_json_post(
            "https://api.anthropic.com/v1/messages",
            {
                "Content-Type": "application/json",
                "x-api-key": self.anthropic_api_key,
                "anthropic-version": "2023-06-01",
            },
            payload,
        )
        try:
            return res["content"][0]["text"].strip() if res else None
        except (KeyError, IndexError, TypeError):
            return None

    def _call_ollama(self, prompt: str, model_name: str = "llama3.1", system_instruction: Optional[str] = None) -> Optional[str]:
        if not self.ollama_base_url:
            return None
        full_prompt = f"{system_instruction}\n\n{prompt}" if system_instruction else prompt
        res = self._http_json_post(
            f"{self.ollama_base_url}/api/generate",
            {"Content-Type": "application/json"},
            {"model": model_name, "prompt": full_prompt, "stream": False},
        )
        return res.get("response", "").strip() if isinstance(res, dict) and res.get("response") else None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def set_default_model(self, model_name: str) -> bool:
        if model_name in GEMINI_MODELS or model_name in OPTIONAL_PROVIDER_MODELS:
            self.default_model = model_name
            return True
        return False

    def get_available_models(self) -> Dict[str, Any]:
        models: List[Dict[str, Any]] = []
        for mid, meta in GEMINI_MODELS.items():
            models.append({
                "id": mid,
                "provider": meta["provider"],
                "label": meta["label"],
                "role": meta["role"],
                "context_window": meta["context_window"],
                "configured": bool(self.gemini_client),
                "is_default": mid == self.default_model,
            })
        for mid, meta in OPTIONAL_PROVIDER_MODELS.items():
            configured = bool(
                (meta["provider"] == "openai" and self.openai_api_key)
                or (meta["provider"] == "anthropic" and self.anthropic_api_key)
                or (meta["provider"] == "groq" and self.groq_api_key)
                or (meta["provider"] == "ollama" and self.ollama_base_url)
            )
            models.append({
                "id": mid,
                "provider": meta["provider"],
                "label": meta["label"],
                "role": meta["role"],
                "configured": configured,
                "is_default": mid == self.default_model,
            })

        return {
            "default_model": self.default_model,
            "sdk_installed": HAS_GOOGLE_GENAI,
            "embedding_models": GEMINI_EMBEDDING_MODELS,
            "providers": {
                "google_gemini": bool(self.gemini_client),
                "openai": bool(self.openai_api_key),
                "anthropic": bool(self.anthropic_api_key),
                "groq": bool(self.groq_api_key),
                "ollama": bool(self.ollama_base_url),
                "ml_fallback": True,
            },
            "models": models,
        }

    def generate(
        self,
        prompt: str,
        model: Optional[str] = None,
        system_instruction: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Call requested LLM with automatic provider fallback."""
        requested = model or self.default_model

        # Try explicit optional provider if selected
        if requested in OPTIONAL_PROVIDER_MODELS:
            prov = OPTIONAL_PROVIDER_MODELS[requested]["provider"]
            fn = {
                "openai": self._call_openai,
                "anthropic": self._call_anthropic,
                "groq": self._call_groq,
                "ollama": self._call_ollama,
            }.get(prov)
            if fn:
                text = fn(prompt, requested, system_instruction)
                if text:
                    return {"success": True, "text": text, "model": requested, "provider": prov}

        # Try Gemini chain
        if self.gemini_client:
            candidates = [requested] if requested in GEMINI_MODELS else []
            for m in GEMINI_FALLBACK_ORDER:
                if m not in candidates:
                    candidates.append(m)
            for candidate in candidates:
                text = self._call_gemini(prompt, candidate, system_instruction)
                if text:
                    return {"success": True, "text": text, "model": candidate, "provider": "google"}

        # Try remaining configured optional providers
        for model_id, meta in OPTIONAL_PROVIDER_MODELS.items():
            prov = meta["provider"]
            if prov == "openai" and self.openai_api_key:
                text = self._call_openai(prompt, model_id, system_instruction)
            elif prov == "anthropic" and self.anthropic_api_key:
                text = self._call_anthropic(prompt, model_id, system_instruction)
            elif prov == "groq" and self.groq_api_key:
                text = self._call_groq(prompt, model_id, system_instruction)
            elif prov == "ollama" and self.ollama_base_url:
                text = self._call_ollama(prompt, model_id, system_instruction)
            else:
                text = None
            if text:
                return {"success": True, "text": text, "model": model_id, "provider": prov}

        return {
            "success": False,
            "error": "No configured LLM provider responded",
            "model": "ml-fallback",
            "provider": "local-ml",
        }

    def embed(self, text: str, model: str = "gemini-embedding-001") -> Dict[str, Any]:
        """Generate text embeddings via Gemini embedding model when configured."""
        if not self.gemini_client or not text.strip():
            return {"success": False, "error": "Gemini client not configured for embeddings"}
        for candidate in [model] + [m for m in GEMINI_EMBEDDING_MODELS if m != model]:
            try:
                res = self.gemini_client.models.embed_content(model=candidate, contents=text[:8000])
                embeddings = getattr(res, "embeddings", None)
                if embeddings and len(embeddings) > 0:
                    values = list(getattr(embeddings[0], "values", []))
                    return {
                        "success": True,
                        "model": candidate,
                        "dimensions": len(values),
                        "embedding": values,
                    }
            except Exception as exc:
                logger.warning("Embedding failed for %s: %s", candidate, exc)
        return {"success": False, "error": "Embedding generation failed"}

    def get_health(self) -> Dict[str, Any]:
        return {
            "gemini_configured": bool(self.gemini_client),
            "default_model": self.default_model,
            "sdk": "google-genai" if HAS_GOOGLE_GENAI else "missing",
            "active_providers": [
                name
                for name, enabled in {
                    "google_gemini": bool(self.gemini_client),
                    "openai": bool(self.openai_api_key),
                    "anthropic": bool(self.anthropic_api_key),
                    "groq": bool(self.groq_api_key),
                    "ollama": bool(self.ollama_base_url),
                }.items()
                if enabled
            ],
        }
