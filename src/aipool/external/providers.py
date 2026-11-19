"""Provider esterni: ricevono il body OpenAI chat completions del gateway e restituiscono una risposta nello
stesso formato, cosi' per le app un modello esterno e' indistinguibile da uno locale.

- anthropic: SDK ufficiale `anthropic` (Messages API), con traduzione OpenAI <-> Anthropic.
- openai: qualsiasi endpoint compatibile OpenAI chat completions (OpenAI e altri), via HTTP.
"""
from __future__ import annotations

import os

import httpx

from aipool.common.config import ExternalCfg


class ProviderError(RuntimeError):
    """Errore restituito dal provider: il task fallisce con questo messaggio."""


# ------------------------------------------------------------------ anthropic
FINISH = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length", "pause_turn": "stop"}


def _content_to_anthropic(content):
    if isinstance(content, str):
        return content
    blocks = []
    for part in content:
        kind = part.get("type")
        if kind == "text":
            blocks.append({"type": "text", "text": part["text"]})
        elif kind == "image_url":
            url = part["image_url"]["url"] if isinstance(part["image_url"], dict) else part["image_url"]
            if url.startswith("data:"):
                header, data = url.split(",", 1)            # data:image/png;base64,....
                media_type = header[5:].split(";")[0]
                blocks.append({"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}})
            else:
                blocks.append({"type": "image", "source": {"type": "url", "url": url}})
        else:
            raise ProviderError(f"contenuto di tipo '{kind}' non supportato verso Anthropic")
    return blocks


def to_anthropic(payload: dict, ec: ExternalCfg) -> dict:
    """Body OpenAI chat completions -> parametri di messages.create."""
    if payload.get("tools") or payload.get("functions"):
        raise ProviderError("tool/function calling non supportato dal pool per i provider esterni")
    system, messages = [], []
    for msg in payload.get("messages", []):
        if msg["role"] == "system":  # in OpenAI e' un messaggio, in Anthropic un parametro a parte
            content = msg["content"]
            system.append(content if isinstance(content, str)
                          else "".join(p.get("text", "") for p in content if p.get("type") == "text"))
        else:
            messages.append({"role": msg["role"], "content": _content_to_anthropic(msg["content"])})
    params = {
        "model": ec.model,
        "max_tokens": payload.get("max_tokens") or payload.get("max_completion_tokens") or ec.max_tokens,
        "messages": messages,
    }
    if system:
        params["system"] = "\n\n".join(system)
    stop = payload.get("stop")
    if stop:
        params["stop_sequences"] = [stop] if isinstance(stop, str) else list(stop)
    if ec.effort:
        params["output_config"] = {"effort": ec.effort}
    # temperature / top_p non vengono inoltrati: sui modelli Claude attuali i parametri di sampling danno 400
    return params


def from_anthropic(resp) -> dict:
    """Risposta Messages API -> formato OpenAI chat completions."""
    text = "".join(b.text for b in resp.content if b.type == "text")
    usage = resp.usage
    return {
        "id": resp.id,
        "object": "chat.completion",
        "model": resp.model,
        "provider": "anthropic",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                     "finish_reason": FINISH.get(resp.stop_reason, "stop")}],
        "usage": {"prompt_tokens": usage.input_tokens, "completion_tokens": usage.output_tokens,
                  "total_tokens": usage.input_tokens + usage.output_tokens},
    }


class AnthropicProvider:
    def __init__(self, ec: ExternalCfg):
        import anthropic  # import qui: serve solo se e' configurato un modello Claude

        self.anthropic, self.ec = anthropic, ec
        kwargs = {"api_key": os.environ[ec.api_key_env], "timeout": ec.timeout_s}
        if ec.base_url:
            kwargs["base_url"] = ec.base_url
        self.client = anthropic.AsyncAnthropic(**kwargs)

    async def chat(self, payload: dict) -> dict:
        a = self.anthropic
        try:
            # fallback lato server: se il modello rifiuta la richiesta, l'API la riesegue su un modello adatto
            resp = await self.client.beta.messages.create(
                **to_anthropic(payload, self.ec),
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except a.RateLimitError as e:
            raise ProviderError(f"Anthropic: limite di richieste raggiunto (riprovare dopo "
                                f"{e.response.headers.get('retry-after', '?')} s)") from e
        except a.APIStatusError as e:
            raise ProviderError(f"Anthropic {e.status_code}: {e.message}") from e
        except a.APIConnectionError as e:
            raise ProviderError(f"Anthropic non raggiungibile: {e}") from e
        if resp.stop_reason == "refusal":
            cat = resp.stop_details.category if resp.stop_details else None
            raise ProviderError(f"richiesta rifiutata dal modello (categoria: {cat})")
        return from_anthropic(resp)

    async def aclose(self):
        await self.client.close()


# --------------------------------------------------------------------- openai
class OpenAICompatibleProvider:
    def __init__(self, ec: ExternalCfg):
        self.ec = ec
        self.http = httpx.AsyncClient(timeout=ec.timeout_s,
                                      headers={"Authorization": f"Bearer {os.environ[ec.api_key_env]}"})

    async def chat(self, payload: dict) -> dict:
        body = {**payload, "model": self.ec.model, "stream": False}
        body.setdefault("max_tokens", self.ec.max_tokens)
        try:
            resp = await self.http.post(f"{self.ec.base_url.rstrip('/')}/chat/completions", json=body)
        except httpx.HTTPError as e:
            raise ProviderError(f"provider non raggiungibile: {e}") from e
        if resp.status_code != 200:
            raise ProviderError(f"provider {resp.status_code}: {resp.text[:500]}")
        return resp.json()

    async def aclose(self):
        await self.http.aclose()


def build_provider(ec: ExternalCfg):
    if ec.api_key_env not in os.environ:
        raise ProviderError(f"chiave API mancante: variabile {ec.api_key_env} non impostata (file .secrets)")
    return AnthropicProvider(ec) if ec.provider == "anthropic" else OpenAICompatibleProvider(ec)
