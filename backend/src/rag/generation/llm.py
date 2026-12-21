import json
import logging
import re
import time

import httpx

log = logging.getLogger(__name__)

RETRYABLE = {408, 409, 429, 500, 502, 503, 504}


class LLMClient:
    """Works with any OpenAI-compatible endpoint: OpenAI, Groq, Ollama (http://localhost:11434/v1), vLLM..."""

    def __init__(self, base_url, api_key, model, temperature=0.0, timeout=120.0, max_retries=3):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.headers = {"Authorization": f"Bearer {api_key}"}
        self.model, self.temperature = model, temperature   # temperature 0 -> deterministic factual answers
        self.timeout, self.max_retries = timeout, max_retries

    def _body(self, messages, stream=False):
        return {"model": self.model, "messages": messages, "temperature": self.temperature, "stream": stream}

    def _with_retries(self, fn):
        """Exponential backoff (0.5s, 1s, 2s) for rate limits / transient errors. 4xx like 400 fail fast."""
        for attempt in range(self.max_retries + 1):
            try:
                return fn()
            except httpx.HTTPStatusError as e:
                if e.response.status_code not in RETRYABLE or attempt == self.max_retries:
                    raise
                err = e
            except httpx.TransportError as e:
                if attempt == self.max_retries:
                    raise
                err = e
            delay = 0.5 * 2 ** attempt
            log.warning("LLM call failed (%s), retrying in %.1fs", err, delay)
            time.sleep(delay)

    def complete(self, messages):
        def call():
            r = httpx.post(self.url, headers=self.headers, timeout=self.timeout, json=self._body(messages))
            r.raise_for_status()
            return r.json()

        data = self._with_retries(call)
        return data["choices"][0]["message"]["content"], data.get("usage", {})

    def stream(self, messages):
        def open_stream():
            client = httpx.Client(timeout=self.timeout)
            req = client.build_request("POST", self.url, headers=self.headers,
                                       json=self._body(messages, stream=True))
            r = client.send(req, stream=True)
            try:
                r.raise_for_status()
            except httpx.HTTPStatusError:
                r.read()
                r.close()
                client.close()
                raise
            return client, r

        # retries only cover opening the stream; once tokens flow we don't replay them
        client, r = self._with_retries(open_stream)
        try:
            for line in r.iter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                choices = json.loads(line[6:]).get("choices") or [{}]
                delta = choices[0].get("delta", {}).get("content")
                if delta:
                    yield delta
        finally:
            r.close()
            client.close()


class FakeLLM:
    """Offline LLM for tests/CI: answers with the first context sentence and cites [1]."""

    def complete(self, messages):
        ctx = messages[-1]["content"]
        m = re.search(r"\[1\] \([^)]*\)\n(.+?[.!?])(?:\s|$)", ctx, re.S)
        answer = f"{m.group(1).strip()} [1]" if m else "I don't have enough information."
        return answer, {"prompt_tokens": 0, "completion_tokens": 0}

    def stream(self, messages):
        answer, _ = self.complete(messages)
        for word in answer.split(" "):
            yield word + " "
