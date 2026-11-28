import logging
import time

import requests

from config import settings

logger = logging.getLogger(__name__)


class LLM:
    """
    Chat with a model served by Ollama through its native /api/chat endpoint.
    The native API (not the OpenAI-compatible /v1) is used because it accepts `num_ctx`,
    so long prompts with several chunks are not silently truncated.
    """

    def __init__(
        self,
        base_url: str = settings.llm_base_url,
        model: str = settings.llm_model,
        num_ctx: int = settings.llm_num_ctx,
        max_tokens: int = settings.llm_max_tokens,
        temperature: float = settings.llm_temperature,
        timeout_s: int = settings.llm_timeout_s,
    ):
        self.url = f"{base_url.rstrip('/')}/api/chat"
        self.model = model
        self.options = {"num_ctx": num_ctx, "num_predict": max_tokens, "temperature": temperature}
        self.timeout_s = timeout_s
        self.session = requests.Session()  # reuses the HTTP connection between calls

    def chat(self, messages: list[dict]) -> dict:
        """
        Send [{"role": ..., "content": ...}, ...] and return the reply text, token counts
        and latency.
        """
        start = time.perf_counter()
        response = self.session.post(
            self.url,
            json={
                "model": self.model,
                "messages": messages,
                "options": self.options,
                "stream": False,
            },
            timeout=self.timeout_s,
        )
        response.raise_for_status()
        data = response.json()

        usage = {
            "prompt_tokens": data.get("prompt_eval_count", 0),
            "completion_tokens": data.get("eval_count", 0),
        }
        if usage["prompt_tokens"] + self.options["num_predict"] > self.options["num_ctx"]:
            logger.warning(
                "Prompt used %d of %d tokens, leaving less than %d for the answer; "
                "the prompt may have been truncated or the answer cut short",
                usage["prompt_tokens"],
                self.options["num_ctx"],
                self.options["num_predict"],
            )
        if data.get("done_reason") == "length":
            logger.warning("Answer stopped at the %d-token limit", self.options["num_predict"])

        return {
            "text": data["message"]["content"].strip(),
            "usage": usage,
            "latency_s": round(time.perf_counter() - start, 3),
        }
