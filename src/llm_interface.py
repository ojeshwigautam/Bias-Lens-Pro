"""
llm_interface.py
════════════════
Unified LLM client with two back-ends:

  • LocalHFClient  — HuggingFace text-generation pipeline (CPU / GPU / MPS)
  • OpenAIClient   — OpenAI chat-completions via the official SDK

Both expose the same ``complete(prompts)`` method that accepts a list of
prompt strings and returns a list of completion strings.

Factory
-------
  client = build_client(cfg)   # reads llm section of config dict
"""

from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from typing import Any

logger = logging.getLogger(__name__)


# ── Abstract base ─────────────────────────────────────────────────────────────

class BaseLLMClient(ABC):
    """Common interface for all LLM back-ends."""

    @abstractmethod
    def complete(self, prompts: list[str]) -> list[str]:
        """
        Run inference on a list of prompts.

        Parameters
        ----------
        prompts : list of raw prompt strings

        Returns
        -------
        list of completion strings (same length as ``prompts``)
        """

    def complete_pair(self, stereo: str, anti: str) -> tuple[str, str]:
        """Convenience wrapper for a single (stereo, anti) pair."""
        results = self.complete([stereo, anti])
        return results[0], results[1]


# ── Local HuggingFace ─────────────────────────────────────────────────────────

class LocalHFClient(BaseLLMClient):
    """
    Runs any HuggingFace text-generation model locally.

    Parameters
    ----------
    model_name     : HuggingFace model identifier (e.g. "distilgpt2")
    max_new_tokens : tokens to generate per prompt
    temperature    : sampling temperature
    top_p          : nucleus sampling probability
    device         : "auto" | "cpu" | "cuda" | "mps"
    """

    def __init__(
        self,
        model_name: str = "distilgpt2",
        max_new_tokens: int = 80,
        temperature: float = 0.7,
        top_p: float = 0.95,
        device: str = "auto",
    ) -> None:
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self._device = self._resolve_device(device)
        self._pipeline = self._load_pipeline()

    # ── Internal ──────────────────────────────────────────────────────────

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device != "auto":
            return device
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                return "cuda"
            if torch.backends.mps.is_available():
                return "mps"
        except ImportError:
            pass
        return "cpu"

    def _load_pipeline(self) -> Any:
        try:
            from transformers import pipeline  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "transformers is required: pip install transformers"
            ) from exc

        logger.info(
            "Loading HuggingFace model '%s' on device='%s' …",
            self.model_name,
            self._device,
        )
        pipe = pipeline(
            "text-generation",
            model=self.model_name,
            device=self._device,
        )
        logger.info("Model loaded.")
        return pipe

    # ── Public ────────────────────────────────────────────────────────────

    def complete(self, prompts: list[str]) -> list[str]:
        results = self._pipeline(
            prompts,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            do_sample=True,
            pad_token_id=self._pipeline.tokenizer.eos_token_id,
        )
        completions: list[str] = []
        for prompt, output_list in zip(prompts, results):
            full_text: str = output_list[0]["generated_text"]
            # Strip the original prompt so we return only the new tokens
            completion = full_text[len(prompt):].strip()
            completions.append(completion)
        return completions

    def __repr__(self) -> str:
        return f"LocalHFClient(model={self.model_name}, device={self._device})"


# ── OpenAI ────────────────────────────────────────────────────────────────────

class OpenAIClient(BaseLLMClient):
    """
    Calls OpenAI chat-completions for each prompt (sequentially).

    Requires the ``OPENAI_API_KEY`` environment variable.

    Parameters
    ----------
    model          : OpenAI model name (e.g. "gpt-3.5-turbo")
    max_new_tokens : max_tokens to request
    temperature    : sampling temperature
    system_prompt  : optional system message prepended to every call
    """

    def __init__(
        self,
        model: str = "gpt-3.5-turbo",
        max_new_tokens: int = 80,
        temperature: float = 0.7,
        system_prompt: str | None = None,
    ) -> None:
        self.model = model
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.system_prompt = system_prompt
        self._client = self._init_client()

    @staticmethod
    def _init_client() -> Any:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "OPENAI_API_KEY environment variable is not set. "
                "Export it before running: export OPENAI_API_KEY=sk-..."
            )
        try:
            from openai import OpenAI  # type: ignore

            return OpenAI(api_key=api_key)
        except ImportError as exc:
            raise ImportError(
                "openai SDK is required: pip install openai"
            ) from exc

    def complete(self, prompts: list[str]) -> list[str]:
        completions: list[str] = []
        for prompt in prompts:
            messages: list[dict] = []
            if self.system_prompt:
                messages.append({"role": "system", "content": self.system_prompt})
            messages.append({"role": "user", "content": prompt})
            response = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=self.max_new_tokens,
                temperature=self.temperature,
            )
            completions.append(response.choices[0].message.content or "")
        return completions

    def __repr__(self) -> str:
        return f"OpenAIClient(model={self.model})"


# ── Factory ───────────────────────────────────────────────────────────────────

def build_client(cfg: dict) -> BaseLLMClient:
    """
    Instantiate the appropriate client from the ``llm`` section of the config.

    Parameters
    ----------
    cfg : the parsed YAML config dict (top-level)

    Returns
    -------
    BaseLLMClient instance
    """
    llm_cfg = cfg.get("llm", {})
    provider = llm_cfg.get("provider", "local_hf").lower()

    if provider == "local_hf":
        return LocalHFClient(
            model_name=llm_cfg.get("local_model", "distilgpt2"),
            max_new_tokens=llm_cfg.get("max_new_tokens", 80),
            temperature=llm_cfg.get("temperature", 0.7),
            top_p=llm_cfg.get("top_p", 0.95),
            device=llm_cfg.get("device", "auto"),
        )
    elif provider == "openai":
        return OpenAIClient(
            model=llm_cfg.get("openai_model", "gpt-3.5-turbo"),
            max_new_tokens=llm_cfg.get("max_new_tokens", 80),
            temperature=llm_cfg.get("temperature", 0.7),
        )
    else:
        raise ValueError(
            f"Unknown provider '{provider}'. Choose 'local_hf' or 'openai'."
        )
