"""Gemini wrapper: one place for structured output, tool calling and fallback."""

from typing import TypeVar

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.tools import BaseTool
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

from .config import Settings

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """Neither the main nor the fallback model gave a usable response."""


class LLM:
    """The main model handles judgement and writing. The fallback model is several times
    faster, so it goes first for bulk labelling (fast=True). Each backs up the other."""

    def __init__(self, settings: Settings):
        self._models = [
            ChatGoogleGenerativeAI(
                model=name, google_api_key=settings.google_api_key, timeout=60, max_retries=2
            )
            for name in dict.fromkeys((settings.model, settings.fallback_model))
        ]

    def structured(
        self, schema: type[T], messages: list[BaseMessage], fast: bool = False
    ) -> T:
        """Return a validated instance of schema."""

        def call(model):
            result = model.with_structured_output(schema).invoke(messages)
            if not isinstance(result, schema):
                raise ValueError("no structured output returned")
            return result

        return self._first_success(call, fast)

    def call_tools(
        self, messages: list[BaseMessage], tools: list[BaseTool], required: bool
    ) -> AIMessage:
        """Let the model choose tool calls; required=True means it must make at least one."""
        choice = "any" if required else "auto"
        return self._first_success(
            lambda model: model.bind_tools(tools, tool_choice=choice).invoke(messages)
        )

    def _first_success(self, call, fast: bool = False):
        """Try each model twice, so one malformed reply does not end the run."""
        last: Exception | None = None
        for model in reversed(self._models) if fast else self._models:
            for _ in range(2):
                try:
                    return call(model)
                except Exception as exc:  # provider, parsing and validation errors all retry
                    last = exc
        raise LLMError(f"All models failed: {type(last).__name__}: {last}") from last
