from __future__ import annotations

from langchain_google_genai import ChatGoogleGenerativeAI
from .base_langchain_engine import BaseLangChainEngine

import contextlib


class GeminiModel(BaseLangChainEngine):
    """
    Gemini implementation of the base chat model
    """

    def __init__(self,
                 system_message: str,
                 api_key: str,
                 model: str = 'gemini-2.5-flash',
                 **kwargs):
        """
        Initialize a Gemini model with Google-specific parameters
        """
        super().__init__(system_message, **kwargs)

        self.api_key = api_key
        self.model = model

    def _create_llm(self) -> ChatGoogleGenerativeAI:
        """
        Create and return a ChatGoogleGenerativeAI instance
        """
        self.logger.debug(f"Creating Gemini model {self.model}")
        llm = ChatGoogleGenerativeAI(
            model=self.model,
            google_api_key=self.api_key,
            temperature=self.temperature,
            max_output_tokens=self.max_token_length
        )

        # Debug: Check what model was actually set
        self.logger.debug(f"LLM model attribute: {getattr(llm, 'model', 'Not found')}")

        return llm

    def _get_callback_manager(self):
        """
        Get callback manager for Gemini (using a simple context manager for now)
        Note: Gemini doesn't have the same detailed callback system as OpenAI
        """
        return contextlib.nullcontext(self._create_dummy_callback())

    def _create_dummy_callback(self):
        """
        Create a dummy callback object for Gemini
        Since Gemini doesn't provide detailed usage info like OpenAI
        """

        class DummyCallback:
            def __init__(self):
                self.total_tokens = 0
                self.total_cost = 0.0

        return DummyCallback()

    def _extract_usage_info(self, callback) -> tuple[int, float]:
        """
        Extract token and cost information from Gemini callback
        Note: Gemini API doesn't provide detailed usage info like OpenAI
        """
        # For now, we'll return 0 values since Gemini doesn't provide this info easily
        # You could implement a token counter here if needed
        self.logger.debug("--- Gemini usage info not available through callback")

        return 0, 0.0