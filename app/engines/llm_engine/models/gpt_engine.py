from __future__ import annotations

from langchain_openai import ChatOpenAI
from langchain_community.callbacks.manager import get_openai_callback
from .base_langchain_engine import BaseLangChainEngine


class GPTModel(BaseLangChainEngine):
    """
    GPT implementation of the base chat model
    """

    def __init__(self,
                 system_message: str,
                 access_key: str,
                 org_id: str,
                 model: str = 'gpt-5',
                 use_reasoning: bool = False,
                 **kwargs):
        """
        Initialize GPT model with OpenAI-specific parameters
        """
        super().__init__(system_message, **kwargs)

        self.access_key = access_key
        self.org_id = org_id
        self.model = model
        self.use_reasoning = use_reasoning

    def _create_llm(self) -> ChatOpenAI:
        """
        Create and return a ChatOpenAI instance
        """
        self.logger.debug(f"Creating GPT model {self.model}")

        # Base parameters - different for GPT-5
        if self.model.startswith('gpt-5'):
            # GPT-5 specific parameters
            llm_params = {
                'model': self.model,
                'openai_api_key': self.access_key,
                'openai_organization': self.org_id,
                'output_version': "responses/v1"
            }

            # For GPT-5, increase max_tokens to prevent truncation
            if self.max_token_length:
                # GPT-5 might need higher token limits to avoid truncation
                adjusted_max_tokens = max(self.max_token_length, 2000)  # Minimum 2000 tokens
                llm_params['max_tokens'] = adjusted_max_tokens
                self.logger.info(f"GPT-5 max_tokens set to {adjusted_max_tokens} {self.max_token_length}")

            # Add reasoning if requested and supported
            if self.use_reasoning:
                llm_params['reasoning'] = {
                    "effort": "medium",
                    "summary": "auto"
                }
                self.logger.info("GPT-5 reasoning enabled")

        else:
            # Traditional GPT models (gpt-4, gpt-4o, etc.)
            llm_params = {
                'temperature': self.temperature,
                'model': self.model,
                'openai_api_key': self.access_key,
                'openai_organization': self.org_id,
                'max_tokens': self.max_token_length
            }

        return ChatOpenAI(**llm_params)

    def _get_callback_manager(self):
        """
        Get OpenAI callback manager for tracking usage
        """
        return get_openai_callback()

    def _extract_usage_info(self, callback) -> tuple[int, float]:
        """
        Extract token and cost information from OpenAI callback
        """
        self.logger.debug(f"--- Total Tokens: {callback.total_tokens}")
        self.logger.debug(f"--- Prompt Tokens: {callback.prompt_tokens}")
        self.logger.debug(f"--- Completion Tokens: {callback.completion_tokens}")
        self.logger.debug(f"--- Total Cost (USD): ${callback.total_cost}")

        return callback.total_tokens, callback.total_cost

    def enable_web_search(self):
        """
        Enable web search tools for GPT-5 (if supported)
        """
        if self.model.startswith('gpt-5'):
            try:
                web_tool = {"type": "web_search_preview"}
                self.llm = self.llm.bind_tools([web_tool])
                self.logger.info("Web search enabled for GPT-5")
            except Exception as e:
                self.logger.warning(f"Could not enable web search: {e}")
        else:
            self.logger.warning("Web search only supported for GPT-5 models")

    def enable_code_interpreter(self):
        """
        Enable code interpreter for GPT-5 (if supported)
        """
        if self.model.startswith('gpt-5'):
            try:
                code_tool = {
                    "type": "code_interpreter",
                    "container": {"type": "auto"}
                }
                self.llm = self.llm.bind_tools([code_tool])
                self.logger.info("Code interpreter enabled for GPT-5")
            except Exception as e:
                self.logger.warning(f"Could not enable code interpreter: {e}")
        else:
            self.logger.warning("Code interpreter only supported for GPT-5 models")