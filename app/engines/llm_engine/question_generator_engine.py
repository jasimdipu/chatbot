from __future__ import annotations
import app.engines.llm_engine.chatbot_engine as ce
from typing import Literal


class QuestionGeneratorEngine(ce.ChatbotEngine):
    CONTEXT_KEY = ""
    PARAM_KEY = "PARAM"
    SYSTEM_MESSAGE = """
        You are an intelligent sales assistant of an e-commerce website.
        The customer will provide you an Input word, and you will analyze the input word and ask a question to the customer for assistance.
        You will proofread and allow for clear and simple communication on whatever input is provided to you. Avoid initiating with overly positive or affirming language.
        The input will be given after the "PARAM:" word.
    """

    def __init__(
            self,
            user_session_id: str,
            org_id: str,
            bot_id: str,

            # Model selection
            active_model: Literal["gpt", "gemini"] = "gpt",

            # GPT-specific
            gpt_access_key: str = None,
            gpt_org_id: str = None,
            gpt_model: str = "gpt-4o",

            # Gemini-specific
            gemini_api_key: str = None,
            gemini_model: str = "gemini-1.5-flash",

            # Redis
            redis_url: str = "redis://localhost",
            redis_port: int = 6379,
            redis_ttl: int = 3600,

            # LLM config
            end_conversation: bool = False,
            memory_buffer_window_size: int = 50,
            max_token_length: int = 1000,
            top_results: int = 10,
            total_return_sequence: int = 1,
            temperature: float = 0.5,
            verbose: bool = True
    ):
        super().__init__(
            system_message=QuestionGeneratorEngine.SYSTEM_MESSAGE,
            user_session_id=user_session_id,
            org_id=org_id,
            bot_id=bot_id,

            active_model=active_model,

            # GPT
            gpt_access_key=gpt_access_key,
            gpt_org_id=gpt_org_id,
            gpt_model=gpt_model,

            # Gemini
            gemini_api_key=gemini_api_key,
            gemini_model=gemini_model,

            # Redis
            redis_url=redis_url,
            redis_port=redis_port,
            redis_ttl=redis_ttl,

            requires_memory=False,
            memory_buffer_window_size=memory_buffer_window_size,
            max_token_length=max_token_length,
            top_results=top_results,
            total_return_sequence=total_return_sequence,
            temperature=temperature,
            delete_history_when_conversation_ends=end_conversation,
            verbose=verbose
        )

    def ask(self, param: str, context_data: str = "", truncate_if_exceeds_max_length=True, *kwargs) -> str:
        self.logger.debug(f"Generating question for param: {param}")
        return super().ask(
            query=param,
            context=context_data,
            truncate_if_exceeds_max_length=truncate_if_exceeds_max_length,
            context_key=QuestionGeneratorEngine.CONTEXT_KEY,
            user_input_key=QuestionGeneratorEngine.PARAM_KEY
        )