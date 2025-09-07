from __future__ import annotations

import app.engines.llm_engine.chatbot_engine as ce
from typing import List, Literal


class ConversationHistoryRetrieverEngine(ce.ChatbotEngine):

    def __init__(
            self,
            user_session_id: str,
            org_id: str,
            bot_id: str,
            active_model: Literal["gpt", "gemini"] = "gpt",

            # GPT credentials
            gpt_access_key: str = None,
            gpt_org_id: str = None,
            gpt_model: str = "gpt-4o",

            # Gemini credentials
            gemini_api_key: str = None,
            gemini_model: str = "gemini-1.5-flash",

            # Redis
            redis_url: str = "redis://redis",
            redis_port: int = 6379,
            redis_ttl: int = 600,

            # Common parameters
            memory_buffer_window_size: int = 50,
            max_token_length: int = 1000,
            total_return_sequence: int = 1,
            temperature: float = 0.5,
            verbose: bool = True
    ):
        super().__init__(
            system_message="",
            user_session_id=user_session_id,
            org_id=org_id,
            bot_id=bot_id,
            active_model=active_model,

            # GPT-specific
            gpt_access_key=gpt_access_key,
            gpt_org_id=gpt_org_id,
            gpt_model=gpt_model,

            # Gemini-specific
            gemini_api_key=gemini_api_key,
            gemini_model=gemini_model,

            # Redis config
            redis_url=redis_url,
            redis_port=redis_port,
            redis_db=1,
            redis_ttl=redis_ttl,

            # Memory required for retrieving conversation
            requires_memory=True,
            memory_buffer_window_size=memory_buffer_window_size,
            max_token_length=max_token_length,
            total_return_sequence=total_return_sequence,
            temperature=temperature,
            delete_history_when_conversation_ends=True,
            verbose=verbose
        )

    def retrieve_conversation_history(self) -> List[dict[str, str]]:
        return super().retrieve_conversation_history()  # return only a conversation dict list
