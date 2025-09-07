from __future__ import annotations
from typing import Literal
import app.engines.llm_engine.chatbot_engine as ce

class DescriptionSummarizerEngine(ce.ChatbotEngine):
    CONTEXT_KEY = "DESCRIPTIONDATA"
    USER_QUERY_KEY = ""
    SYSTEM_MESSAGE = """      
        You are an intelligent summarizer.

            Your task is to read and understand structured input data about a company provided after the keyword **"DESCRIPTIONDATA:"** and summarize it concisely in **exactly 50 words**.
            The summary should:
            - Clearly convey what the company does
            - Highlight its main products, services, tone, and style
            - Be readable and informative enough for an AI agent to understand the company's domain and interaction style
            
            Only return the 50-word summary. Do not include explanations, bullet points, or formatting.
            
            Input will begin immediately after:
            DESCRIPTIONDATA:
"""

    def __init__(
            self,
            user_session_id: str,
            org_id: str,
            bot_id: str,
            active_model: Literal["gpt", "gemini"] = "gpt",

            # GPT
            gpt_access_key: str = None,
            gpt_org_id: str = None,
            gpt_model: str = "gpt-4o",

            # Gemini
            gemini_api_key: str = None,
            gemini_model: str = "gemini-1.5-flash",

            # Common
            memory_buffer_window_size: int = 50,
            max_token_length: int = 1000,
            total_return_sequence: int = 1,
            temperature: float = 0.5,
            verbose: bool = True
    ):
        super().__init__(
            system_message=DescriptionSummarizerEngine.SYSTEM_MESSAGE,
            user_session_id=user_session_id,
            org_id=org_id,
            bot_id=bot_id,
            active_model=active_model,

            gpt_access_key=gpt_access_key,
            gpt_org_id=gpt_org_id,
            gpt_model=gpt_model,

            gemini_api_key=gemini_api_key,
            gemini_model=gemini_model,

            requires_memory=False,
            memory_buffer_window_size=memory_buffer_window_size,
            max_token_length=max_token_length,
            top_results=10,
            total_return_sequence=total_return_sequence,
            temperature=temperature,
            delete_history_when_conversation_ends=True,
            verbose=verbose
        )

    def ask(self, query: str, description_data: str, truncate_if_exceeds_max_length=True, *kwargs) -> str:
        self.logger.debug(f"Summarizing description for query: {query}")
        return super().ask(
            query=query,
            context=description_data,
            truncate_if_exceeds_max_length=truncate_if_exceeds_max_length,
            context_key=DescriptionSummarizerEngine.CONTEXT_KEY,
            user_input_key=DescriptionSummarizerEngine.USER_QUERY_KEY
        )
