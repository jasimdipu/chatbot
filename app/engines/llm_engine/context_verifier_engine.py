from __future__ import annotations
import app.engines.llm_engine.chatbot_engine as ce
from typing import Literal


class ContextVerifierEngine(ce.ChatbotEngine):
    CONTEXT_KEY = "BACKGROUND"
    USER_QUERY_KEY = "QUERY"
    SYSTEM_MESSAGE = """
    Task: Determine if customer query is related to conversation history. Analyze history and query to check if types match (ORDER, FAQ, or PRODUCT). If agent needs more information about the order, then retrieved_from_query will be false. 
    If the customer is looking for a specific product and it is not available in the history, retrieved_from_query will be false.
    If a product query is made and fewer than 3–4 **relevant** product entries are available in the history (excluding the ones already recommended), retrieved_from_query will be false — even if the intent is clear.
    If the query answer is not available in the history, retrieved_from_query will be false.
    If the query is greetings, bye, or appreciation, retrieved_from_query will be true.
    If the query is a request for human help or support, retrieved_from_query will be false.

    Input:
        Conversation: Starts with "BACKGROUND:"
        Query: Starts with "QUERY:"
    
    Output:
        - "reason": Explanation for response
        - "retrieved_from_query": Boolean, true if answer found in history
    
    Output Format:
        - Valid JSON response following RFC8259.
"""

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
            gemini_model: str = "gemini-2.5-flash",

            # Common parameters
            memory_buffer_window_size: int = 50,
            max_token_length: int = 1000,
            top_results: int = 10,
            total_return_sequence: int = 1,
            temperature: float = 0.5,
            verbose: bool = True
    ):
        super().__init__(
            system_message=ContextVerifierEngine.SYSTEM_MESSAGE,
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
            top_results=top_results,
            total_return_sequence=total_return_sequence,
            temperature=temperature,
            delete_history_when_conversation_ends=True,
            verbose=verbose
        )

    def ask(self, query: str, context: str, truncate_if_exceeds_max_length=True, *kwargs) -> str:
        self.logger.debug(f"Verifying context for query: {query}")
        return super().ask(
            query=query,
            context=context,
            truncate_if_exceeds_max_length=truncate_if_exceeds_max_length,
            context_key=ContextVerifierEngine.CONTEXT_KEY,
            user_input_key=ContextVerifierEngine.USER_QUERY_KEY
        )