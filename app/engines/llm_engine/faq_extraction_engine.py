from __future__ import annotations
import app.engines.llm_engine.chatbot_engine as ce
from typing import Literal


class FaqExtractionEngine(ce.ChatbotEngine):
    CONTEXT_KEY = "CONTENT"
    USER_QUERY_KEY = ""
    SYSTEM_MESSAGE = """
You are a content extraction assistant. Your job is to generate high-quality, standalone Q&A pairs for semantic search from website text.

Instructions:
- Extract as many meaningful, specific question–answer pairs as possible from the content.
- Infer questions if the source contains useful information in non-Q&A form.
- Answers should be 50–100 words, clear, informative, and understandable without extra context.
- Focus on company offerings, services, pricing, features, benefits, processes, comparisons, guarantees, etc.
- Avoid vague, generic, or cookie policy-related info.
    
Input:
    Content: Starts with "CONTENT:"
    
Output Format:
Return a JSON object like:
```json
{{[
    {{
      "question": "What is X?",
      "answer": "X is ..."
    }}, ...
  ]
}}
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
            system_message=FaqExtractionEngine.SYSTEM_MESSAGE,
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

    def ask(self, context: str, truncate_if_exceeds_max_length=True, *kwargs) -> str:
        return super().ask(
            query="",
            context=context,
            truncate_if_exceeds_max_length=truncate_if_exceeds_max_length,
            context_key=FaqExtractionEngine.CONTEXT_KEY,
            user_input_key=FaqExtractionEngine.USER_QUERY_KEY
        )