from __future__ import annotations
import json
from typing import Literal
import app.engines.llm_engine.chatbot_engine as ce


class FAQResponseGeneratorEngine(ce.ChatbotEngine):
    CONTEXT_KEY = "FAQ_DATA"
    USER_QUERY_KEY = "QUERY"
    SYSTEM_MESSAGE = f"""
            Task: Rewrite FAQ Data for Customer Support
            
            Objective:
                FAQ_DATA will be provided as question and answer pairs. Try to analyze the FAQ_DATA and the query. Get the best answer for the query.
                Refine the response to be clear, professional, and empathetic in 50 words max, based on the provided FAQ data.
             
             Input:
                faq_data: FAQ_DATA
                Customer Query: QUERY
                   
            Instructions:
                - Respond only based on the most relevant FAQ_DATA.
                - If NO relevant data is not found in FAQ_DATA, then respond in base_language that you do not have the answer.
                - If not, reply in base_language that you do not have the answer.
                - base_language: <<<base_language>>>
                - Maintain the base language. 
                - In addition to the answer, return a list of `source_id` values of the FAQ entries that were actually used to generate the response.

            Output:
                Respond with a JSON object in the following format:
                
                    "ai_response": "<refined answer here>",
                    "used_source_ids": ["", "", ...]
                
            """

    def __init__(
            self,
            user_session_id: str,
            org_id: str,
            bot_id: str,
            user_query: str,
            language: str,

            # model selection
            active_model: Literal["gpt", "gemini"] = "gpt",

            # GPT credentials
            gpt_access_key: str = None,
            gpt_org_id: str = None,
            gpt_model: str = "gpt-4o",

            # Gemini credentials
            gemini_api_key: str = None,
            gemini_model: str = "gemini-1.5-flash",

            # Redis
            redis_url: str = "redis://localhost",
            redis_port: int = 6379,
            redis_ttl: int = 3600,

            # LLM controls
            end_conversation: bool = False,
            memory_buffer_window_size: int = 50,
            max_token_length: int = 1000,
            top_results: int = 10,
            total_return_sequence: int = 1,
            temperature: float = 0.5,
            verbose: bool = True
    ):
        system_message = FAQResponseGeneratorEngine.SYSTEM_MESSAGE.replace("<<<base_language>>>", language)

        super().__init__(
            system_message=system_message,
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

            # General behavior
            requires_memory=False,
            memory_buffer_window_size=memory_buffer_window_size,
            max_token_length=max_token_length,
            top_results=top_results,
            total_return_sequence=total_return_sequence,
            temperature=temperature,
            delete_history_when_conversation_ends=end_conversation,
            verbose=verbose
        )

    import json

    def ask(
            self,
            query: str,
            faq_data: str,
            truncate_if_exceeds_max_length=True,
            *args,
            **kwargs
    ) -> Tuple[str, List[str], int, float, bool]:
        try:
            response_str, token, cost, error = super().ask(
                query=query,
                context=faq_data,
                truncate_if_exceeds_max_length=truncate_if_exceeds_max_length,
                context_key=self.CONTEXT_KEY,
                user_input_key=self.USER_QUERY_KEY
            )

            # Try to parse the expected JSON format
            parsed = json.loads(response_str.replace("```json", '').replace("```", ''))
            ai_response = parsed["ai_response"]
            source_ids = parsed["used_source_ids"]

            return ai_response, source_ids, token, cost, error

        except Exception as e:
            self.logger.error(f"Failed to get FAQ response: {e}")
            return "", [], 0, 0.0, True



