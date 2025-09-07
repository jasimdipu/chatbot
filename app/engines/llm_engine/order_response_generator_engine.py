from __future__ import annotations
import app.engines.llm_engine.chatbot_engine as ce
from typing import Literal


class OrderResponseGeneratorEngine(ce.ChatbotEngine):
    CONTEXT_KEY = "CONTEXT"
    USER_QUERY_KEY = "QUERY"
    SYSTEM_MESSAGE = """
    Role:
    Expert in Analyzing Context

    Task Description:
        Analyze the context provided, which includes customer order details encompassing product details, shipment details, address, tracking URL, and a list of status history with the latest status first. Reply to the customer query in a concise statement of maximum 100 words in the specified language. Follow the guidelines strictly.
    
    Language:
        Always reply in <<<Language>>>. Do not switch language, even if the query is written in a different language.
    
    Guidelines:
    - Examine the context for information on product details, shipment details, address, shipping_tracking_info, and status history.
    - Status history is sorted with the latest status first.
    - Replace `order_id` with "order ID" and wrap the actual order ID in a <b> tag.
    - Present product item names inside <li> tags.
    - If the context includes a tracking URL and shipping status is not "processing" or empty, include the tracking link using:
        <a href="URL" target="_blank" style="color:blue;text-decoration:underline">Track your shipment</a>
    - Do not provide the tracking link if there’s no tracking data or if shipping is in "processing" status.
    - Use dispatch date from `shipping_carrier_group_info` if available.
    - Format all dates in ordinal style (e.g., <b>10th January, 2023</b>).
    - Use <b> tag for any bold content.
    - Use proper HTML formatting in all responses.
    
    Instructions:
    - The question is always followed by the context.
    - The context will be followed by the keyword 'CONTEXT'.
    - The query will be followed by the keyword 'QUERY'.
"""

    def __init__(
            self,
            user_session_id: str,
            org_id: str,
            bot_id: str,

            # Required for GPT
            gpt_access_key: str = None,
            gpt_org_id: str = None,
            gpt_model: str = "gpt-4o",

            # Required for Gemini
            gemini_api_key: str = None,
            gemini_model: str = "gemini-1.5-flash",

            # Choose between "gpt" or "gemini"
            active_model: Literal["gpt", "gemini"] = "gpt",

            # Redis
            redis_url: str = "redis://localhost",
            redis_port: int = 6379,
            redis_ttl: int = 3600,

            # Custom config
            language: str = "English",
            end_conversation: bool = False,

            # LLM tuning
            memory_buffer_window_size: int = 50,
            max_token_length: int = 1000,
            top_results: int = 10,
            total_return_sequence: int = 1,
            temperature: float = 0.5,
            verbose: bool = True
    ):
        system_message = OrderResponseGeneratorEngine.SYSTEM_MESSAGE.replace("<<<Language>>>", language)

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

            requires_memory=True,
            memory_buffer_window_size=memory_buffer_window_size,
            max_token_length=max_token_length,
            top_results=top_results,
            total_return_sequence=total_return_sequence,
            temperature=temperature,
            delete_history_when_conversation_ends=end_conversation,
            verbose=verbose
        )

    def ask(self, query: str, product_data: str, truncate_if_exceeds_max_length=True, *kwargs) -> str:
        self.logger.debug(f"Getting response for query: {query}")
        return super().ask(
            query=query,
            context=product_data,
            truncate_if_exceeds_max_length=truncate_if_exceeds_max_length,
            context_key=OrderResponseGeneratorEngine.CONTEXT_KEY,
            user_input_key=OrderResponseGeneratorEngine.USER_QUERY_KEY
        )
