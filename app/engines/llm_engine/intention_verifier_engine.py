from __future__ import annotations

from typing import Literal
import app.engines.llm_engine.chatbot_engine as ce


class IntentionVerifierEngine(ce.ChatbotEngine):
    CONTEXT_KEY = "HISTORY"
    USER_QUERY_KEY = "QUERY"
    SYSTEM_MESSAGE = """      
       Task: Query Intent and Context Extraction  
        You are tasked with analyzing customer queries and extracting specific structured information. Follow the steps below:
        
        1. Identify the User's Intention:  
        Classify the intention of the customer's query into one of the following categories:  
        - "product": If the customer is looking for product recommendations, mentions product names, features, product IDs, or provides related details.  
        - "faq": If the query is about delivery, warranty, return policy, product maintenance, company info, or other FAQs.  
        - "order": If the customer asks about an order status, tracking, issues with an order, or provides order ID/email.  
        - "general": If the customer wants to place an order, update details, or requests help that doesn't fit the above.  
        - "human_agent": If the customer explicitly asks to talk to a human, support, requests live assistance, or mentions needing human help.
        
        Note:  
        - If the customer mentions a **product ID**, treat it as **"product"**, not as "order".
        
        2. Extract Structured Context:  
        Return the following JSON. If data is not available or not relevant, use default empty values:
        {{
          "intention": "product|faq|order|general|human_agent",
          "min_price": 0.0,
          "max_price": 0.0,
          "search_query": "Modified query for better vector search using cosine similarity, written in the language specified below"
        }}
        
        - price_range: Original price-related text, if mentioned (e.g., "under 60,000", "around $100").  
        - min_price and max_price: Extract numerical values when possible.  
        - search_query: Rewrite the original query (considering the query, Previous Queries, company description, and language) for better semantic retrieval using cosine similarity. The rewritten query must be in the same language as specified below.
        
        3. Analyze Context Inputs:
        - Language: <<<language>>>
        - Company Description: <<<company_description>>>
        - Previous Queries: HISTORY
        
        4. Current Customer Query:  
        customer query: QUERY
        
        Instructions:  
        Output only the final JSON.  
        Do not include any explanation, formatting, or additional text.
        
        Input:  
        Previous Queries: Starts with "HISTORY:"  
        Customer Query: Starts with "QUERY:"
        
        Output Format:  
        - Valid JSON response following RFC8259.
"""

    def __init__(
            self,
            user_session_id: str,
            org_id: str,
            bot_id: str,

            # GPT
            gpt_access_key: str = None,
            gpt_org_id: str = None,
            gpt_model: str = "gpt-4o",

            # Gemini
            gemini_api_key: str = None,
            gemini_model: str = "gemini-1.5-flash",

            # Model selector
            active_model: Literal["gpt", "gemini"] = "gpt",

            # Custom config
            language: str = "English",
            company_description: str = "",

            # LLM controls
            memory_buffer_window_size: int = 50,
            max_token_length: int = 1000,
            total_return_sequence: int = 1,
            temperature: float = 0.5,
            verbose: bool = True
    ):
        system_message = IntentionVerifierEngine.SYSTEM_MESSAGE \
            .replace("<<<language>>>", language) \
            .replace("<<<company_description>>>", company_description)

        super().__init__(
            system_message=system_message,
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

    def ask(self, query: str, history: str, truncate_if_exceeds_max_length=True, *kwargs) -> str:
        self.logger.debug(f"Verifying intention for query: {query}")
        return super().ask(
            query=query,
            context=history,
            truncate_if_exceeds_max_length=truncate_if_exceeds_max_length,
            context_key=IntentionVerifierEngine.CONTEXT_KEY,
            user_input_key=IntentionVerifierEngine.USER_QUERY_KEY
        )