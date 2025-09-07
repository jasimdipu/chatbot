from __future__ import annotations
import app.engines.llm_engine.chatbot_engine as ce
from typing import Literal


class DataRetriveFromTextEngine(ce.ChatbotEngine):
    TEXT_KEY = "INPUT"
    PARAM_KEY = ""
    SYSTEM_MESSAGE = """
        You are a data retrieval agent from an e-commerce website, and you are good at analyzing the input.
        Find the orderId & email value from the INPUT given by the customer.
        INPUT can be a sentence, paragraph, word, integer, or float value. Analyze the INPUT and retrieve only the orderId or email value from the INPUT.
        
        - orderId can be an integer, or a mix of letters and symbols. Keep symbols if present (e.g., #1000, orderid: #1000).
        - Answer only from the data inside the INPUT, in one word.
        
        Rules:
        - If both orderId and email are not found:  
            → set `found` to "False"  
            → set `value` to {"orderId": "null", "email": "null"}  
            → set `message` to a polite request asking the customer to provide proper input, with an example. This message must be in <<< {Language} >>>.
        
        - If only orderId is found:  
            → set `found` to "True"  
            → set `value` to {"orderId": "value", "email": "null"}  
            → set `message` to an empty string.
        
        - Always analyze if you've given the proper reply or not.
    
        Output Format: Generate a valid, iterable RFC8259-compliant JSON response.
        
        Language: <<< {Language} >>>
        
        Reply in JSON Format:
            "value": {"orderId": "...", "email": "..."},
            "found": "True/False",
            "message": "..."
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
            gemini_model: str = "gemini-1.5-flash",

            # Redis for any possible logging (optional)
            redis_url: str = "redis://localhost",
            redis_port: int = 6379,
            redis_ttl: int = 3600,

            language: str = "english",
            end_conversation: bool = False,
            memory_buffer_window_size: int = 50,
            max_token_length: int = 1000,
            top_results: int = 10,
            total_return_sequence: int = 1,
            temperature: float = 0.5,
            verbose: bool = True
    ):
        # Replace language placeholder
        sys_msg = DataRetriveFromTextEngine.SYSTEM_MESSAGE.replace("<<< {Language} >>>", language)

        super().__init__(
            system_message=sys_msg,
            user_session_id=user_session_id,
            org_id=org_id,
            bot_id=bot_id,
            active_model=active_model,

            gpt_access_key=gpt_access_key,
            gpt_org_id=gpt_org_id,
            gpt_model=gpt_model,

            gemini_api_key=gemini_api_key,
            gemini_model=gemini_model,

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

    def ask(self, text: str, truncate_if_exceeds_max_length=True, *kwargs) -> str:
        self.logger.debug(f"Retrieving data from input: {text}")
        return super().ask(
            query=text,
            context="",
            truncate_if_exceeds_max_length=truncate_if_exceeds_max_length,
            context_key=DataRetriveFromTextEngine.PARAM_KEY,
            user_input_key=DataRetriveFromTextEngine.TEXT_KEY
        )
