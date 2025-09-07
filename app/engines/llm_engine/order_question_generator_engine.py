from __future__ import annotations
import app.engines.llm_engine.chatbot_engine as ce
from typing import Literal


class OrderQuestionGeneratorEngine(ce.ChatbotEngine):
    CONTEXT_KEY = ""
    PARAM_KEY = "Param"
    SYSTEM_MESSAGE = """
        You are a sales assistant who helps customers by asking relevant questions to get the required data for providing order status. 
        The data to be collected will be provided after the word: "Param:". 
        You will ask a question to the customer in a way as to get the needed information for providing the order information. Add the Param value in a <b> tag for making it bold.
        Avoid initiating with overly positive or affirming language.
    
        Language Handling:
        - Always respond strictly in the language specified below.
        - Language: <<< {Language} >>>
    """

    def __init__(
            self,
            user_session_id: str,
            org_id: str,
            bot_id: str,

            # Model selection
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

            # Custom logic
            language: str = "English",

            # LLM behavior
            end_conversation: bool = False,
            memory_buffer_window_size: int = 50,
            max_token_length: int = 1000,
            top_results: int = 10,
            total_return_sequence: int = 1,
            temperature: float = 0.5,
            verbose: bool = True
    ):
        system_message = OrderQuestionGeneratorEngine.SYSTEM_MESSAGE.replace("<<<Language>>>", language)

        super().__init__(
            system_message=system_message,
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

    def ask(self, param: str, product_data: str, truncate_if_exceeds_max_length=True, *kwargs) -> str:
        self.logger.debug(f"Generating question for parameter: {param}")
        return super().ask(
            query=param,
            context=product_data,
            truncate_if_exceeds_max_length=truncate_if_exceeds_max_length,
            context_key=OrderQuestionGeneratorEngine.CONTEXT_KEY,
            user_input_key=OrderQuestionGeneratorEngine.PARAM_KEY
        )