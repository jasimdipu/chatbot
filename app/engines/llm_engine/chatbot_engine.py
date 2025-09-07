from __future__ import annotations

from .models import ModelFactory, BaseLangChainEngine
from typing import List, Dict, Any, Tuple
import logging
from logging_config import logger


class ChatbotEngine:
    def __init__(
            self,
            system_message: str,
            user_session_id: str,
            org_id: str,
            bot_id: str,
            active_model: str = "gpt",  # New parameter to choose model
            # GPT specific parameters
            gpt_access_key: str = None,
            gpt_org_id: str = None,
            gpt_model: str = "gpt-4o",
            # Gemini specific parameters
            gemini_api_key: str = None,
            gemini_model: str = "gemini-2.5-flash",
            # Common parameters
            requires_memory: bool = True,
            redis_url: str = "redis://redis",
            redis_port: int = 6379,
            redis_db: int = 1,
            redis_ttl: int = 600,
            memory_buffer_window_size: int = 50,
            max_token_length: int = 1000,
            top_results: int = 10,
            total_return_sequence: int = 1,
            temperature: float = 0.0,
            delete_history_when_conversation_ends: bool = False,
            verbose: bool = True
    ):
        """
        This is a chatbot engine that takes a user query and returns a response.
        Now supports multiple models (GPT, Gemini) through the active_model parameter.

        Args:
            active_model: Model to use ("gpt" or "gemini")
            gpt_access_key: OpenAI API key (required if active_model="gpt")
            gpt_org_id: OpenAI organization ID (required if active_model="gpt")
            gpt_model: GPT model name (default: "gpt-4o")
            gemini_api_key: Google API key (required if active_model="gemini")
            gemini_model: Gemini model name (default: "gemini-1.5-flash")
        """
        self.logger = logger if logger is not None else logging.getLogger('ElxChatbot_Logger')
        self.system_message = system_message
        self.user_session_id = user_session_id
        self.org_id = org_id
        self.bot_id = bot_id
        self.active_model = active_model.lower().strip()

        # Model-specific parameters
        self.gpt_access_key = gpt_access_key
        self.gpt_org_id = gpt_org_id
        self.gpt_model = gpt_model
        self.gemini_api_key = gemini_api_key
        self.gemini_model = gemini_model

        # Common parameters
        self.requires_memory = requires_memory
        self.redis_url = redis_url
        self.redis_port = redis_port
        self.redis_db = redis_db
        self.redis_ttl = redis_ttl
        self.memory_buffer_window_size = memory_buffer_window_size
        self.max_token_length = max_token_length
        self.max_character_length = max_token_length * 5
        self.top_results = top_results
        self.total_return_sequence = total_return_sequence
        self.temperature = temperature
        self.delete_history_when_conversation_ends = delete_history_when_conversation_ends
        self.verbose = verbose

        # Create a unique session ID combining org, bot, and user
        self.redis_session_id = f"{self.org_id}_{self.bot_id}_{self.user_session_id}"

        # Build the full Redis URL
        self.full_redis_url = f"{self.redis_url}:{self.redis_port}/{self.redis_db}"

        self.llm: BaseLangChainEngine = None
        self._is_initialized = False

        # Validate required parameters based on an active model
        self._validate_model_parameters()

    def _validate_model_parameters(self):
        """
        Validate that required parameters are provided based on the active model
        """
        if self.active_model == "gpt":
            if not self.gpt_access_key:
                raise ValueError("gpt_access_key is required when active_model='gpt'")
            if not self.gpt_org_id:
                raise ValueError("gpt_org_id is required when active_model='gpt'")
        elif self.active_model == "gemini":
            if not self.gemini_api_key:
                raise ValueError("gemini_api_key is required when active_model='gemini'")
        else:
            supported_models = ModelFactory.get_supported_models()
            raise ValueError(f"Unsupported active_model: {self.active_model}. Supported models: {supported_models}")

    def _get_model_parameters(self) -> Dict[str, Any]:
        """
        Get the appropriate parameters for the selected model
        """
        base_params = {
            "system_message": self.system_message,
            "session_id": self.redis_session_id if self.requires_memory else f"temp_{self.redis_session_id}",
            "redis_url": self.full_redis_url,
            "memory_buffer_window_size": self.memory_buffer_window_size,
            "verbose": self.verbose,
            "temperature": self.temperature,
            "max_token_length": self.max_token_length,
            "top_results": self.top_results,
            "total_return_sequence": self.total_return_sequence
        }

        if self.active_model == "gpt":
            return {
                **base_params,
                "access_key": self.gpt_access_key,
                "org_id": self.gpt_org_id,
                "model": self.gpt_model
            }
        elif self.active_model == "gemini":
            return {
                **base_params,
                "api_key": self.gemini_api_key,
                "model": self.gemini_model
            }
        else:
            return base_params

    def _initialize_llm(self):
        """
        Initialize the LLM with the selected model using the factory
        """
        if self.requires_memory:
            self.logger.debug(f"Creating {self.active_model} agent connection with memory")
        else:
            self.logger.debug(f"Creating {self.active_model} agent connection without memory")

        try:
            # Get model-specific parameters
            model_params = self._get_model_parameters()

            # Create the model using the factory
            self.llm = ModelFactory.create_model(
                active_model=self.active_model,
                **model_params
            )

            self.llm.initialize_model()

            # If no memory required, clear any existing history
            if not self.requires_memory:
                self.llm.end_conversation()

            self._is_initialized = True
            self.logger.debug(f"Successfully initialized {self.active_model} model")

        except Exception as e:
            self.logger.error(f"Error initializing {self.active_model} LLM: {e}")
            if "Connection refused" in str(e):
                self.logger.warning("Redis connection failed - continuing without persistent memory")
                # You could fall back to in-memory-only mode here
            raise

    def ask(self, query: str = "", context: str = "", truncate_if_exceeds_max_length: bool = True,
            context_key: str = 'Context', user_input_key: str = 'Human',
            **kwargs) -> Tuple[str, int, float, bool]:
        """
        This method asks a question to the agent, provides a context, and receives a response.

        Parameters:
        * query: The question to ask the agent
        * context: The context to provide to the agent
        * context_key: The key to use for the context
        * user_input_key: The key to use for the user input

        Returns:
        * response: The response from the agent
        * token: The number of tokens used in the response
        * cost: The cost of the response
        * error: Whether there was an error in the response
        """
        response = ""
        token = 0
        cost = 0.0
        error = False

        try:
            self.logger.debug(f"--- ask --- chatbot_engine.py using {self.active_model}")

            # Use context manager for proper resource handling
            with self:
                self.logger.debug(f"Retrieving response for query: {query}")
                response, token, cost, error = self.llm.make_conversation(
                    query=query,
                    context=context,
                    truncate_if_exceeds_max_length=truncate_if_exceeds_max_length,
                    context_key=context_key,
                    user_input_key=user_input_key
                )

            return response, token, cost, error

        except Exception as e:
            self.logger.error(f"Error in ask: {e}")
            self.logger.exception(e)
            error = True
            return response, token, cost, error

    def retrieve_conversation_history(self) -> Tuple[List[Dict[str, str]], List[str]]:
        """
        Returns the conversation history of the user
        """
        self.logger.debug(f"--- retrieve_conversation_history --- chatbot_engine.py")

        result = []
        messages = []

        try:
            with self:
                if not self.requires_memory:
                    self.logger.debug("Memory not required, returning empty history")
                    return result, messages

                # Get conversation history from the model
                history_messages = self.llm.get_conversation_history()

                if not history_messages:
                    self.logger.debug("No conversation history found")
                    return result, messages

                for message in history_messages:
                    # Handle different message types
                    message_type = message.__class__.__name__
                    content = message.content

                    # Extract human messages for the message list
                    if message_type in ["HumanMessage", "human"]:
                        # Clean up the content by removing context markers
                        if "\nContext:" in content:
                            parts = content.split("Human:")
                            if len(parts) > 1:
                                content = parts[1].strip()
                        messages.append(content)

                    # Add all messages to result
                    result.append({message_type: message.content})

        except Exception as e:
            self.logger.error(f"Error retrieving conversation history: {e}")
            self.logger.exception(e)

        return result, messages

    def clear_conversation_history(self) -> bool:
        """
        Clears the conversation history for the current session
        """
        try:
            self.logger.debug("Clearing conversation history")
            with self:
                self.llm.end_conversation()
            return True
        except Exception as e:
            self.logger.error(f"Error clearing conversation history: {e}")
            self.logger.exception(e)
            return False

    def switch_model(self, new_active_model: str, **model_params):
        """
        Switch to a different model during runtime

        Args:
            new_active_model: The new model to switch to ("gpt" or "gemini")
            **model_params: Additional parameters for the new model
        """
        old_model = ""
        try:
            self.logger.debug(f"Switching from {self.active_model} to {new_active_model}")

            # Update model-specific parameters if provided
            if new_active_model == "gpt":
                if "gpt_access_key" in model_params:
                    self.gpt_access_key = model_params["gpt_access_key"]
                if "gpt_org_id" in model_params:
                    self.gpt_org_id = model_params["gpt_org_id"]
                if "gpt_model" in model_params:
                    self.gpt_model = model_params["gpt_model"]
            elif new_active_model == "gemini":
                if "gemini_api_key" in model_params:
                    self.gemini_api_key = model_params["gemini_api_key"]
                if "gemini_model" in model_params:
                    self.gemini_model = model_params["gemini_model"]

            # Update active model
            old_model = self.active_model
            self.active_model = new_active_model

            # Validate new parameters
            self._validate_model_parameters()

            # Reset initialization flag to force reinitialization
            self._is_initialized = False
            self.llm = None

            self.logger.debug(f"Successfully switched from {old_model} to {new_active_model}")

        except Exception as e:
            self.logger.error(f"Error switching model: {e}")
            # Revert to an old model if switch fails
            self.active_model = old_model if 'old_model' in locals() else self.active_model
            raise

    def get_session_info(self) -> Dict[str, Any]:
        """
        Returns information about the current session
        """
        return {
            "session_id": self.redis_session_id,
            "user_session_id": self.user_session_id,
            "org_id": self.org_id,
            "bot_id": self.bot_id,
            "active_model": self.active_model,
            "requires_memory": self.requires_memory,
            "redis_url": self.full_redis_url,
            "temperature": self.temperature,
            "max_tokens": self.max_token_length,
            "supported_models": ModelFactory.get_supported_models()
        }

    def __enter__(self) -> 'ChatbotEngine':
        """Context manager entry - initialize LLM if needed"""
        self.logger.debug(f"--- __enter__ --- chatbot_engine.py")

        if not self._is_initialized:
            self._initialize_llm()

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.logger.debug(f"--- __exit__ --- chatbot_engine.py")
        self.logger.debug("Closing agent connection")

        if self.llm is not None:
            if self.requires_memory:
                self.logger.debug("Preserving Redis history (Redis TTL will expire it)")
            else:
                self.logger.debug("In-memory mode: history will not persist")