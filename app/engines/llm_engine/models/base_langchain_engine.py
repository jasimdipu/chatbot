from __future__ import annotations

from abc import ABC, abstractmethod
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.runnables import RunnableLambda
from langchain_core.tracers import ConsoleCallbackHandler
from langchain_core.messages import AIMessage

from langchain_community.chat_message_histories import RedisChatMessageHistory as rcmh

from typing import Optional, Any
import logging
import redis
import urllib.parse

from logging_config import logger


class BaseLangChainEngine(ABC):
    PROMPT_VARIABLE_HISTORY = "history"
    PROMPT_VARIABLE_INPUT = "input"

    def __init__(self,
                 system_message: str,
                 session_id: str = "default_session",
                 redis_url: str = "redis://redis:6379/1",
                 max_token_length: int = 10000,
                 top_results: int = 10,
                 total_return_sequence: int = 1,
                 temperature: float = 0.5,
                 memory_buffer_window_size: int = 50,
                 verbose: bool = True,
                 requires_memory: bool = True,
                 **kwargs):
        self.logger = logger if logger is not None else logging.getLogger('ElxChatbot_Logger')
        self.system_message = system_message
        self.max_token_length = max_token_length
        self.max_character_length = max_token_length * 5
        self.top_results = top_results
        self.total_return_sequence = total_return_sequence
        self.temperature = temperature
        self.verbose = verbose
        self.memory_buffer_window_size = memory_buffer_window_size
        self.session_id = session_id
        self.redis_url = redis_url
        self.requires_memory = requires_memory

        self.runnable_with_history: Optional[RunnableWithMessageHistory] = None
        self.llm: Optional[Any] = None
        self.chain = None

        self.model_kwargs = kwargs

    @abstractmethod
    def _create_llm(self) -> Any:
        pass

    @abstractmethod
    def _get_callback_manager(self):
        pass

    def initialize_model(self):
        self.logger.debug("Initializing model")
        if self.llm is None:
            self.llm = self._create_llm()
        self._setup_conversation_chain()

    def _setup_conversation_chain(self):
        prompt = PromptTemplate.from_template(
            self.system_message + """

            {history}

            Current input: {input}"""
        )

        chat_chain = prompt | self.llm

        self.runnable_with_history = RunnableWithMessageHistory(
            chat_chain,
            self._get_session_history,
            input_messages_key="input",
            history_messages_key="history"
        )

        # Updated chain with proper GPT-5 content extraction
        self.chain = self.runnable_with_history | RunnableLambda(
            lambda output: self._extract_content_from_response(output)
        )

    def _extract_content_from_response(self, output) -> str:
        """
        Extract content from various response formats, including GPT-5's complex structure
        """
        if isinstance(output, AIMessage):
            content = output.content

            # Handle GPT-5 format with content array
            if isinstance(content, list):
                text_content = ""
                for item in content:
                    if isinstance(item, dict):
                        # Extract text content, skip reasoning blocks
                        if item.get("type") == "text" and "text" in item:
                            text_content = item["text"]
                            break
                        elif item.get("type") == "reasoning":
                            # Skip reasoning blocks, we want the actual response
                            continue

                if text_content:
                    self.logger.debug(f"Extracted text content from GPT-5 response: {text_content[:200]}...")
                    return text_content
                else:
                    self.logger.warning("No text content found in GPT-5 response")
                    return str(content)

            # Handle simple string content
            elif isinstance(content, str):
                return content

            # Fallback for other content types
            else:
                return str(content)

        # Handle non-AIMessage responses
        elif isinstance(output, str):
            return output
        else:
            return str(output)

    def _check_redis_connection(self) -> bool:
        try:
            if "://" in self.redis_url:
                parsed = urllib.parse.urlparse(self.redis_url)
                host = parsed.hostname or 'redis'
                port = parsed.port or 6379
                db = int(parsed.path.lstrip('/')) if parsed.path else 0
            else:
                parts = self.redis_url.split(':')
                host = parts[0] if parts else 'redis'
                port = int(parts[1].split('/')[0]) if len(parts) > 1 else 6379
                db = 0

            r = redis.StrictRedis(host=host, port=port, db=db, socket_timeout=2)
            r.ping()
            return True
        except Exception as e:
            self.logger.warning(f"Redis not available: {e}")
            return False

    def _get_session_history(self, session_id: str):
        if not self.requires_memory or not self._check_redis_connection():
            self.logger.warning("Using in-memory history")
            return InMemoryChatMessageHistory()

        history = rcmh(session_id=session_id, url=self.redis_url)
        self.logger.debug(f"Fetched history for session_id={session_id}: {history.messages}")
        return history

    def end_conversation(self):
        """
        End the current conversation and perform cleanup operations.

        Options for cleanup (choose based on your requirements):
        1. Clear session history from Redis
        2. Reset local state
        3. Log conversation metrics
        4. Perform graceful shutdown
        """
        self.logger.debug("Ending conversation")

        # Option 1: Clear Redis history explicitly (if you want immediate cleanup)
        if self.requires_memory and self._check_redis_connection():
            try:
                history = self._get_session_history(self.session_id)
                if hasattr(history, 'clear'):
                    history.clear()
                    self.logger.debug(f"Cleared Redis history for session_id={self.session_id}")
            except Exception as e:
                self.logger.warning(f"Failed to clear Redis history: {e}")

        # Option 2: Reset local state
        self.chain = None
        self.runnable_with_history = None

        # Option 3: Log conversation end metrics
        try:
            history_messages = self.get_conversation_history()
            message_count = len(history_messages) if history_messages else 0
            self.logger.info(f"Conversation ended. Session: {self.session_id}, Messages: {message_count}")
        except Exception as e:
            self.logger.warning(f"Failed to log conversation metrics: {e}")

        self.logger.debug("Conversation ended successfully")

    # Alternative minimal version (if you prefer Redis TTL handling):
    def end_conversation_minimal(self):
        """
        End conversation with minimal cleanup, relying on Redis TTL for history expiration.
        """
        self.logger.debug("Ending conversation")

        # Log session end
        self.logger.info(f"Conversation ended for session_id={self.session_id}")

        # Optional: Reset chain to free memory
        self.chain = None
        self.runnable_with_history = None

        # Redis TTL will handle history expiration automatically
        self.logger.debug("Cleanup complete - Redis TTL will handle history expiration")

    # Alternative with explicit Redis deletion (if you want immediate cleanup):
    def end_conversation_with_deletion(self):
        """
        End conversation and explicitly delete Redis history.
        """
        self.logger.debug("Ending conversation with explicit history deletion")

        if self.requires_memory and self._check_redis_connection():
            try:
                # Get Redis connection details
                if "://" in self.redis_url:
                    parsed = urllib.parse.urlparse(self.redis_url)
                    host = parsed.hostname or 'redis'
                    port = parsed.port or 6379
                    db = int(parsed.path.lstrip('/')) if parsed.path else 0
                else:
                    parts = self.redis_url.split(':')
                    host = parts[0] if parts else 'redis'
                    port = int(parts[1].split('/')[0]) if len(parts) > 1 else 6379
                    db = 0

                # Connect and delete session keys
                r = redis.StrictRedis(host=host, port=port, db=db, socket_timeout=2)

                # Delete all keys related to this session
                pattern = f"*{self.session_id}*"
                keys = r.keys(pattern)
                if keys:
                    r.delete(*keys)
                    self.logger.debug(f"Deleted {len(keys)} Redis keys for session_id={self.session_id}")
                else:
                    self.logger.debug(f"No Redis keys found for session_id={self.session_id}")

            except Exception as e:
                self.logger.warning(f"Failed to delete Redis history: {e}")

        # Reset local state
        self.chain = None
        self.runnable_with_history = None

        self.logger.debug("Conversation ended with explicit cleanup")

    # Alternative with callback/hook support:
    def end_conversation_with_hooks(self, on_end_callback=None):
        """
        End conversation with optional callback for custom cleanup logic.

        Args:
            on_end_callback: Optional callable to execute custom cleanup logic
        """
        self.logger.debug("Ending conversation with hooks")

        # Execute custom callback if provided
        if on_end_callback and callable(on_end_callback):
            try:
                on_end_callback(self.session_id, self.get_conversation_history())
                self.logger.debug("Custom end callback executed successfully")
            except Exception as e:
                self.logger.warning(f"Custom end callback failed: {e}")

        # Standard cleanup
        self.chain = None
        self.runnable_with_history = None

        # Optional Redis cleanup (uncomment if needed)
        # if self.requires_memory and self._check_redis_connection():
        #     try:
        #         history = self._get_session_history(self.session_id)
        #         if hasattr(history, 'clear'):
        #             history.clear()
        #     except Exception as e:
        #         self.logger.warning(f"Failed to clear Redis history: {e}")

        self.logger.info(f"Conversation ended for session_id={self.session_id}")

    def make_conversation(self, query: str, context: str = '',
                          truncate_if_exceeds_max_length: bool = True,
                          context_key: str = 'Context',
                          user_input_key: str = 'Human') -> tuple[str, int, float, bool]:
        self.logger.debug("Making a conversation")
        token = 0
        cost = 0
        error = False

        if self.chain is None:
            self.initialize_model()

        try:
            question = ""
            if context:
                question += f"\n{context_key}:\n{context}"
            if query:
                question += f"\n{user_input_key}:\n{query}"

            with self._get_callback_manager() as cb:
                result = self.chain.invoke(
                    {"input": question},
                    config={"configurable": {"session_id": self.session_id}, 'callbacks': [ConsoleCallbackHandler()]}
                )
                token, cost = self._extract_usage_info(cb)
                self.logger.debug(f"--- Total Tokens: {token}")
                self.logger.debug(f"--- Total Cost (USD): ${cost}")

            self.logger.debug(f"--- result from ai ----: {result}")

            # Check if response was truncated
            if hasattr(self.llm, 'model') and self.llm.model.startswith('gpt-5'):
                self._check_for_truncation(result)

            return result, token, cost, error

        except Exception as e:
            self.logger.error("Make conversation error")
            self.logger.exception(e)
            error = True
            return "", token, cost, error

    def _check_for_truncation(self, result: str):
        """
        Check if the GPT-5 response appears to be truncated and log a warning
        """
        # Check for common signs of truncation
        if (result and not result.strip().endswith('}') and
                ('"' in result or '{' in result)):
            self.logger.warning("Response appears to be truncated. Consider increasing max_tokens.")

        # Check for incomplete JSON
        if result.strip().startswith('{') and not result.strip().endswith('}'):
            self.logger.warning("JSON response appears incomplete due to truncation.")

    @abstractmethod
    def _extract_usage_info(self, callback) -> tuple[int, float]:
        pass

    def get_conversation_history(self) -> list:
        try:
            history = self._get_session_history(self.session_id)
            return history.messages
        except Exception as e:
            self.logger.error("Error getting conversation history")
            self.logger.exception(e)
            return []

    def set_session_id(self, session_id: str):
        self.session_id = session_id

    def __enter__(self):
        self.logger.debug("Entering context - initializing if needed")
        if self.llm is None:
            self.initialize_model()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.logger.debug("Exiting context - not deleting Redis history (TTL will handle it)")
        # No explicit history deletion