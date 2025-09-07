from datetime import timedelta
from typing import List, Dict, Tuple

from bson import ObjectId
import redis
from dataclasses import dataclass
import time
import json
import app.engines.llm_engine.conversation_history_retriever_engine as chre
import app.engines.llm_engine.response_generator_engine as rge
import app.engines.llm_engine.context_verifier_engine as cve
import app.engines.llm_engine.order_question_generator_engine as oqge
import app.engines.llm_engine.order_response_generator_engine as orge
import app.engines.llm_engine.data_retrive_from_text_engine as drfte
import app.engines.llm_engine.question_generator_engine as qge
from app.agents.metrics_counter import TokenCostCounter
from app.agents.time_tracker import FastTimer
from app.engines.llm_engine.intention_verifier_engine import IntentionVerifierEngine
from app.engines.recommendation_engine.faq_recommender import FaqRecommenderEngine

from app.models.product_model import Product
from app.engines.recommendation_engine.product_recommender import ProductRecommenderEngine
from app.services.external_api_handler import ExternalAPIHandler
from app.agents.helper import Helper
from language import get_language_text

from config import BaseConfig

# Logger --------------------------------------------------
import logging
from logging_config import logger
# ---------------------------------------------------------


@dataclass
class AgentResponse:
    output: Dict
    error: bool = False
    notify_admin: bool = False
    order_notification: bool = False
    notification_message: str = None


class ChatAgent:
    def __init__(
            self,
            user_session_id: str,
            org_id: str,
            bot_id: str,

            redis_host: str,
            redis_url: str,
            redis_port: int,

            active_model:str,

            gpt_access_key: str,
            gpt_org_id: str,

            gemini_api_key:str,
            gemini_model_name:str,

            redis_ttl: int = 600,
            end_conversation=False,
            memory_buffer_window_size=50,
            max_token_length=5000,
            top_results=10,
            total_return_sequence=1,
            temperature=0.1,

            verify_certs: bool = False,
            connection_retries: int = 5,
            retry_on_timeout: bool = True,
            request_timeout=60,
            verbose=True
    ):
        self.helper = Helper()
        self.config = BaseConfig()
        self.logger = logger if not logger is None else logging.getLogger('ElxChatbot_Logger')
        self.user_session_id = user_session_id
        self.org_id = org_id
        self.bot_id = bot_id

        # redis config
        self.redis_host = redis_host
        self.redis_url = redis_url
        self.redis_port = redis_port
        self.redis_ttl = redis_ttl

        # redis client
        self.redis_client = redis.StrictRedis(host=redis_host, port=redis_port, db=0)

        # active model
        self.active_model = active_model

        # openai config
        self.gpt_access_key = gpt_access_key
        self.gpt_org_id = gpt_org_id

        # gemini config
        self.gemini_api_key = gemini_api_key
        self.gemini_model_name = gemini_model_name


        # Chatbot config
        self.end_conversation = end_conversation
        self.memory_buffer_window_size = memory_buffer_window_size
        self.max_token_length = max_token_length
        self.top_results = top_results
        self.total_return_sequence = total_return_sequence
        self.temperature = temperature

        # Search config
        self.verify_certs = verify_certs
        self.connection_retries = connection_retries
        self.retry_on_timeout = retry_on_timeout
        self.request_timeout = request_timeout

        self.api_handler = ExternalAPIHandler(base_url=self.config.ADMIN_BASE_URL)

        self.verbose = verbose

# Private methods - START
    def __retrieve_conversation_history(self, language) -> str:
        """
        This method retrieves the conversation history of the user. (method = private)

        Args:
            language (str): the response language for chatbot

        Returns:
            response (str): It returns the whole history of chatbot in string format

        Example:
            >>> __retrieve_conversation_history("english")
            "this is the history of chatting"
        """
        self.logger.info(f"Retrieving conversation history of user: {self.user_session_id}")
        history_response = ""
        message_response = ""
        try:
            agent = chre.ConversationHistoryRetrieverEngine(
                user_session_id=self.user_session_id,
                org_id=self.org_id,
                bot_id=self.bot_id,

                gpt_access_key=self.gpt_access_key,
                gpt_org_id=self.gpt_org_id,
                active_model=self.active_model,
                gemini_api_key=self.gemini_api_key,
                gemini_model=self.gemini_model_name,

                redis_url=self.redis_url,
                redis_port=self.redis_port,
                redis_ttl=self.redis_ttl,

                verbose=self.verbose
            )

            history, messages = agent.retrieve_conversation_history()

            if history:
                history_response = "\n".join(json.dumps(msg) for msg in history)
            if messages:
                message_response = "\n".join(messages)

            return history_response, message_response

        except Exception as e:
            self.logger.error(f"Error in retrieving conversation history: {e}")
            self.logger.exception(e)
            return history_response, message_response

    def __should_recommend_data(self, query: str, history: str) -> bool:
        """
        This method takes a user query and checks if data needs to be retrieved from the database to respond. (method = private)

        Args:
            query (str): cutomer query
            history (str) : Conversation history

        Returns:
            response (bool) :  return bool , if bot should recommend or not depends on the context of the qury if found in the historu or not

        Example:
            >>> __should_recommend_data("red","this is the history of chatting")
            False
        """
        token = 0
        cost = 0
        error = False
        self.logger.info(f"Checking if data needs to be retrieved from the database for query: {query}")
        try:
            if (query is None) or len(query) == 0:
                return False, token, cost, error

            agent = cve.ContextVerifierEngine(
                user_session_id=self.user_session_id,
                org_id=self.org_id,
                bot_id=self.bot_id,
                active_model=self.active_model,
                gpt_access_key=self.gpt_access_key,
                gpt_org_id=self.gpt_org_id,
                gemini_api_key=self.gemini_api_key,
                gemini_model=self.gemini_model_name,
                verbose=self.verbose
            )

            response, token, cost, error = agent.ask(
                query=query, context=history,
                truncate_if_exceeds_max_length=True
            )
            self.logger.debug(f"response from data query------------------- - {query}")
            self.logger.info(f"response from data{response}")
            response = response.replace("```json", "").replace("```", "").strip()
            response = json.loads(response)
            self.logger.debug(f"retrieved_from_query - {response['retrieved_from_query']}")

            if (response is None) or (len(response) == 0):
                return True, token, cost, error

            return not response['retrieved_from_query'], token, cost, error
        except Exception as e:
            error = True
            self.logger.error(f"Error in checking if data needs to be retrieved from the database: {e}")
            self.logger.exception(e)
            return False, token, cost, error

    def __get_response_from_ai(self, query: str, context_data: str, language: str, goal: str, company_description:str, name:str, email:str, bot_name:str, *args,
                               **kwargs):
        """
        This method takes a user query and context. Then it returns a response from the response generator. (method = private)
        Args:
            query (str) : cutomer query
            recommended_data (str) : recommended data
            language (str) : chatbot response language
            goal (str) : chatbot goal
            company_description (str) : chatbot company description

        Returns:
            respose (str) : Response of chatbot

        Example:
            >>> __get_response_from_ai("red", "product data", "english", "you are an ai customer service")
            "I cannot find any product red"
        """
        self.logger.info(
            f"Retrieving response from agent for query: {query} with {language}")
        response = ""
        token = 0
        cost = 0
        try:
            chatbot = rge.ResponseGeneratorEngine(
                user_session_id=self.user_session_id,
                org_id=self.org_id,
                bot_id=self.bot_id,
                active_model=self.active_model,
                gpt_access_key=self.gpt_access_key,
                gpt_org_id=self.gpt_org_id,
                gemini_api_key=self.gemini_api_key,
                gemini_model=self.gemini_model_name,
                redis_url=self.redis_url,
                redis_port=self.redis_port,
                redis_ttl=self.redis_ttl,
                language=language,
                goal=goal,
                company_description=company_description,
                name=name,
                email=email,
                bot_name=bot_name,

                end_conversation=self.end_conversation,
                memory_buffer_window_size=self.memory_buffer_window_size,
                max_token_length=self.max_token_length,
                top_results=self.top_results,
                total_return_sequence=self.total_return_sequence,
                temperature=self.temperature,
                verbose=self.verbose
            )
            response, token, cost, error = chatbot.ask(query=query, context=context_data)
            self.logger.info(f"response from agent: {response}")
            return response, token, cost, error
        except Exception as e:
            self.logger.error(f"Error in retrieving response from agent: {e}")
            self.logger.exception(e)
            error = True
            return response, token, cost, error

    def __get_order_response_from_agent(self, query: str, context: str, language:str, *args, **kwargs) -> tuple[str, str, str, str]:
        """
        This method takes a user query and context. Then it returns a order response from the order response generator
        Args:
            query (str) : cutomer query
            context (str) : order data

        Returns:
            respose (str) : Response of chatbot

        Example:
            >>> __get_order_response_from_agent("red", "order data")
            "your order is delivered on 1/1/1"
        """
        self.logger.info(f"Retrieving response from agent for query: {query} and context: {context}")
        response = ""
        token = 0
        cost = 0
        error = False
        try:
            chatbot = orge.OrderResponseGeneratorEngine(
                user_session_id=self.user_session_id,
                org_id=self.org_id,
                bot_id=self.bot_id,
                active_model=self.active_model,
                gpt_access_key=self.gpt_access_key,
                gpt_org_id=self.gpt_org_id,
                gemini_api_key=self.gemini_api_key,
                gemini_model=self.gemini_model_name,
                redis_url=self.redis_url,
                redis_port=self.redis_port,
                redis_ttl=self.redis_ttl,

                language=language,

                end_conversation=self.end_conversation,
                memory_buffer_window_size=self.memory_buffer_window_size,
                max_token_length=self.max_token_length,
                top_results=self.top_results,
                total_return_sequence=self.total_return_sequence,
                temperature=self.temperature,
                verbose=self.verbose
            )
            agent_response, token, cost, error = chatbot.ask(query=query, product_data=context)
            response = json.dumps({
                "ai_msg": agent_response.replace("```html", "").replace("```", "").strip(),
                "notify_customer_order": "true"
            })
            self.logger.info(f"response from agent: {response}")
            return response, token, cost, error
        except Exception as e:
            self.logger.error(f"Error in retrieving response from agent: {e}")
            self.logger.exception(e)
            error = True
            return response, token, cost, error

    def __make_agent_response(self, response: str, error: bool, language, recommended_data: List[Dict] = None,
                              *args, **kwargs) -> \
            Tuple[Dict, bool, bool, bool, str]:
        """
        Prepares the final response for the user from the agent's response.

        Args:
            response (str): The raw response from the agent
            error (bool): Flag indicating if an error occurred
            recommended_data (List[Dict], optional): recommended data from a database. Defaults to None.

        Returns:
            Tuple[Dict, bool, bool, bool, str]: (output_dict,
                error_flag,
                notify_admin_flag,
                order_notification_flag,
                notification_message)
        """
        self.logger.info(f"Making agent response. Error status: {error}")

        # Ensure a meaningful error message
        error_message = BaseConfig.BOT_ANSWER_ON_ERROR or "Sorry, I couldn't answer your query. I have notified the customer support team. They will be in touch with you soon."
        notification_message = BaseConfig.NOTIFICATION_MESSAGE_ON_ERROR or "Please help the customer with the query, bot in having some problem to answer."

        # Use an empty list as default to avoid None checks
        recommended_data = recommended_data or []

        # Prepare standard error response
        error_response = (
            self.__prepare_output(
                ai_message=error_message,  # Use the actual error message
                images=[],
                names=[],
                descriptions=[],
                urls=[],
                prices=[],
                stocks=[],
                ids=[],
                currencies=[]
            ),
            error,  # error flag
            True,  # notify_admin
            False,  # order_notification
            notification_message
        )

        # If the error is explicitly True, return the error response immediately
        if error:
            self.logger.warning(f"Returning error response: {error_message}")
            return error_response

        try:
            # The existing parsing logic remains the same
            jsondata = self.__parse_json_response(response)
            if not jsondata:
                self.logger.warning("JSON parsing failed")
                return self.__handle_parsing_error(response)

            # Extract all necessary data at once to minimize dict access
            ids = self.__extract_list_field(jsondata, "product_id")
            names = self.__extract_list_field(jsondata, "product_Name")
            descriptions = self.__extract_list_field(jsondata, "product_description")
            ai_message = jsondata.get("ai_msg", "")


            if ai_message == "":
                return error_response

            # Process notification flags in one go
            notify_flags = {
                'admin': self.__parse_boolean_flag(jsondata.get("notify_human_assistant", "false")),
                'order': self.__parse_boolean_flag(jsondata.get("notify_customer_order", "false")),
                'message': jsondata.get("notify_human_assistant_message", "")
            }

            # Process product details only if we have IDs
            if ids:
                # Convert IDs to strings for consistent comparison
                id_set = {str(id_).strip() for id_ in ids if id_}

                # Use existing product data or fetch new data
                if not recommended_data:
                    # Use list comprehension instead of a map for better readability
                    recommended_data = [self.__search_product(prod_id) for prod_id in ids]

                # Check which IDs are available in recommended_data
                available_ids = set()
                missing_ids = set()

                # Handle both dict and list formats of recommended_data
                if isinstance(recommended_data, dict):
                    available_ids = {str(data.get("id")) for data in recommended_data.values() if data.get("id")}
                elif isinstance(recommended_data, list):
                    available_ids = {str(data.get("id")) for data in recommended_data if data and data.get("id")}

                # Find missing IDs that need to be fetched from a database
                missing_ids = id_set - available_ids

                # Fetch missing products from a database if any
                if missing_ids:
                    self.logger.debug(f"Fetching {len(missing_ids)} missing products from database: {missing_ids}")
                    missing_products = [self.__search_product(prod_id) for prod_id in missing_ids]

                    # Add missing products to recommended_data
                    if isinstance(recommended_data, dict):
                        # If recommended_data is a dict, add missing products with appropriate keys
                        for i, product in enumerate(missing_products):
                            if product:  # Only add valid products
                                key = f"missing_{i}"  # Or use product ID as a key
                                recommended_data[key] = product
                    elif isinstance(recommended_data, list):
                        # If recommended_data is a list, extend it with missing products
                        recommended_data.extend([product for product in missing_products if product])
                    else:
                        # If recommended_data was empty/None, create a new list
                        recommended_data = [product for product in missing_products if product]

                # Now extract product details with complete data
                details = self.__extract_product_details(ids, recommended_data, language)
                images = details["images"]
                urls = details["urls"]
                prices = details["prices"]
                currencies = details["currencies"]
                stocks = details["stocks"]

                # Log final status
                self.logger.info(f"Successfully processed {len(images)} out of {len(ids)} requested products")

            else:
                images = urls = prices = stocks = currencies = []

            # Prepare output at once with all data
            output = self.__prepare_output(
                ai_message=ai_message,
                images=images,
                names=names,
                descriptions=descriptions,
                urls=urls,
                prices=prices,
                stocks=stocks,
                ids=ids,
                currencies=currencies

            )


            return (
                output,
                False,  # no error
                notify_flags['admin'],
                notify_flags['order'],
                notify_flags['message']
            )

        except Exception as e:
            self.logger.error(f"Error in __make_agent_response: {e}", exc_info=True)
            return error_response

    def __parse_json_response(self, response: str) -> Dict:
        """Attempts to parse JSON response in multiple formats."""
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            # Try parsing without json code block markers
            try:
                cleaned_response = response.strip("```json").strip("```").strip()
                return json.loads(cleaned_response)
            except json.JSONDecodeError:
                # Try parsing with added curly braces
                try:
                    return json.loads("{" + response + "}")
                except json.JSONDecodeError:
                    return None

    def __extract_list_field(self, data: Dict, field: str) -> List:
        """Extracts and ensures a field is returned as a list."""
        value = data.get(field, [])
        if not isinstance(value, list):
            value = [value] if value else []
        return value

    def __parse_boolean_flag(self, value: str) -> bool:
        """Parses string boolean values."""
        return str(value).lower() == "true"


    def __extract_product_details(self, ids: List[str], recommended_data: List[Dict], language:str) -> Dict[str, List]:
        """
        Extracts product details for given IDs from product data.

        Args:
            ids (List[str]): List of product IDs to extract
            recommended_data (List[Dict]): List of product dictionaries from database

        Returns:
            Dict[str, List]: Dictionary containing lists of product details
        """

        # Convert all IDs to strings and create a set for comparison
        id_set = {str(id_).strip() for id_ in ids if id_}

        # Extract details with more robust ID matching
        product_details = {
            "images": [],
            "urls": [],
            "prices": [],
            "stocks": [],
            "currencies": []
        }

        # If recommended_data is a dictionary, iterate over its items
        if isinstance(recommended_data, dict):
            items = recommended_data.items()
        # If recommended_data is a list, iterate over the list directly
        elif isinstance(recommended_data, list):
            items = enumerate(recommended_data)
        else:
            items = []

        for _, data in items:
            # Convert product ID to string for comparison
            if str(data.get("id")) in id_set:
                product_details["images"].append(data.get("image", ""))
                product_details["urls"].append(data.get("url", ""))
                product_details["prices"].append(data.get("price"))
                product_details["stocks"].append(
                    get_language_text(language=language, text_key="in_stock") if data.get("stock") == True else get_language_text(language=language, text_key="out_of_stock")
                )
                product_details["currencies"].append(data.get("currency", ""))

                # Debug logging for the matched product
                self.logger.debug(f"Matched product: {data}")

        # Debug logging for final results
        self.logger.debug(f"Extracted product details: {product_details}")

        # Verify data length matches input IDs
        if len(product_details["images"]) != len(id_set):
            self.logger.warning(
                f"Mismatch in extracted data length. "
                f"Expected {len(id_set)} items, got {len(product_details['images'])} items"
            )

        return product_details

    def __handle_parsing_error(self, response: str) -> Tuple[Dict, bool, bool, bool, str]:
        """
        Handles response when JSON parsing fails.

        Args:
            response (str): The raw response that failed to parse

        Returns:
            Tuple containing error output details
        """
        # Log the parsing error with details
        self.logger.error(f"JSON parsing failed. Raw response: {response}")


        # Prepare error output with a truncated response for debugging
        error_output = self.__prepare_output(
            ai_message=BaseConfig.BOT_ANSWER_ON_ERROR,
            images=[],
            names=[],
            descriptions=[],
            urls=[],
            prices=[],
            stocks=[],
            ids=[],
            currencies=[]
        )

        return (
            error_output,
            True,  # error flag
            True,  # notify admin
            False,  # order notification
            BaseConfig.NOTIFICATION_MESSAGE_ON_ERROR or "Error in backend, please check logs"
        )

    def __make_serializable(self, data):
        if isinstance(data, list):
            # Recursively handle lists of items
            return [self.__make_serializable(item) for item in data]
        elif isinstance(data, dict):
            # Recursively handle dictionaries
            return {key: self.__make_serializable(value) for key, value in data.items()}
        elif isinstance(data, ObjectId):
            # Convert ObjectId to a string
            return str(data)
        else:
            # Leave other data types unchanged
            return data

    def __check_and_update_products(self, session_id, new_products_dict):
        """
        Check if products exist in Redis and only update non-existing products
        Args:
            session_id: The user session id
            new_products_dict: Dictionary of products with product IDs as keys
        Returns:
            Dictionary of products that need to be updated
        """
        self.logger.info(f"Checking products in Redis for session: {session_id}")
        self.logger.debug(f"New product data count: {len(new_products_dict)}")

        redis_key = str(session_id)

        # Check if the key exists in Redis
        if not self.redis_client.exists(redis_key):
            self.logger.info(f"No existing data found for session: {session_id}")
            return new_products_dict

        # Get existing product IDs from Redis and decode to string
        existing_products_raw = self.redis_client.hkeys(redis_key)
        existing_products = set(
            k.decode('utf-8') if isinstance(k, bytes) else str(k)
            for k in existing_products_raw
        )

        if not existing_products:
            self.logger.info(f"Empty hash (products) found for session: {session_id}")
            return new_products_dict

        # Filter out products that already exist
        products_to_update = {}
        for product_id, recommended_data in new_products_dict.items():
            str_product_id = str(product_id)
            if str_product_id not in existing_products:
                products_to_update[str_product_id] = recommended_data
                self.logger.debug(f"New product found: {str_product_id}")
            else:
                self.logger.debug(f"Product already exists and will not be updated: {str_product_id}")

        return products_to_update

    def __save_data_to_redis(self, session_id, data):
        """
        Save data to Redis with proper serialization

        Args:
            session_id (str): The session identifier
            data (dict): Product data dictionary
        """
        try:
            self.logger.info(f"Saving data to Redis for session: {session_id}")
            # Convert and filter products
            products = self.__check_and_update_products(session_id, data)

            # Format data for Redis (serialize to JSON)
            formatted_data = {
                str(k): json.dumps(v, default=str)
                for k, v in products.items()
            }

            if not formatted_data:
                self.logger.info(f"No new products to save for session: {session_id}")
                return True, {}
            # Save to Redis
            redis_key = str(session_id)
            self.redis_client.hset(name=redis_key, mapping=formatted_data)

            # Set expiration
            self.redis_client.expire(name=redis_key, time=timedelta(seconds=self.redis_ttl))

            self.logger.info(f"Successfully saved {len(formatted_data)} items to Redis")
            return True, products

        except Exception as e:
            self.logger.error(f"Failed to save to Redis: {e}")
            return False, {}

    def __retrieve_data_from_redis(self, session_id, product_id=None):
        """
        Retrieve data from Redis with proper deserialization

        Args:
            session_id (str): The session identifier
            product_id (Optional[int/str]): Specific product ID to retrieve
        """
        try:
            redis_key = str(session_id)

            if product_id is not None:
                # Retrieve specific product
                data = self.redis_client.hget(redis_key, str(product_id))
                if data:
                    return json.loads(data.decode('utf-8') if isinstance(data, bytes) else data)
                return {}

            # Retrieve all products
            all_data = self.redis_client.hgetall(redis_key)
            if not all_data:
                return []

            # Deserialize all products
            products = {
                k.decode('utf-8') if isinstance(k, bytes) else k:
                json.loads(v.decode('utf-8') if isinstance(v, bytes) else v)
                for k, v in all_data.items()
            }

            return list(products.values())

        except Exception as e:
            self.logger.error(f"Failed to retrieve from Redis: {e}")
            return [] if product_id is None else {}

    def __search_product(self, search_term):
        """
        This method searches for a product in the database
        args:
            search_term: The search term.
            document_name: The name of the document to search for.
        returns:
                product: The product data.
        """
        self.logger.info(f"Retrieving data for id: {search_term}")
        product = {}
        try:
            product = self.__retrieve_data_from_redis(self.org_id + self.bot_id + self.user_session_id, search_term)
            if len(product) == 0:
                product = self.helper.search_product_from_db(org_id=self.org_id, bot_id=self.bot_id, document_name="product",search_term=search_term)
                self.logger.debug(f"Retrieved data from db - {product}")
            else:
                self.logger.debug(f"product from redis - {product}")
            return product
        except Exception as e:
            self.logger.error(f"Error in __search_product: {e}")
            return product

    def __prepare_output(self, ai_message, images, names, descriptions, urls, prices, stocks, currencies, ids=None):
        """
        Prepares output data in a structured format with product information as a list of dictionaries.
        Returns empty product_info if ids is None.

        Args:
            site_type (str): The type of e-commerce site (e.g., "magento", "google_shopping").
            ai_message (str): AI-generated message or analysis.
            images (list): List of product image URLs.
            names (list): List of product names.
            descriptions (list): List of product descriptions.
            urls (list): List of product URLs.
            prices (list): List of product prices.
            stocks (list): List of product stock availabilities.
            ids (list, optional): List of product IDs. Defaults to None.

        Returns:
            dict: A dictionary containing the AI message and a list of product dictionaries.
                  Returns an empty product_info list if ids is None.
        """

        # Initialize empty product_info if ids is None
        if ids is None:
            output_data = {
                "ai_message": ai_message,
                "product_info": []
            }
            return output_data

        # Add debug logging to check input lengths
        self.logger.debug(f"Number of items in each list: "
                          f"ids: {len(ids)}, "
                          f"images: {len(images)}, "
                          f"names: {len(names)}, "
                          f"descriptions: {len(descriptions)}, "
                          f"urls: {len(urls)}, "
                          f"prices: {len(prices)}, "
                          f"stocks: {len(stocks)},"
                          f"currencies: {len(currencies)}, ")

        # Create product_info list using more explicit approach for debugging
        product_info = []

        # Use min length to avoid index errors
        num_products = min(len(ids), len(images), len(names),
                           len(descriptions), len(urls),
                           len(prices), len(stocks), len(currencies))

        for i in range(num_products):
            try:
                product = {
                    "id": ids[i],
                    "image": images[i],
                    "name": names[i],
                    "url": urls[i],
                    "description": descriptions[i],
                    "price": prices[i],
                    "stock": stocks[i],
                    "currency": currencies[i],
                }
                product_info.append(product)
            except Exception as e:
                self.logger.error(f"Error processing product at index {i}: {e}")
                continue

        output_data = {
            "ai_message": ai_message,
            "product_info": product_info
        }

        return output_data

    def __retrieve_data_from_text(self, text: str, language:str, *args, **kwargs) -> str:
        """
        This method retrieves data from the text
        args:
            param: The parameter for the data.
            text: The text to be processed.
        returns:
            response: The response for the query.
        """
        response = ""
        token = 0
        cost = 0
        error = False
        try:
            agent = drfte.DataRetriveFromTextEngine(
                user_session_id=self.user_session_id,
                org_id=self.org_id,
                bot_id=self.bot_id,
                active_model=self.active_model,
                gpt_access_key=self.gpt_access_key,
                gpt_org_id=self.gpt_org_id,
                gemini_api_key=self.gemini_api_key,
                gemini_model=self.gemini_model_name,
                redis_url=self.redis_url,
                redis_port=self.redis_port,
                redis_ttl=self.redis_ttl,
                language= language,
                verbose=self.verbose
            )

            response, token, cost, error = agent.ask(text=text)
            return response, token, cost, error
        except Exception as e:
            self.logger.error(f"Error in retrieving data from text: {e}")
            self.logger.exception(e)
            error = True
            return response, token, cost, error

    def __get_question_from_agent(self, param: str, *args, **kwargs) -> str:
        """
        This method retrieves questions from the agent
        """
        self.logger.info(f"Getting question from agent")
        response = ""
        token = 0
        cost = 0
        error = False
        try:
            agent = qge.QuestionGeneratorEngine(
                user_session_id=self.user_session_id,
                org_id=self.org_id,
                bot_id=self.bot_id,
                active_model=self.active_model,
                gpt_access_key=self.gpt_access_key,
                gpt_org_id=self.gpt_org_id,
                gemini_api_key=self.gemini_api_key,
                gemini_model=self.gemini_model_name,
                redis_url=self.redis_url,
                redis_port=self.redis_port,
                redis_ttl=self.redis_ttl,
                verbose=self.verbose
            )
            response, token, cost, error = agent.ask(param=param)
            return response, token, cost, error
        except Exception as e:
            self.logger.error(f"Error in getting question from agent: {e}")
            self.logger.exception(e)
            error = True
            return response, token, cost, error

    def __get_order_question_from_agent(self, param: str, language: str,  *args, **kwargs) -> str:
        """
        This method retrieves questions from the agent
        args:
            param: The parameter for the question.
        returns:
            response: The response for the query.
        """
        self.logger.info(f"getting question from agent for: {self.user_session_id}")
        response = ""
        token = 0
        cost = 0
        error = False
        try:
            agent = oqge.OrderQuestionGeneratorEngine(
                user_session_id=self.user_session_id,
                org_id=self.org_id,
                bot_id=self.bot_id,
                active_model=self.active_model,
                gpt_access_key=self.gpt_access_key,
                gpt_org_id=self.gpt_org_id,
                gemini_api_key=self.gemini_api_key,
                gemini_model=self.gemini_model_name,
                redis_url=self.redis_url,
                redis_port=self.redis_port,
                redis_ttl=self.redis_ttl,

                language= language,

                end_conversation=False,
                verbose=self.verbose
            )

            response, token, cost, error = agent.ask(param=param, context="")
            return response, token, cost, error
        except Exception as e:
            self.logger.error("Error in getting question from agent:")
            self.logger.exception(e)
            error = True
            return response, token, cost, error

    def __recommend_product(self, query_intention:dict, org_id: str = "", bot_id: str = "", query: str = "", top_n: int = 2):
        start = time.time()
        recommendations = []
        try:
            recommender_engine = ProductRecommenderEngine(org_id, bot_id)
            # Fetch recommendations
            recommendations = recommender_engine.recommend(query=query, query_intention=query_intention, top_n=top_n)
        except Exception as e:
            self.logger.error(f"Error in __recommend_data: {e}")
        finally:
            self.logger.debug(f"**** recommendation Time taken: {time.time() - start}")
            return recommendations

    def __recommend_faq(self, org_id: str = "", bot_id: str = "", query: str = "", top_n: int = 2):
        start = time.time()
        recommendations = []
        try:
            faq_engine = FaqRecommenderEngine(org_id=org_id, bot_id=bot_id)
            recommendations = faq_engine.recommend(query, top_n)
        except Exception as e:
            self.logger.error(f"Error in __recommend_faq: {e}")
        finally:
            self.logger.debug(f"**** recommendation Time taken: {time.time() - start}")
            return recommendations

    def __filter_product_data(self, recommended_data):
        # Assuming recommended_data is the result from __recommend_product
        filtered_products = []
        # Loop through each product in the list
        for product in recommended_data.values():
            # Dynamically create the Product object by passing keyword arguments
            prod = Product(
                **{field: product.get(field, '') for field in Product.__init__.__code__.co_varnames if field != 'self'}
            )
            filtered_products.append(prod.to_dict())
        return filtered_products

    def __structure_notification(self, notification, message):
        return {"has_notification": notification, "message": None if message == "" else message}

    def __fetch_order_details_from_api(self, order_id, email, *args, **kwargs):
        try:
            data = {
                "order_id": order_id,
                "session_id": self.user_session_id,
            }

            # Only add email if it's not an empty string
            if email != "":
                data["email"] = email

            result = self.api_handler.post_sync(endpoint=f"api/v1.0/base/order-status/", data=data )

            self.logger.debug(f"Fetching order {order_id} {email}")
            return json.dumps(result)
        except Exception as e:
            self.logger.error(f"Error in fetching order {order_id} {email}: {e}")
            return ""

    def __parse_json_response(self, result: str) -> Dict:
        """
        Safely parse JSON response from the retrieval method.

        Args:
            result: JSON string response

        Returns:
            Parsed JSON dictionary

        Raises:
            DataExtractionError: If JSON parsing fails
        """
        try:
            cleaned_result = result.replace("```json", "").replace("```", "").strip()
            self.logger.debug(f"Cleaned response: {cleaned_result}")

            return json.loads(cleaned_result)

        except json.JSONDecodeError as e:
            self.logger.error(f"JSON parsing error: {str(e)}")
            raise

    def __extract_order_id_and_email_from_query(self, query: str, language: str):
        """
        Extracts the order ID from the query string.

        Args:
            query: The user's input query

        Returns:
            Tuple containing extracted order ID, token, cost, and error flag
        """
        response = None
        token, cost = 0, 0
        error = False
        try:
            result, token, cost, error = self.__retrieve_data_from_text(text=query,language=language)

            if error:
                self.logger.error(f"Error retrieving data: {result}")
                return None, token, cost, error

            response = self.__parse_json_response(result)
            self.logger.debug(f"Extracted data: {response}")

            return response, token, cost, error

        except Exception as e:
            self.logger.error(f"Unexpected error in order ID extraction: {str(e)}")
            return response, token, cost, True

    def __predict_query_intention(self, query: str, history: str, company_description:str, language:str):
        response = ""
        token = 0
        cost = 0
        try:
            engine = IntentionVerifierEngine(
                user_session_id=self.user_session_id,
                org_id=self.org_id,
                bot_id=self.bot_id,
                active_model=self.active_model,
                gpt_access_key=self.gpt_access_key,
                gpt_org_id=self.gpt_org_id,
                gemini_api_key=self.gemini_api_key,
                gemini_model=self.gemini_model_name,
                language=language,
                company_description=company_description,
                verbose=self.verbose
            )
            response, token, cost, error = engine.ask(query=query,history=history)
            response = json.loads(response.replace("```json", "").replace("```", "").strip())
            self.logger.debug(f"response from intention verifier {response}")
            return response, token, cost, error
        except Exception as e:
            self.logger.error(f"Error in predicting query intention: {e}")
            error = True
            return response, token, cost, error

# Private methods - END

# Public methods - START

    def respond(
            self,
            query: str,
            language: str,
            goal: str,
            top_n: int,
            site_type: str,
            company_description: str,
            name: str,
            email: str,
            bot_name: str
    ):
        self.logger.info(f"Generating response for query: {query}")

        with TokenCostCounter() as counter:
            timer = FastTimer(self.logger)

            should_notify_admin, order_notification = False, False
            recommended_data, filtered_products = [], []
            response = ""
            ai_response = ""
            error = False
            notification_message = ""
            conv_type = "general"
            order_id = ""
            order_email = ""
            context_data = ""

            try:
                history, previous_customer_query = timer.time_function(
                    "retrieve_conversation_history",
                    self.__retrieve_conversation_history,
                    language
                )

                should_recommend_data, recommend_token, recommend_cost, error = timer.time_function(
                    "should_recommend_data",
                    self.__should_recommend_data,
                    query, history
                )
                counter.add(recommend_token, recommend_cost, "should_recommend_data")

                if should_recommend_data:
                    query_intention, intention_token, intention_cost, error = timer.time_function(
                        "predict_query_intention",
                        self.__predict_query_intention,
                        query=query, history=previous_customer_query,
                        company_description=company_description, language=language
                    )
                    counter.add(intention_token, intention_cost, "predict_query_intention")
                    conv_type = query_intention['intention']

                    if conv_type.lower() == "order":
                        order_notification = True
                        extracted_data, extracted_data_token, extracted_data_cost, extracted_data_error = timer.time_function(
                            "extract_order_data",
                            self.__extract_order_id_and_email_from_query,
                            query=query, language=language
                        )
                        counter.add(extracted_data_token, extracted_data_cost, "extract_order_data")

                        extracted_data_exist = extracted_data.get("found") in ["true", "True"]
                        value = extracted_data.get('value')

                        if value and value not in ["null", None]:
                            if "orderId" in value:
                                order_id = value.get('orderId', "")
                            if "email" in value:
                                order_email = value.get('email', "")

                        if not extracted_data_exist:
                            self.logger.debug(f"data not present or not extractable in query: {query}")
                            response, error, should_notify_admin, order_notification, notification_message = timer.time_function(
                                "make_agent_response_missing_data",
                                self.__make_agent_response,
                                error=False,
                                response=json.dumps({
                                    "ai_msg": extracted_data.get("message"),
                                    "notify_customer_order": "true"
                                }),
                                recommended_data=recommended_data,
                                language=language,
                            )
                            token, cost = counter.get_totals()
                            timer.log_results()
                            return conv_type, response, token, cost, error, self.__structure_notification(
                                notification=should_notify_admin, message=notification_message), order_notification

                        order_details = timer.time_function(
                            "fetch_order_details",
                            self.__fetch_order_details_from_api,
                            order_id, order_email
                        )

                        response, order_token, order_cost, error = timer.time_function(
                            "get_order_response",
                            self.__get_order_response_from_agent,
                            query=query, context=order_details, language=language
                        )
                        counter.add(order_token, order_cost, "get_order_response")

                        response, error, should_notify_admin, order_notification, notification_message = timer.time_function(
                            "make_agent_response_order",
                            self.__make_agent_response,
                            error=False,
                            response=response,
                            recommended_data=recommended_data,
                            language=language
                        )

                        token, cost = counter.get_totals()
                        timer.log_results()
                        return conv_type, response, token, cost, error, self.__structure_notification(
                            notification=should_notify_admin, message=notification_message), order_notification

                    elif conv_type.lower() == "faq":
                        recommended_data = timer.time_function(
                            "recommend_faq",
                            self.__recommend_faq,
                            org_id=self.org_id, bot_id=self.bot_id, query=query, top_n=top_n
                        )
                    elif conv_type.lower() == "product":
                        new_product = {}
                        query_built_with_context = query_intention["search_query"]

                        recommended_data = timer.time_function(
                            "recommend_product",
                            self.__recommend_product,
                            query_intention=query_intention, org_id=self.org_id, bot_id=self.bot_id,
                            query=query_built_with_context, top_n=top_n
                        )

                        if recommended_data:
                            saved_in_redis, new_product = timer.time_function(
                                "save_data_to_redis",
                                self.__save_data_to_redis,
                                f"{self.org_id}{self.bot_id}{self.user_session_id}", recommended_data
                            )
                            error = not saved_in_redis

                            filtered_products = timer.time_function(
                                "filter_product_data",
                                self.__filter_product_data,
                                new_product
                            )
                if error:
                    response, error, should_notify_admin, order_notification, notification_message = timer.time_function(
                        "make_agent_response_error",
                        self.__make_agent_response,
                        error=error,
                        response=response,
                        recommended_data=recommended_data,
                        language=language
                    )
                    token, cost = counter.get_totals()
                    timer.log_results()
                    return conv_type, response, token, cost, error, self.__structure_notification(
                        notification=should_notify_admin, message=notification_message), order_notification

                if conv_type.lower() == "human_agent":
                    admin_available_api_result = self.api_handler.get_sync(endpoint=f"api/v1.0/session/available-admin/{self.bot_id}/")
                    is_admin_available = (admin_available_api_result.get("data")).get("is_available")
                    self.logger.debug(f"------is_admin_available: {is_admin_available}")
                    context_data = f"is_admin_available: {is_admin_available}"
                else:
                    context_data = str(recommended_data if conv_type.lower() == 'faq' else filtered_products)

                ai_response, ai_token, ai_cost, error = timer.time_function(
                    "get_ai_response",
                    self.__get_response_from_ai,
                    query=query,
                    context_data=context_data,
                    language=language, goal=goal, company_description=company_description,
                    name=name, email=email, bot_name=bot_name
                )
                counter.add(ai_token, ai_cost, "get_ai_response")
                self.logger.debug(f"-----------ai_response: {ai_response}")
                response, error, should_notify_admin, order_notification, notification_message = timer.time_function(
                    "make_agent_response_final",
                    self.__make_agent_response,
                    error=error,
                    response=ai_response,
                    recommended_data=recommended_data,
                    language=language
                )

            except Exception as e:
                error = True
                self.logger.error(f"Error in respond: {e}")
                self.logger.exception(e)
                response, error, should_notify_admin, order_notification, notification_message = timer.time_function(
                    "make_agent_response_exception",
                    self.__make_agent_response,
                    error=error,
                    response=ai_response,
                    recommended_data=recommended_data,
                    language=language
                )

            finally:
                token, cost = counter.get_totals()
                self.logger.debug(f"response from agent {response}")
                self.logger.debug(f"Total tokens: {token}, Total cost: {cost}")
                timer.log_results()

                if self.logger.isEnabledFor(logging.DEBUG):
                    breakdown = counter.get_breakdown()
                    for op in breakdown:
                        self.logger.debug(op)

                return conv_type, response, token, cost, error, self.__structure_notification(
                    notification=should_notify_admin, message=notification_message), order_notification
# Public methods - END
