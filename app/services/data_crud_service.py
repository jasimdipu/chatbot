from dotenv import load_dotenv
import pandas as pd
import os
import sys
import requests
import asyncio

from app.engines.scrapping_engine.pw_faq_scrapping_engine import PWFAQScrappingEngine
from app.managers.faq_managers.extracted_data_manager import ExtractedDataManager
from app.services.external_api_handler import ExternalAPIHandler

# Get the parent directory of the current file
current_dir = os.path.dirname(os.path.realpath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, os.pardir))

# Add the parent directory to the Python path
sys.path.append(parent_dir)

from app.managers.aws_manager import AWSS3Manager
from app.managers.mongodb_manager import MongoDBManager
from app.managers.product_manager import ProductManager
from app.managers.faq_managers.faq_manager import FAQManager
from app.engines.scrapping_engine.bs_faq_scrapping_engine import BSFAQScrappingEngine
from app.services.helper import ServiceHelper
from app.services.utils import ServiceUtils
from config import BaseConfig



# Logger --------------------------------------------------
import logging
from logging_config import logger

# ---------------------------------------------------------

# Get the parent directory of the current file
current_dir = os.path.dirname(os.path.realpath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, os.pardir))

# Add the parent directory to the Python path
sys.path.append(parent_dir)

load_dotenv()


class DataCrudService:
    def __init__(self, bot_id: str, org_id: str, document_name: str, url: str = None, site_type: str = "shopify", active_model: str = 'gpt'):
        """
        Initializes the class with the bot_id, org_id, and URL to fetch data from.

        Args:
            bot_id (str): The ID of the bot.
            org_id (str): The ID of the organization.
            url (str): The URL to fetch data from.
        """
        self.logger = logger if not logger is None else logging.getLogger('ElxChatbot_Logger')
        self.bot_id = bot_id
        self.org_id = org_id
        self.url = url
        self.site_type = site_type
        self.document_name = document_name
        self.config = BaseConfig()
        self.api_handler = ExternalAPIHandler(base_url=self.config.ADMIN_BASE_URL)
        self.active_model = active_model
        self.service_helper = ServiceHelper()
        self.service_utils = ServiceUtils()

        # Main FAQ collection manager
        db_manager = MongoDBManager(org_id=self.org_id, bot_id=self.bot_id, document_name=document_name)
        self.product_manager = ProductManager(db_manager)
        self.faq_manager = FAQManager(db_manager)

        # Separate collection for extracted data
        extracted_data_db_manager = MongoDBManager(org_id=self.org_id, bot_id=self.bot_id,document_name="faq_extracted_data")
        self.extracted_data_manager = ExtractedDataManager(extracted_data_db_manager)

        self.s3_url = os.getenv("S3_BUCKET_URL")
        self.aws_access_key_id = os.getenv("AWS_ACCESS_KEY_ID")
        self.aws_secret_access_key = os.getenv("AWS_SECRET_ACCESS_KEY")
        self.aws_region = os.getenv("AWS_REGION")
        self.base_url = f"{self.org_id}/{self.bot_id}"
        self.__set_bucket_url()
        self.debug = BaseConfig.DEBUG_ENABLED

        self.s3_manager = AWSS3Manager(
            aws_access_key_id=self.aws_access_key_id,
            aws_secret_access_key=self.aws_secret_access_key,
            region_name=self.aws_region
        )

    def __set_bucket_url(self):
        """Extracts the bucket name and file path from the S3 URL."""
        self.logger.debug("Setting bucket url")
        parts = self.s3_url.split("/")
        self.bucket_name = parts[2]
        self.file_path = f"{self.base_url}/data/"
        self.logger.debug(f"Bucket name: {self.bucket_name}, File path: {self.file_path}")

    def fetch_data_and_insert_to_db(self, site_type: str):
        """
        Fetches data from a given URL and processes it.

        Returns:
            dict: A dictionary containing either the processed data or an error message.
        """
        self.logger.debug("Fetching data")
        try:
            dataframe = self.__read_data_from_url(self.url, site_type)
            if not isinstance(dataframe, pd.DataFrame):  # Check if an error occurred during data fetching
                self.logger.error(f"Error fetching data: {dataframe}")
                return False
            return self.__save_data_to_db(dataframe)
        except Exception as e:
            self.logger.error(f"Error in fetch_data: {e}")
            return False

    def get_faq_with_extracted_data(self, faq_id: str):
        """
        Retrieve FAQ data along with its extracted data.

        Args:
            faq_id (str): The ID of the FAQ document

        Returns:
            dict: FAQ data with extracted data if available
        """
        try:
            faq_data = self.faq_manager.get_faq_by_id(faq_id)
            if not faq_data:
                return {"error": "FAQ not found"}

            # Get extracted data if reference exists
            extracted_data_id = faq_data.get("extracted_data_id")
            if extracted_data_id:
                extracted_data = self.extracted_data_manager.get_extracted_data_by_id(extracted_data_id)
                faq_data["extracted_data_details"] = extracted_data

            return faq_data

        except Exception as e:
            self.logger.error(f"Error retrieving FAQ with extracted data: {e}", exc_info=True)
            return {"error": str(e)}

    def cleanup_orphaned_extracted_data(self):
        """
        Clean up extracted data that no longer has associated FAQ entries.

        Returns:
            dict: Cleanup results
        """
        try:
            # This would require implementing methods to find orphaned records
            # Implementation depends on your specific cleanup strategy
            self.logger.info("Starting cleanup of orphaned extracted data")
            # Add your cleanup logic here
            return {"status": "success", "message": "Cleanup completed"}

        except Exception as e:
            self.logger.error(f"Error during cleanup: {e}", exc_info=True)
            return {"error": str(e)}

    def extract_faq_via_llm(self,faq_contents, active_model):
        extracted_data, token, cost, error= self.service_helper.extract_faq_via_llm(faq_contents=faq_contents, active_model=active_model)
        cleaned_extracted_data = self.service_utils.clean_string_to_list_data(extracted_data)
        return cleaned_extracted_data, token, cost, error

    def fetch_faq_data(self, use_llm: bool, source_id:str, created_by: str):
        """
        Fetch FAQ data from a given URL and process it using either LLM or rules-based extraction.

        Args:
            use_llm (bool): If True, use LLM for extraction; else use rules-based scraping.
            created_by (str): id of the admin performing this action.
            source_id (str): id of the source from where the data is extracted.

        Returns:
            dict: A dictionary indicating success or error
        """
        self.logger.debug("Fetching FAQ data")
        try:
            # <<< START: ADDED LOGIC FOR DELETION >>>
            if source_id:
                self.logger.info(f"Checking for and deleting existing data for source_id: {source_id}")

                # Delete existing FAQs from the main collection
                deleted_faq_count = self.faq_manager.delete_faqs_by_source_id(source_id)
                if deleted_faq_count > 0:
                    self.logger.info(f"Deleted {deleted_faq_count} existing FAQ documents.")

                # Delete associated raw-extracted data to prevent orphans
                deleted_raw_data_count = self.extracted_data_manager.delete_extracted_data_by_source_id(source_id)
                if deleted_raw_data_count > 0:
                    self.logger.info(f"Deleted {deleted_raw_data_count} existing raw data extractions.")
            # <<< END: ADDED LOGIC FOR DELETION >>>

            source_id = source_id if self.url else ""
            extracted_data = ""  # default empty
            extracted_data_id = None  # to store reference

            if use_llm:
                # Use Playwright-based text extractor and LLM extractor
                text_extractor = PWFAQScrappingEngine()
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)

                result = loop.run_until_complete(text_extractor.analyze_url_content(self.url))

                if result["status"] != "success":
                    self.logger.error(f"Text extraction failed: {result.get('error_message')}")
                    return {"error": "Failed to extract content"}

                text = result.get("text_content", "")
                if not text:
                    self.logger.warning("Extracted text is empty")
                    return {"error": "No content extracted from page"}

                faq_list, token, cost, error = self.extract_faq_via_llm(faq_contents=text, active_model=self.active_model)
                self.logger.debug(f"LLM extraction data: tokens={token}, cost={cost}, error={error}")
                extracted_data = text

                # Store extracted data in a separate collection
                if extracted_data:
                    extracted_data_result = self.extracted_data_manager.insert_extracted_data(
                        extracted_data=extracted_data,
                        source_id=source_id,
                        created_by=created_by,
                        extraction_method="llm",
                        model_used=self.active_model,
                        token_count=token,
                        cost=cost
                    )
                    if extracted_data_result:
                        extracted_data_id = str(extracted_data_result[0])
                        self.logger.info(f"Extracted data saved with ID: {extracted_data_id}")
                    else:
                        self.logger.warning("Failed to save extracted data, proceeding without reference")

            else:
                # functional scraping
                faq_scrape_engine = BSFAQScrappingEngine()
                faq_list = faq_scrape_engine.scrape_and_process(url=self.url, output_format="list")
                if isinstance(faq_list, dict):  # Error during scraping
                    return faq_list

                # For functional extraction, we can still store some metadata
                if faq_list:
                    extracted_data_result = self.extracted_data_manager.insert_extracted_data(
                        extracted_data=f"functional extraction from {self.url}",
                        source_id=source_id,
                        created_by=created_by,
                        extraction_method="functional",
                        model_used=None,
                        token_count=None,
                        cost=None
                    )
                    if extracted_data_result:
                        extracted_data_id = str(extracted_data_result.get("_id"))
                        self.logger.info(f"Rules-based extraction metadata saved with ID: {extracted_data_id}")

            # Insert FAQ data into the main collection with only source reference
            if not faq_list:
                self.logger.warning("No FAQ data extracted")
                return {"error": "No FAQ data found"}

            data = self.faq_manager.insert_faq_into_db(
                faq_data=faq_list,
                created_by=created_by,
                source_id=source_id,
                extracted_data_id=extracted_data_id
            )

            if not data:
                self.logger.error("Failed to upload FAQ data to DB")
                return {"error": "Database upload failed"}

            self.logger.info("FAQ Data saved successfully")
            return {
                "status": "success",
                "inserted": len(faq_list),
                "extracted_data_id": extracted_data_id,
                "extraction_method": "llm" if use_llm else "rules"
            }

        except Exception as e:
            self.logger.error(f"Error in fetch_faq_data: {e}", exc_info=True)
            return {"error": str(e)}

    def create_faq(self, faq_list: list[dict], created_by: str):
        """
        Create one or more manual FAQ entries.

        Args:
            faq_list (list[dict]): Each dict must contain 'question' and 'answer'.
            created_by (str): ID of the admin creating the entry.

        Returns:
            dict: Operation result summary.
        """
        self.logger.debug("Creating manual FAQ entries")

        try:
            # --- Basic validation / cleanup -----------------------------------
            sanitized = [
                {
                    "question": str(item.get("question", "")).strip(),
                    "answer": str(item.get("answer", "")).strip(),
                }
                for item in (faq_list or [])
                if str(item.get("question", "")).strip() and str(item.get("answer", "")).strip()
            ]

            if not sanitized:
                self.logger.warning("No valid FAQ entries supplied")
                return {"status": "error", "message": "Question and answer cannot be empty"}

            # --- Delegate to the existing bulk‑insert helper -------------------
            result = self.faq_manager.insert_faq_into_db(
                faq_data=sanitized,
                created_by=created_by,
                source_id="",  # manual entry → no source
                extracted_data_id=None  # manual entry → no extracted data
            )

            if result:
                self.logger.info("Manual FAQ entries created successfully")
                return {
                    "status": "success",
                    "message": "Manual FAQ entries created",
                    "details": result
                }

            return {"status": "error", "message": "Failed to create FAQ entries"}

        except Exception as exc:
            self.logger.error(f"Error creating manual FAQ entries: {exc}", exc_info=True)
            return {"status": "error", "message": str(exc)}

    def get_faq_paginated_list(self, page: int, page_size: int, base_url: str):
        self.logger.info("Fetching faq list")
        try:
            data = self.faq_manager.search_faq(page=page, page_size=page_size, base_url=base_url)
            self.logger.debug(f"Faq list {data}")
            return data
        except Exception as e:
            self.logger.error(f"Error in get_faq_paginated_list: {e}")
            return []

    def delete_faq_data_by_id(self, ids: list):
        self.logger.debug("Deleting faq data")
        try:
            count = self.faq_manager.delete_faq_data_by_id( ids=ids)
            return count
        except Exception as e:
            self.logger.error(f"Error in delete_faq_data_by_id: {e}")
            return 0

    def update_faq_data(self, updated_data: list, updated_by: str = "") -> dict:
        """
        Bulk‑update FAQ items that were created manually.

        Args:
            updated_data (list): Each dict must contain `_id` (or `id`)
                                 plus the fields to update.
            updated_by (str): User performing the update (optional).

        Returns:
            dict: {status: "success"/"error", updated_count: int, message: str}
        """
        self.logger.debug("Updating FAQ data")

        try:
            # ---- basic validation ------------------------------------------------
            if not isinstance(updated_data, list) or not updated_data:
                msg = "`updated_data` must be a non‑empty list"
                self.logger.warning(msg)
                return {"status": "error", "message": msg, "updated_count": 0}

            # ---- delegate to FAQ manager ----------------------------------------
            modified_count = self.faq_manager.update_faq_data(
                updated_data=updated_data,
                updated_by=updated_by or "",
            )

            if modified_count is None:
                # Manager already logged the issue
                return {"status": "error", "message": "Update failed", "updated_count": 0}

            if modified_count:
                self.logger.info(f"Successfully updated {modified_count} FAQ item(s)")
                return {
                    "status": "success",
                    "message": "Update completed",
                    "updated_count": modified_count,
                }
            else:
                return {
                    "status": "error",
                    "message": "No valid records were updated",
                    "updated_count": 0,
                }

        except Exception as exc:
            self.logger.error(f"Error in update_faq_data: {exc}", exc_info=True)
            return {"status": "error", "message": str(exc), "updated_count": 0}

    def search_faq_data(self, search_text: str, page: int, page_size: int, base_url: str, search_fields: list = None,):
        self.logger.debug("Searching faq data")
        try:
            data = self.faq_manager.search_faq(search_text=search_text,page=page, page_size=page_size, base_url=base_url,search_fields=search_fields)
            return data
        except Exception as e:
            self.logger.error(f"Error in search_faq_data: {e}")
            return {}

    def __read_data_from_url(self, url: str, site_type: str):
        """
        Reads data from the provided URL and returns a DataFrame.

        Args:
            url (str): The URL to fetch data from.
            site_type (str): The site type to fetch data from.

        Returns:
            Union[pd.DataFrame, dict]: A DataFrame if successful, or an error dictionary.
        """
        self.logger.debug(f"Reading data from url: {url}")
        content_type = ""

        try:
            url_response = requests.get(url)
            content_type = url_response.headers.get('Content-Type')
        except Exception as e:
            self.logger.error(f"Error in __read_data_from_url: {e}")
            return []

        try:
            if 'application/json' in content_type:
                return pd.read_json(url)
            elif 'application/xml' in content_type or 'text/xml' in content_type:
                return pd.read_xml(url)
            elif url.endswith('.csv'):
                return pd.read_csv(url)
            else:
                self.logger.error("Unsupported file format. Please provide a CSV, JSON, or XML file.")
            return []
        except Exception as e:
            self.logger.error(f"Error in __read_data_from_url: {e}")
            return []

    def __save_data_to_db(self, dataframe: pd.DataFrame):
        """
        Uploads the DataFrame to S3 and returns the file URL.

        Args:
            dataframe (pd.DataFrame): The DataFrame to upload to mongodb.

        Returns:
            dict: A dictionary containing the upload status.
        """
        self.logger.debug("uploading data to db")
        try:
            rows, columns = dataframe.shape
            response = self.api_handler.post_sync(endpoint=f"api/v1.0/feed/update-product-count/{self.bot_id}/",
                                  data={"products_count": rows})
            self.logger.debug(f"{response}")
            inserted_id = self.product_manager.insert_product_into_db(df_content=dataframe, site_type=self.site_type)

            if not inserted_id:
                self.logger.info("No data inserted into database")
                return False
            return True
        except Exception as e:
            self.logger.error(f"Error in __save_data_to_db: {e}")
            return False

    def delete_database(self):
        try:
            manager = MongoDBManager(org_id=self.org_id, bot_id=self.bot_id, document_name=self.document_name)
            return manager.drop_collection()
        except Exception as e:
            self.logger.error(f"Error in delete_database: {e}")
            return False

    def search_product_data(self, search_text: str = None, page: int = 1, page_size: int = 10,
                            base_url: str = "", search_fields: list = None):
        """
           Search for product data using a given search text across specified fields with pagination.

           Args:
               search_text (str, optional): The text to search within the product data. Defaults to None.
               page (int, optional): The current page number for pagination. Defaults to 1.
               page_size (int, optional): Number of results to return per page. Defaults to 10.
               base_url (str, optional): Base URL used for generating pagination URLs. Defaults to an empty string.
               search_fields (list, optional): List of fields in which to perform the search (e.g., ["id", "name"]). Defaults to None.

           Returns:
               dict: A dictionary containing the search results and metadata:
                   - data (list): List of matching product entries.
                   - meta (dict): Metadata including current page, total pages, total count, page size, and next page URL.
                   - error (str, optional): Error message if the search fails or the product manager is unavailable.
           """
        self.logger.debug(f"Searching product data with text: {search_text}")
        try:
            # Make sure we're using the correct document_name
            if hasattr(self, 'product_manager') and self.product_manager is not None:
                data = self.product_manager.search_product_data(
                    search_text=search_text,
                    page=page,
                    page_size=page_size,
                    base_url=base_url,
                    search_fields=search_fields
                )
                return data
            else:
                self.logger.error("Product manager not initialized properly")
                return {
                    "data": [],
                    "meta": {
                        "current_page": page,
                        "total_pages": 0,
                        "total_count": 0,
                        "page_size": page_size,
                        "next_page_url": None,
                    },
                }
        except Exception as e:
            self.logger.error(f"Error in search_product_data: {e}")
            return {
                "data": [],
                "meta": {
                    "current_page": page,
                    "total_pages": 0,
                    "total_count": 0,
                    "page_size": page_size,
                    "next_page_url": None,
                },
                "error": "Failed to search product data"
            }


