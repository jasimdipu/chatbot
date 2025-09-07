import logging

import requests
import pandas as pd

from app.managers import AWSS3Manager
from app.managers.mongodb_manager import MongoDBManager
from app.managers.product_manager import ProductManager
from app.services.data_crud_services.base_service import BaseService
from app.services.external_api_handler import ExternalAPIHandler
from app.services.helper import ServiceHelper
from app.services.utils import ServiceUtils
from config import BaseConfig
from logging_config import logger


class ProductCRUDService(BaseService):
    def __init__(self, bot_id: str, org_id: str, document_name: str, url: str = None, site_type: str = "shopify", active_model: str = 'gpt'):
        super().__init__(org_id=org_id, bot_id=bot_id, document_name=document_name)
        self.logger = logger if not logger is None else logging.getLogger('ElxChatbot_Logger')
        self.url = url
        self.site_type = site_type
        self.config = BaseConfig()
        self.api_handler = ExternalAPIHandler(base_url=self.config.ADMIN_BASE_URL)
        self.active_model = active_model
        self.service_helper = ServiceHelper()
        self.service_utils = ServiceUtils()

        db_manager = MongoDBManager(org_id=self.org_id, bot_id=self.bot_id, document_name=document_name)
        self.product_manager = ProductManager(db_manager)

        self.s3_url = BaseConfig.S3_BUCKET_URL
        self.aws_access_key_id = BaseConfig.AWS_ACCESS_KEY_ID
        self.aws_secret_access_key = BaseConfig.AWS_SECRET_ACCESS_KEY
        self.aws_region = BaseConfig.AWS_REGION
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