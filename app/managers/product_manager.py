from typing import Type

import pandas as pd
import os
import sys
# Logger --------------------------------------------------
import logging
from logging_config import logger
# ---------------------------------------------------------

# Get the parent directory of the current file
current_dir = os.path.dirname(os.path.realpath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, os.pardir))

# Add the parent directory to the Python path
sys.path.append(parent_dir)

from app.managers.mongodb_manager import MongoDBManager
from app.managers.dynamic_mapping_manager import DynamicMappingManager
from app.managers.magento_mapping_manager import MagentoMappingManager


class ProductManager:
    def __init__(self, db_manager: MongoDBManager):
        self.db_manager = db_manager
        self.logger = logger if not logger is None else logging.getLogger('ElxChatbot_Logger')
        self.dynamicManager = DynamicMappingManager()
        self.magentoManager = MagentoMappingManager()

    def insert_product_into_db(self, df_content: pd.DataFrame, site_type: str = "shopify"):
        try:
            # Apply the method to each row and collect documents
            if site_type.lower() == "magento":
                documents = df_content.apply(lambda row: self.magentoManager.magento_structure_document(row), axis=1).to_list()
            else:
                documents = df_content.apply(lambda row: self.dynamicManager.dynamic_structure_document(row), axis=1).to_list()
            if self.db_manager.is_database_available:
                self.db_manager.drop_collection()
            inserted_ids = self.db_manager.insert_data(documents)
            return inserted_ids
        except Exception as e:
            self.logger.error(f"Error in insert_product_into_db: {e}")
            return []

    def search_product_data(self, search_text: str = None, page: int = 1, page_size: int = 10,
                            base_url: str = "", search_fields: list[str] = None):
        """
        Search product data by exact or partial match in IDs or Names, with pagination.

        Args:
            search_text (str, optional): Text to search for. If None or empty, returns all data.
            page (int): Page number for pagination (default: 1)
            page_size (int): Number of items per page (default: 10)
            base_url (str): Base URL for pagination links
            search_fields (List[str], optional): Fields to search in (default: ["id", "name"])

        Returns:
            Dict[str, Any]: Paginated search results and metadata.
        """
        try:
            # Default search fields
            if not search_fields:
                search_fields = ["id", "name"]

            # Initialize query
            query = {}

            # Only build a search query if search_text is provided
            if search_text and search_text.strip():
                # Case-insensitive partial match in specified fields
                search_conditions = [
                    {field: {"$regex": search_text, "$options": "i"}}
                    for field in search_fields
                ]

                # Combine conditions using OR
                query = {"$or": search_conditions}
                self.logger.info(f"Searching with query: {query}")
            else:
                self.logger.info("No search text provided, returning all product data.")

            # Get paginated results
            results = self.db_manager.fetch_paginated_data(
                page=page,
                page_size=page_size,
                query=query,
                base_url=base_url,
                need_id=True
            )

            self.logger.debug(f"Search results: {results}")
            return results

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


