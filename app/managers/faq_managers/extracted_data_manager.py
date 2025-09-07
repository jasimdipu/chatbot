from datetime import datetime, timezone
from typing import List, Dict, Any, Optional
from app.managers.mongodb_manager import MongoDBManager
from app.managers.faq_managers.base_manager import FaqBaseManager
from logging_config import logger


class ExtractedDataManager(FaqBaseManager):
    """
    Manager class for handling extracted data operations.
    Inherits common functionality from BaseManager.
    """

    def __init__(self, db_manager: MongoDBManager):
        """
        Initializes the manager with a database manager instance.

        Args:
            db_manager: An instance of MongoDBManager for database operations.
        """
        super().__init__(db_manager)

    def get_collection_name(self) -> str:
        """Returns the collection name for extracted data documents."""
        return "extracted_data"

    def insert_extracted_data(self, extracted_data: str, source_id: str, created_by: str,
                              extraction_method: str = "llm", model_used: str = None,
                              token_count: int = None, cost: float = None) -> Optional[str]:
        """
        Inserts raw-extracted data into the database.

        Args:
            extracted_data: The extracted data content.
            source_id: Source identifier.
            created_by: User creating the data.
            extraction_method: Method used for extraction.
            model_used: Model used for extraction.
            token_count: Token count if applicable.
            cost: Cost of extraction if applicable.

        Returns:
            str: Document ID if successful, None otherwise.
        """
        document = {
            "extracted_data": extracted_data,
            "source_id": source_id,
            "extraction_method": extraction_method,
            "model_used": model_used,
            "token_count": token_count,
            "cost": cost,
        }

        # Use base class method for insertion with audit fields
        return self.insert_document(document, created_by)

    def get_extracted_data_by_id(self, extracted_data_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieves extracted data by its document ID.
        Uses base class method.

        Args:
            extracted_data_id (str): The document ID.

        Returns:
            dict: The document if found, None otherwise.
        """
        return self.get_by_id(extracted_data_id)

    def get_extracted_data_by_source(self, source_id: str) -> List[Dict[str, Any]]:
        """
        Retrieves all extracted data documents for a specific source_id.
        Uses base class method.

        Args:
            source_id (str): The source URL or identifier.

        Returns:
            list: A list of extracted data documents.
        """
        return self.get_by_source_id(source_id)

    def delete_extracted_data_by_id(self, extracted_data_id: str) -> int:
        """
        Deletes a single extracted data document by its ID.
        Uses base class method.

        Args:
            extracted_data_id (str): The ID of the document to delete.

        Returns:
            int: The number of documents deleted (0 or 1).
        """
        return self.delete_by_id(extracted_data_id)

    def delete_extracted_data_by_source_id(self, source_id: str) -> int:
        """
        Deletes all extracted data associated with a specific source_id.
        Uses base class method.

        Args:
            source_id (str): The ID of the source to delete data for.

        Returns:
            int: The number of documents deleted.
        """
        return self.delete_by_source_id(source_id)

    def update_extracted_data(self, extracted_data_id: str, update_data: dict,
                              updated_by: str = None) -> int:
        """
        Updates an extracted data document.
        Uses base class method.

        Args:
            extracted_data_id (str): The ID of the document to update.
            update_data (dict): A dictionary of fields to update.
            updated_by (str): User performing the update.

        Returns:
            int: The number of documents modified (0 or 1).
        """
        return self.update_document_by_id(extracted_data_id, update_data, updated_by)

    def search_extracted_data(self, base_url: str, search_text: str = None, page: int = 1,
                              page_size: int = 10, search_fields: List[str] = None) -> Dict[str, Any]:
        """
        Searches extracted data with pagination.
        Uses base class method with extracted data specific search fields.

        Args:
            base_url: Base URL for pagination.
            search_text: Text to search for.
            page: Page number.
            page_size: Items per page.
            search_fields: Fields to search in (defaults to extracted_data and source_id).

        Returns:
            dict: Search results with pagination.
        """
        if search_fields is None:
            search_fields = ["extracted_data", "source_id", "extraction_method"]

        return self.search_documents(
            base_url=base_url,
            search_text=search_text,
            page=page,
            page_size=page_size,
            search_fields=search_fields
        )