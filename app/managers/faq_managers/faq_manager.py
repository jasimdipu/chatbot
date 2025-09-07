from datetime import datetime, timezone
from typing import List, Dict, Any, Optional
from app.managers.mongodb_manager import MongoDBManager
from app.managers.faq_managers.base_manager import FaqBaseManager
from logging_config import logger


class FAQManager(FaqBaseManager):
    """
    Manages all business logic for FAQ data operations.
    Inherits common functionality from BaseManager.
    """

    def __init__(self, db_manager: MongoDBManager):
        """
        Initializes the FAQManager with a database manager instance.

        Args:
            db_manager: An instance of MongoDBManager for database operations.
        """
        super().__init__(db_manager)

    def get_collection_name(self) -> str:
        """Returns the collection name for FAQ documents."""
        return "faq"

    def insert_faq_into_db(self, faq_data: list, created_by: str, source_id: str,
                           extracted_data_id: str = None) -> Optional[Dict[str, Any]]:
        """
        Inserts a list of FAQ items into the database.

        Args:
            faq_data: List of FAQ items to insert.
            created_by: User creating the FAQs.
            source_id: Source identifier.
            extracted_data_id: Optional extracted data reference.

        Returns:
            dict: Status and count information, or None on failure.
        """
        try:
            inserted_count = 0
            failed_count = 0

            for faq_item in faq_data:
                try:
                    document = {
                        "question": faq_item.get("question", "").strip(),
                        "answer": faq_item.get("answer", "").strip(),
                        "source_id": source_id,
                        "extracted_data_id": extracted_data_id,
                    }

                    if not document["question"] or not document["answer"]:
                        self.logger.warning(f"Skipping FAQ item with empty question or answer: {faq_item}")
                        failed_count += 1
                        continue

                    # Use base class method for insertion with audit fields
                    result = self.insert_document(document, created_by)
                    if result:
                        inserted_count += 1
                    else:
                        failed_count += 1
                        self.logger.warning(f"Failed to insert FAQ item: {faq_item}")

                except Exception as item_error:
                    failed_count += 1
                    self.logger.error(f"Error inserting individual FAQ item: {item_error}")
                    continue

            if inserted_count > 0:
                self.logger.info(f"Successfully inserted {inserted_count} FAQ items. Failed: {failed_count}")
                return {"success":True, "data": {"inserted_count": inserted_count, "failed_count": failed_count}}
            else:
                self.logger.error("No FAQ items were inserted successfully")
                return {"success":False, "data": {"failed_count": failed_count}}

        except Exception as e:
            self.logger.error(f"Error inserting FAQ data: {e}", exc_info=True)
            return None

    def get_faq_by_id(self, faq_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieves a single FAQ by its document ID.
        Uses base class method.

        Args:
            faq_id (str): The string representation of the FAQ's ObjectId.

        Returns:
            dict: The FAQ document if found, otherwise None.
        """
        return self.get_by_id(faq_id)

    def get_faqs_by_source(self, source_id: str) -> List[Dict[str, Any]]:
        """
        Retrieves all FAQs for a specific source_id.
        Uses base class method.

        Args:
            source_id (str): The source identifier.

        Returns:
            list: A list of FAQ documents from the specified source.
        """
        return self.get_by_source_id(source_id)

    def search_faq(self, base_url: str, search_text: str = None, page: int = 1,
                   page_size: int = 10, search_fields: List[str] = None) -> Dict[str, Any]:
        """
        Searches FAQ data with pagination.
        Uses base class method with FAQ-specific search fields.

        Args:
            base_url: Base URL for pagination.
            search_text: Text to search for.
            page: Page number.
            page_size: Items per page.
            search_fields: Fields to search in (defaults to question and answer).

        Returns:
            dict: Search results with pagination.
        """
        self.logger.debug("Searching FAQ data")

        if search_fields is None:
            search_fields = ["question", "answer"]

        return self.search_documents(
            base_url=base_url,
            search_text=search_text,
            page=page,
            page_size=page_size,
            search_fields=search_fields
        )

    def update_faq_data(self, updated_data: List[Dict[str, Any]], updated_by: str,
                        batch_size: int = 100) -> int:
        """
        Bulk‑update FAQ documents.
        Uses base class method.

        Args:
            updated_data: List of FAQ updates.
            updated_by: ID of the admin doing the update.
            batch_size: Max docs per bulk‑write batch.

        Returns:
            int: Total number of modified documents.
        """
        return self.bulk_update(updated_data, updated_by, batch_size)

    def delete_faq_data_by_id(self, ids: List[str], batch_size: int = 100) -> Optional[int]:
        """
        Delete one or more FAQ documents by their MongoDB _id values.
        Uses base class method.

        Args:
            ids (List[str]): Document IDs as 24‑char hex strings.
            batch_size (int): Number of IDs to a process per batch.

        Returns:
            int: Number of documents actually deleted.
        """
        return self.delete_by_ids(ids, batch_size)

    def delete_faqs_by_source_id(self, source_id: str) -> int:
        """
        Deletes all FAQ documents associated with a specific source_id.
        Uses base class method.

        Args:
            source_id (str): The ID of the source to delete FAQs for.

        Returns:
            int: The number of documents deleted.
        """
        return self.delete_by_source_id(source_id)