from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional
from bson import ObjectId
from app.managers.mongodb_manager import MongoDBManager
from logging_config import logger


class FaqBaseManager(ABC):
    """
    Abstract base class for all collection managers.
    Provides common database operations and utilities.
    """

    def __init__(self, db_manager: MongoDBManager, collection_name: str = None):
        """
        Initializes the BaseManager with a database manager instance.

        Args:
            db_manager: An instance of MongoDBManager for database operations.
            collection_name: Optional collection name override.
        """
        self.db_manager = db_manager
        self.logger = logger
        self.collection_name = collection_name

    @abstractmethod
    def get_collection_name(self) -> str:
        """
        Abstract method to return the collection name.
        Must be implemented by subclasses.
        """
        pass

    def _get_current_collection(self) -> str:
        """
        Returns the collection name, using override if provided.
        """
        return self.collection_name or self.get_collection_name()

    def _validate_object_id(self, id_str: str) -> bool:
        """
        Validates if a string is a valid MongoDB ObjectId.

        Args:
            id_str (str): The ID string to validate.

        Returns:
            bool: True if valid, False otherwise.
        """
        if not id_str:
            return False
        return ObjectId.is_valid(str(id_str))

    def _convert_to_object_id(self, id_str: str) -> Optional[ObjectId]:
        """
        Converts a string to ObjectId if valid.

        Args:
            id_str (str): The ID string to convert.

        Returns:
            ObjectId or None: ObjectId if valid, None otherwise.
        """
        if not self._validate_object_id(id_str):
            self.logger.warning(f"Invalid ObjectId format: {id_str}")
            return None
        return ObjectId(str(id_str))

    def _add_audit_fields(self, document: Dict[str, Any], created_by: str,
                          is_update: bool = False, updated_by: str = None) -> Dict[str, Any]:
        """
        Adds audit fields to a document.

        Args:
            document: The document to add audit fields to.
            created_by: User who created the document.
            is_update: Whether this is an update operation.
            updated_by: User who updated the document (for updates).

        Returns:
            dict: Document with audit fields added.
        """
        now = datetime.now(timezone.utc)

        if is_update:
            document["updated_by"] = updated_by or created_by
            document["updated_at"] = now
        else:
            document["created_by"] = created_by
            document["created_at"] = now
            document["updated_by"] = None
            document["updated_at"] = None
            document["meta_data"] = None

        return document

    def get_by_id(self, document_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieves a single document by its ID.

        Args:
            document_id (str): The document's ObjectId as string.

        Returns:
            dict or None: The document if found, otherwise None.
        """
        try:
            obj_id = self._convert_to_object_id(document_id)
            if not obj_id:
                return None

            query = {"_id": obj_id}
            return self.db_manager.find_document(query)
        except Exception as e:
            self.logger.error(f"Error retrieving document by ID '{document_id}': {e}", exc_info=True)
            return None

    def get_by_ids(self, ids: List[str], sort: List[tuple] = None) -> List[Dict[str, Any]]:
        """
        Retrieves multiple link documents by their MongoDB ObjectId values.

        Args:
            ids (List[str]): List of document IDs as strings.
            sort (List[tuple], optional): Sort order, e.g., [("timestamp", -1)].

        Returns:
            list: List of link documents matching the given IDs.
        """
        try:
            # Convert all string IDs to ObjectId
            object_ids = [ObjectId(i) for i in ids if ObjectId.is_valid(i)]

            if not object_ids:
                self.logger.warning("No valid ObjectIds provided.")
                return []

            query = {"_id": {"$in": object_ids}}
            return self.db_manager.find_documents(query, sort=sort)

        except Exception as e:
            self.logger.error(f"Error fetching links by IDs: {e}", exc_info=True)
            return []


    def get_by_source_id(self, source_id: str) -> List[Dict[str, Any]]:
        """
        Retrieves all documents for a specific source_id.

        Args:
            source_id (str): The source identifier.

        Returns:
            list: List of documents from the specified source.
        """
        try:
            query = {"source_id": source_id}
            results = self.db_manager.find_documents(query)
            return list(results) if results else []
        except Exception as e:
            self.logger.error(f"Error retrieving documents by source '{source_id}': {e}", exc_info=True)
            return []

    def delete_by_id(self, document_id: str) -> int:
        """
        Deletes a single document by its ID.

        Args:
            document_id (str): The ID of the document to delete.

        Returns:
            int: The number of documents deleted (0 or 1).
        """
        try:
            obj_id = self._convert_to_object_id(document_id)
            if not obj_id:
                return 0

            query = {"_id": obj_id}
            deleted_count = self.db_manager.delete_many(query)
            self.logger.info(f"Deleted {deleted_count} document(s) for ID: {document_id}")
            return deleted_count
        except Exception as e:
            self.logger.error(f"Error deleting document by ID: {e}", exc_info=True)
            return 0

    def delete_by_source_id(self, source_id: str) -> int:
        """
        Deletes all documents associated with a specific source_id.

        Args:
            source_id (str): The ID of the source to delete documents for.

        Returns:
            int: The number of documents deleted.
        """
        if not source_id:
            return 0

        try:
            self.logger.info(f"Attempting to delete all documents with source_id: {source_id}")
            query = {"source_id": source_id}
            deleted_count = self.db_manager.delete_many(query)
            self.logger.info(f"Deleted {deleted_count} document(s) for source_id: {source_id}")
            return deleted_count
        except Exception as e:
            self.logger.error(f"Error deleting documents for source_id {source_id}: {e}")
            return 0

    def delete_by_ids(self, ids: List[str], batch_size: int = 100) -> Optional[int]:
        """
        Delete multiple documents by their MongoDB _id values.

        Args:
            ids (List[str]): Document IDs as 24-char hex strings.
            batch_size (int): Number of IDs to process per batch.

        Returns:
            int: Number of documents actually deleted.
            0: Nothing deleted (no valid IDs).
            None: Unhandled exception occurred.
        """
        if not ids:
            return 0, []

        valid_ids = [id_str for id_str in ids if self._validate_object_id(id_str)]
        if not valid_ids:
            self.logger.warning("No valid ObjectId strings supplied for deletion.")
            return 0, ids  # treat all as not found

        try:
            deleted, not_found = self.db_manager.delete_data_by_id(valid_ids, batch_size=batch_size)
            self.logger.debug("delete_by_ids → deleted %s docs", deleted)
            return deleted, not_found
        except Exception as exc:
            self.logger.error("Error in delete_by_ids: %s", exc, exc_info=True)
            return None, ids  # if failure, assume all were not deleted

    def update_document_by_id(self, document_id: str, update_data: dict, updated_by: str = None) -> int:
        """
        Updates a single document by ID.

        Args:
            document_id (str): The ID of the document to update.
            update_data (dict): Dictionary of fields to update.
            updated_by (str): User performing the update.

        Returns:
            int: The number of documents modified (0 or 1).
        """
        try:
            obj_id = self._convert_to_object_id(document_id)
            if not obj_id:
                return 0

            # Add audit fields for update
            update_data = self._add_audit_fields(update_data.copy(), "", is_update=True, updated_by=updated_by)

            query = {"_id": obj_id}
            update_payload = {"$set": update_data}

            modified_count = self.db_manager.update_document(query, update_payload)
            return modified_count
        except Exception as e:
            self.logger.error(f"Error updating document: {e}", exc_info=True)
            return 0

    def bulk_update(self, updated_data: List[Dict[str, Any]], updated_by: str,
                    batch_size: int = 100) -> int:
        """
        Bulk update multiple documents using only allowed fields.

        Args:
            updated_data: List of updates, each must contain '_id' or 'id' key.
            updated_by: ID of the user doing the update.
            batch_size: Max documents per bulk-write batch.

        Returns:
            int: Total number of modified documents.

        Raises:
            ValueError: If any update contains disallowed fields.
        """
        try:
            if not updated_data:
                self.logger.warning("bulk_update called with empty update list")
                return 0

            allowed_fields = {"question", "answer", "updated_by", "updated_at"}
            prepared_updates: List[Dict[str, Any]] = []

            for item in updated_data:
                raw_id = item.get("_id") or item.get("id")
                obj_id = self._convert_to_object_id(str(raw_id)) if raw_id else None

                if not obj_id:
                    self.logger.warning(f"Skipping invalid _id in update item: {item}")
                    continue

                # Exclude ID keys
                update_fields = {k: v for k, v in item.items() if k not in ("_id", "id")}

                # Validate only allowed fields are present
                invalid_fields = set(update_fields) - allowed_fields
                if invalid_fields:
                    raise ValueError(
                        f"Invalid field(s) in update: {invalid_fields} - only {allowed_fields} are allowed.")

                if not update_fields:
                    self.logger.warning(f"No update fields supplied (besides _id) for item: {item}")
                    continue

                # Add audit metadata
                update_fields = self._add_audit_fields(update_fields, "", is_update=True, updated_by=updated_by)

                # Prepare for db_manager update
                prepared_updates.append({"id": obj_id, **update_fields})

            if not prepared_updates:
                self.logger.warning("No valid records to update after validation")
                return 0

            modified_count = self.db_manager.update_data(prepared_updates, batch_size=batch_size)
            self.logger.info(f"bulk_update modified {modified_count} documents")
            return modified_count

        except ValueError as ve:
            self.logger.error(f"Validation error in bulk_update: {ve}")
            raise  # Re-raise so the calling service can handle it appropriately

        except Exception as exc:
            self.logger.error(f"Error in bulk_update: {exc}", exc_info=True)
            return 0

    def insert_document(self, document: Dict[str, Any], created_by: str) :
        """
        Insert a single document with audit fields.

        Args:
            document: The document to insert.
            created_by: User creating the document.

        Returns:
            str or None: The inserted document ID if successful, None otherwise.
        """
        try:
            # Add audit fields
            document = self._add_audit_fields(document.copy(), created_by)

            result = self.db_manager.insert_data(document)
            if result:
                self.logger.info(f"Document inserted successfully with ID: {result}")
                return result

            self.logger.error("Failed to insert document.")
            return None

        except Exception as e:
            self.logger.error(f"Error inserting document: {e}", exc_info=True)
            return None

    def search_documents(self, base_url: str, search_text: str = None, page: int = 1,
                         page_size: int = 10, search_fields: List[str] = None,
                         additional_query: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Generic search method with pagination.

        Args:
            base_url: Base URL for pagination links.
            search_text: Text to search for.
            page: Page number.
            page_size: Number of items per page.
            search_fields: Fields to search in.
            additional_query: Additional query conditions.

        Returns:
            dict: Search results with pagination metadata.
        """
        try:
            query = additional_query.copy() if additional_query else {}

            if search_text and search_text.strip() and search_fields:
                search_conditions = [
                    {field: {"$regex": search_text, "$options": "i"}}
                    for field in search_fields
                ]

                if query:
                    # Combine with existing query using $and
                    query = {"$and": [query, {"$or": search_conditions}]}
                else:
                    query = {"$or": search_conditions}

            return self.db_manager.fetch_paginated_data(
                page=page,
                page_size=page_size,
                query=query,
                need_id=True,
                base_url=base_url
            )
        except Exception as e:
            self.logger.error(f"Error in search_documents: {e}")
            return {"data": [], "meta": {}, "error": str(e)}