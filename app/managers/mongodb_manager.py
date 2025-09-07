import logging
import os
import sys
from itertools import islice
from typing import List, Dict, Any, Optional

from bson import ObjectId
from pymongo import MongoClient, DESCENDING, UpdateOne
from dotenv import load_dotenv
from math import ceil
from pymongo.errors import ConnectionFailure, OperationFailure

from logging_config import logger
from config import BaseConfig

# Get the parent directory of the current file
current_dir = os.path.dirname(os.path.realpath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, os.pardir))

# Add the parent directory to the Python path
sys.path.append(parent_dir)

load_dotenv()


class MongoDBManager:
    """
    Handles all direct interactions with the MongoDB database.
    This version combines features from both provided MongoDBManager classes,
    focusing on robustness, efficiency, and clarity.
    """

    def __init__(self, org_id: str, bot_id: str, document_name: str):
        """
        Initializes the MongoDBManager with connection details.
        Args:
           org_id: organization id.
           bot_id: bot id.
           document_name: document name.
        """
        self.logger = logger or logging.getLogger('ElxChatbot_Logger')

        try:
            self.client = MongoClient(BaseConfig.MONGO_DB_URL)
            self.org_id = org_id.strip()
            self.bot_id = bot_id.strip()

            # New structure: org_id -> bot_id -> product
            self.db = self.client[self.org_id]
            self.bot_collection = self.db[self.bot_id]
            self.collection = self.bot_collection[document_name]

            self.logger.info(f"Successfully connected to MongoDB. Database: '{self.org_id}', Collection: '{document_name}'")
        except ConnectionFailure as e:
            self.logger.error(f"Could not connect to MongoDB: {e}")

    def get_database(self):
        """Get the MongoDB database for a specific org_id and bot_id."""
        return self.db

    def insert_data(self, documents: Any) -> List[str]:
        """
        Inserts one or many documents into the collection.
        Args:
            documents: A dict for a single document or a list of dicts for multiple documents.
        Returns:
            A list of inserted_ids (as strings). Returns empty list on failure.
        """
        try:
            if isinstance(documents, dict):  # single document
                res = self.collection.insert_one(documents)
                self.logger.debug(f"Inserted single document with ID: {res.inserted_id}")
                return [str(res.inserted_id)]
            elif isinstance(documents, list) and documents:  # list of documents
                res = self.collection.insert_many(documents)
                self.logger.debug(f"Inserted {len(res.inserted_ids)} documents.")
                return [str(_id) for _id in res.inserted_ids]
            else:
                self.logger.warning("No valid documents provided for insertion.")
                return []
        except OperationFailure as e:
            self.logger.error(f"Failed to insert document(s): {e}")
            return []
        except Exception as e:
            self.logger.error(f"An unexpected error occurred during insertion: {e}")
            return []

    def find_document(self, query: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Finds a single document matching the query.
        Returns None if no document is found. The '_id' field is converted to 'id' (string).
        """
        try:
            doc = self.collection.find_one(query)
            return self._serialize_document(doc, need_id=True) if doc else None
        except OperationFailure as e:
            self.logger.error(f"Failed to find document with query {query}: {e}")
            return None
        except Exception as e:
            self.logger.error(f"An unexpected error occurred while finding a document: {e}")
            return None

    def find_documents(self, query: Dict[str, Any], need_id:bool=True, sort: Optional[List[tuple]] = None) -> List[Dict[str, Any]]:
        """
        Finds multiple documents matching the query.
        Returns an empty list if no documents are found. The '_id' field is converted to 'id' (string).
        Args:
            query: The query dictionary to match documents.
            sort: A list of (field, direction) tuples for sorting. E.g., [("timestamp", DESCENDING)].
        """
        try:
            cursor = self.collection.find(query)
            if sort:
                cursor = cursor.sort(sort)
            return [self._serialize_document(doc, need_id=need_id) for doc in cursor]
        except OperationFailure as e:
            self.logger.error(f"Failed to find documents with query {query}: {e}")
            return []
        except Exception as e:
            self.logger.error(f"An unexpected error occurred while finding documents: {e}")
            return []

    def _serialize_document(self, doc: Dict[str, Any], need_id: bool = False) -> Dict[str, Any]:
        """
        Helper method to serialize MongoDB ObjectId to string and optionally remove _id.
        Args:
            doc: The document dictionary to serialize.
            need_id: If True, adds an 'id' field (string) and removes '_id'.
            If False, just remove '_id'.
        Returns:
            The serialized document.
        """
        if not doc:
            return doc

        # Create a copy to avoid modifying the original document in place,
        # which might be a cached pymongo object.
        serialized_doc = doc.copy()

        if "_id" in serialized_doc:
            if need_id:
                serialized_doc["id"] = str(serialized_doc["_id"])
            del serialized_doc["_id"]
        return serialized_doc

    def fetch_paginated_data(
            self,
            need_id: bool,
            query: Optional[Dict[str, Any]] = None,
            page: int = 1,
            page_size: int = 10,
            sort_field: str = "_id",
            sort_order: int = DESCENDING,
            base_url: str = ""
    ) -> Dict[str, Any]:
        """
        Fetch paginated data from the collection.
        """
        self.logger.debug("Fetching paginated data")
        self.logger.debug(f"------collection: {self.collection} ")

        try:
            if not isinstance(page, int) or page < 1:
                raise ValueError("Page must be a positive integer.")
            if not isinstance(page_size, int) or page_size < 1:
                raise ValueError("Page size must be a positive integer.")

            query = query or {}

            # ---------- total‑count for meta ----------
            total = self.collection.count_documents(query)
            total_pages = ceil(total / page_size) if total else 0

            # ---------- page fetch ----------
            cursor = (self.collection.find(query)
                      .sort(sort_field, sort_order)
                      .skip((page - 1) * page_size)
                      .limit(page_size))

            docs_for_page = list(cursor)  # materialize once
            self.logger.debug(f"Fetched {len(docs_for_page)} documents for page {page}")

            serialized_docs = [
                self._serialize_document(doc, need_id=need_id) for doc in docs_for_page
            ]

            next_page_url = (
                f"{base_url}?page={page + 1}&page_size={page_size}"
                if page < total_pages else None
            )

            next_page = page + 1 if page < total_pages else None
            previous_page = page - 1 if page > 1 else None

            return {
                "data": serialized_docs,
                "meta": {
                    "current_page": page,
                    "next": next_page,
                    "previous": previous_page,
                    "total": total,
                    "page_size": page_size,
                    "next_page_url": next_page_url,
                },
            }
        # ----------- error handling -----------
        except ValueError as ve:
            self.logger.error(f"Invalid pagination parameters: {ve}")
            return {
                "data": [],
                "meta": {
                    "current_page": page,
                    "total_pages": 0,
                    "total": 0,
                    "page_size": page_size,
                    "next_page_url": None,
                },
                "error": str(ve),
            }
        except OperationFailure as e:
            err = f"Failed to fetch paginated data from MongoDB: {e}"
            self.logger.error(err)
            return {
                "data": [],
                "meta": {
                    "current_page": page,
                    "total_pages": 0,
                    "total": 0,
                    "page_size": page_size,
                    "next_page_url": None,
                },
                "error": err,
            }
        except Exception as e:
            err = f"An unexpected error occurred during pagination: {e}"
            self.logger.error(err, exc_info=True)
            return {
                "data": [],
                "meta": {},
                "error": err,
            }

    def update_document(self, query: Dict[str, Any], update_payload: Dict[str, Any]) -> int:
        """
        Updates a single document matching the query with the given payload.
        Args:
            query: The query to find the document.
            update_payload: The $set, $inc, etc. operators for the update.
        Returns:
            The number of documents modified (0 or 1).
        """
        try:
            result = self.collection.update_one(query, update_payload)
            self.logger.debug(f"Matched: {result.matched_count}, Modified: {result.modified_count} for query {query}")
            return result.modified_count
        except OperationFailure as e:
            self.logger.error(f"Failed to update document with query {query} and payload {update_payload}: {e}")
            return 0
        except Exception as e:
            self.logger.error(f"An unexpected error occurred while updating a document: {e}")
            return 0

    def update_data(self, updated_data: List[Dict[str, Any]], batch_size: int = 100) -> int:
        """
        Updates multiple documents in MongoDB using bulk_write operations in batches.
        Each dictionary in `updated_data` must contain an 'id' field
        (as a string or ObjectId) and the fields to update (e.g., {"field": "new_value"}).
        Args:
            updated_data: List of dictionaries containing document updates.
                          Each dict must have an 'id' field and other fields to update.
            batch_size: Number of documents to process in each batch (default: 100).
        Returns:
            Total count of modified documents.
        """
        total_matched = total_modified = 0

        # Helper to create batches
        def _batch_iterator(data, size):
            iterator = iter(data)
            return iter(lambda: list(islice(iterator, size)), [])

        try:
            for batch in _batch_iterator(updated_data, batch_size):
                bulk_operations = []

                for update_item in batch:
                    try:
                        # Ensure 'id' exists and convert to ObjectId
                        document_id = update_item.get('id')
                        if not document_id:
                            self.logger.warning(f"Skipping update item due to missing 'id': {update_item}")
                            continue

                        document_id = ObjectId(document_id) if not isinstance(document_id, ObjectId) else document_id

                        # Extract update fields (excluding 'id')
                        update_fields = {k: v for k, v in update_item.items() if k != 'id'}

                        if update_fields:
                            bulk_operations.append(
                                UpdateOne(
                                    {"_id": document_id},
                                    {"$set": update_fields}  # Assuming $set operation for simplicity
                                )
                            )
                        else:
                            self.logger.warning(
                                f"Skipping update item as no fields to update found (besides 'id'): {update_item}")

                    except (KeyError, TypeError, ValueError) as e:
                        self.logger.error(f"Invalid update data format for item: {update_item}. Error: {str(e)}")
                        continue  # Continue to next item in batch

                if bulk_operations:
                    result = self.collection.bulk_write(bulk_operations, ordered=False)
                    total_matched += result.matched_count
                    total_modified += result.modified_count
                    self.logger.info(
                        f"Processed batch of {len(bulk_operations)} documents. Matched: {result.matched_count}, Modified: {result.modified_count}")

            self.logger.info(
                f"Bulk update completed. Total modified: {total_modified} of {total_matched} matched documents.")
            return total_modified

        except OperationFailure as e:
            self.logger.error(f"Batch update failed due to MongoDB operation error: {str(e)}")
            return 0
        except Exception as e:
            self.logger.error(f"An unexpected error occurred during batch update: {str(e)}")
            return 0

    def delete_data_by_id(self, ids: List[str], batch_size: int = 100) -> int:
        """
        Deletes documents by a list of string IDs, processing in batches.
        Args:
            ids: List of document IDs (as strings) to delete.
            batch_size: Number of IDs to process in each batch.
        Returns:
            Total number of documents deleted.
        """
        total_deleted = 0
        not_found_ids = []

        for start in range(0, len(ids), batch_size):
            batch_ids_str = ids[start:start + batch_size]

            valid_object_ids = []
            id_map = {}  # Map ObjectId back to string for not-found tracking
            for id_str in batch_ids_str:
                try:
                    oid = ObjectId(id_str)
                    valid_object_ids.append(oid)
                    id_map[oid] = id_str
                except (TypeError, ValueError):
                    self.logger.warning(f"Skipping invalid ID format: '{id_str}' in batch.")

            if not valid_object_ids:
                continue

            try:
                existing_docs = self.collection.find({"_id": {"$in": valid_object_ids}}, {"_id": 1})
                existing_ids = {doc["_id"] for doc in existing_docs}

                to_delete = list(existing_ids)
                missing_ids = [id_map[oid] for oid in valid_object_ids if oid not in existing_ids]
                not_found_ids.extend(missing_ids)

                if to_delete:
                    result = self.collection.delete_many({"_id": {"$in": to_delete}})
                    total_deleted += result.deleted_count
                    self.logger.debug(f"Deleted {result.deleted_count} documents in batch.")

            except OperationFailure as e:
                self.logger.error(f"Failed to delete batch of IDs {batch_ids_str}: {e}")
                continue
            except Exception as e:
                self.logger.error(f"Unexpected error during deletion: {e}")
                continue

        self.logger.info(f"Total documents deleted: {total_deleted}")
        return total_deleted, not_found_ids

    def delete_many(self, query: Dict[str, Any]) -> int:
        """
        Deletes multiple documents based on a given query.
        Args:
            query: The query dictionary to match documents for deletion.
        Returns:
            The number of documents deleted.
        """
        try:
            result = self.collection.delete_many(query)
            self.logger.info(f"Deleted {result.deleted_count} documents matching query: {query}")
            return result.deleted_count
        except OperationFailure as e:
            self.logger.error(f"Failed to delete documents with query {query}: {e}")
            return 0
        except Exception as e:
            self.logger.error(f"An unexpected error occurred during query-based deletion: {e}")
            return 0

    def is_database_available(self) -> bool:
        """
        Checks if the database connection is active and the collection is accessible
        by performing a simple find operation.
        """
        try:
            self.collection.find_one({})  # Cheap operation to check connectivity
            return True
        except ConnectionFailure as e:
            self.logger.error(f"Connection to MongoDB failed: {e}")
            return False
        except Exception as e:
            self.logger.error(f"Failed to access collection or database: {e}")
            return False

    def drop_collection(self) -> bool:
        """
        Deletes it (drops) the entire collection associated with this manager instance.
        WARNING: This operation is irreversible and will delete all data in the collection.
        Returns:
            True if the collection was successfully dropped, False otherwise.
        """
        try:
            self.collection.drop()
            self.logger.warning(f"Collection '{self.collection.name}' dropped successfully.")
            return True
        except OperationFailure as e:
            self.logger.error(f"Failed to drop collection '{self.collection.name}': {e}")
            return False
        except Exception as e:
            self.logger.error(f"An unexpected error occurred while dropping collection '{self.collection.name}': {e}")
            return False