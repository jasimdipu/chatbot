import logging
import asyncio
import os
import sys
import re
from collections import defaultdict
from typing import Dict, List, Any, Optional
from fastapi.responses import JSONResponse
from language import get_language_text

from app.engines.scrapping_engine.bs_faq_scrapping_engine import BSFAQScrappingEngine
from app.engines.scrapping_engine.pw_faq_scrapping_engine import PWFAQScrappingEngine
from app.managers.faq_managers.extracted_data_manager import ExtractedDataManager
from app.managers.faq_managers.faq_manager import FAQManager
from app.managers.faq_managers.link_manager import LinkManager
from app.managers.mongodb_manager import MongoDBManager
from app.services.data_crud_services.base_service import BaseService
from app.services.external_api_handler import ExternalAPIHandler
from app.services.helper import ServiceHelper
from app.services.utils import ServiceUtils
from config import BaseConfig
from logging_config import logger

# Get the parent directory of the current file
current_dir = os.path.dirname(os.path.realpath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, os.pardir))

# Add the parent directory to the Python path
sys.path.append(parent_dir)


class FaqCRUDService(BaseService):
    """
    Service class for FAQ CRUD operations.
    Handles business logic for FAQ data management including extraction, storage, and retrieval.
    """

    def __init__(self, bot_id: str, org_id: str, document_name: str = "faq", url: str = None,
                 site_type: str = "shopify", active_model: str = 'gpt'):
        """
        Initialize the FAQ CRUD service.

        Args:
            bot_id: Bot identifier
            org_id: Organization identifier
            document_name: Document name for main FAQ collection
            url: Optional URL for scraping
            site_type: Type of site being scraped
            active_model: Active LLM model for extraction
        """
        super().__init__(org_id=org_id, bot_id=bot_id, document_name=document_name)

        self.logger = logger if logger is not None else logging.getLogger('ElxChatbot_Logger')
        self.url = url
        self.site_type = site_type
        self.config = BaseConfig()
        self.api_handler = ExternalAPIHandler(base_url=self.config.ADMIN_BASE_URL)
        self.active_model = active_model
        self.service_helper = ServiceHelper()
        self.service_utils = ServiceUtils()

        # Initialize managers with updated architecture
        self._initialize_managers()

    def _initialize_managers(self) -> None:
        """Initialize FAQ and extracted data managers."""
        # Main FAQ collection manager
        faq_db_manager = MongoDBManager(
            org_id=self.org_id,
            bot_id=self.bot_id,
            document_name=self.document_name
        )
        self.faq_manager = FAQManager(faq_db_manager)

        # Separate collection for extracted data
        extracted_data_db_manager = MongoDBManager(
            org_id=self.org_id,
            bot_id=self.bot_id,
            document_name="faq_extracted_data"
        )
        self.extracted_data_manager = ExtractedDataManager(extracted_data_db_manager)

        links_db_manager = MongoDBManager(
            org_id=self.org_id,
            bot_id=self.bot_id,
            document_name="faq_links"
        )
        self.link_data_manager = LinkManager(links_db_manager)

    def get_faq_with_extracted_data(self, faq_id: str) -> Dict[str, Any]:
        """
        Retrieve FAQ data along with its extracted data.

        Args:
            faq_id: The ID of the FAQ document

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
                if extracted_data:
                    faq_data["extracted_data_details"] = extracted_data

            return faq_data

        except Exception as e:
            self.logger.error(f"Error retrieving FAQ with extracted data: {e}", exc_info=True)
            return {"error": str(e)}

    def get_faq_by_id(self, faq_id: str) -> Optional[Dict[str, Any]]:
        """
        Get a single FAQ by ID.

        Args:
            faq_id: FAQ document ID

        Returns:
            dict: FAQ document or None if not found
        """
        try:
            return self.faq_manager.get_faq_by_id(faq_id)
        except Exception as e:
            self.logger.error(f"Error getting FAQ by ID: {e}", exc_info=True)
            return None

    def get_faqs_by_source(self, source_id: str) -> List[Dict[str, Any]]:
        """
        Get all FAQs for a specific source.

        Args:
            source_id: Source identifier

        Returns:
            list: List of FAQ documents
        """
        try:
            return self.faq_manager.get_faqs_by_source(source_id)
        except Exception as e:
            self.logger.error(f"Error getting FAQs by source: {e}", exc_info=True)
            return []

    def cleanup_orphaned_extracted_data(self) -> Dict[str, Any]:
        """
        Clean up extracted data that no longer has associated FAQ entries.

        Returns:
            dict: Cleanup results
        """
        try:
            self.logger.info("Starting cleanup of orphaned extracted data")

            # Get all FAQ documents with extracted_data_id
            # This would require a custom query method in the manager
            # For now, returning a placeholder implementation

            cleanup_count = 0  # Implement actual cleanup logic here

            return {
                "status": "success",
                "message": f"Cleanup completed. Removed {cleanup_count} orphaned records"
            }

        except Exception as e:
            self.logger.error(f"Error during cleanup: {e}", exc_info=True)
            return {"error": str(e)}

    def extract_faq_via_llm(self, faq_contents: str, active_model: str) -> tuple:
        """
        Extract FAQ content using LLM.

        Args:
            faq_contents: FAQ content to process
            active_model: Active model identifier

        Returns:
            tuple: (extracted_data, token_count, cost, error_flag)
        """
        try:
            extracted_data, token, cost, error = self.service_helper.extract_faq_via_llm(
                faq_contents=faq_contents,
                active_model=active_model
            )
            cleaned_extracted_data = self.service_utils.clean_string_to_list_data(extracted_data)
            return cleaned_extracted_data, token, cost, error
        except Exception as e:
            self.logger.error(f"Error during FAQ extraction via LLM: {e}", exc_info=True)
            return "", 0.0, 0.0, True

    def upload_link_and_faq_data(self, use_llm: bool, created_by: str) -> Dict[str, Any]:
        """
        Fetch FAQ data from a URL and process it using either LLM or rules-based extraction.

        Args:
            use_llm: If True, use LLM for extraction; else use rules-based scraping
            created_by: ID of the admin performing this action

        Returns:
            dict: Operation result with success status, message, and optional data
        """
        self.logger.debug("Starting FAQ data upload process")

        try:

            link_inserted = self.link_data_manager.insert_link(link=self.url, created_by=created_by, need_normalization=True)
            if link_inserted:
                # Extract FAQ data
                extraction_result = self._extract_faq_data(use_llm, link_inserted, created_by)
                if not extraction_result["success"]:
                    link_deleted = self.link_data_manager.delete_link_by_id(link_id=link_inserted)
                    self.logger.debug(f"Link deleted: {link_deleted} because of link is not accessible")
                    return extraction_result
                extraction_data = extraction_result["data"]
                faq_list = extraction_data["faq_list"]
                extracted_data_id = extraction_data["extracted_data_id"][0]

                # Save FAQ data to database
                insert_result = self.faq_manager.insert_faq_into_db(
                    faq_data=faq_list,
                    created_by=created_by,
                    source_id=link_inserted or "",
                    extracted_data_id=extracted_data_id
                )

                if not insert_result:
                    self.logger.error("Failed to upload FAQ data to database")
                    link_deleted = self.link_data_manager.delete_link_by_id(link_id=link_inserted)
                    extracted_data_deleted = self.extracted_data_manager.delete_extracted_data_by_source_id(source_id=link_inserted)
                    self.logger.debug(f"Link deleted: {link_deleted} and extracted data deleted: {extracted_data_deleted} because of no data made")
                    return {"success": False, "details": f"Faq data upload failed for {self.url}"}

                self.logger.info("FAQ data saved successfully")
                return {
                    "success": True,
                    "message": "FAQ data saved successfully",
                    "data": {
                        "link": self.url
                    }
                }
            else:
                return {"success": False, "details": "Failed to upload faq link {self.url}"}

        except Exception as e:
            self.logger.error(f"Error in upload_faq_data: {e}", exc_info=True)
            return {"success": False, "details": "error while uploading FAQ data"}

    def _cleanup_existing_data(self, source_id: str) -> None:
        """Clean up existing data for a source."""
        self.logger.info(f"Cleaning up existing data for source_id: {source_id}")

        deleted_faq_count = self.faq_manager.delete_faqs_by_source_id(source_id)
        if deleted_faq_count > 0:
            self.logger.info(f"Deleted {deleted_faq_count} existing FAQ documents")

        deleted_raw_data_count = self.extracted_data_manager.delete_extracted_data_by_source_id(source_id)
        if deleted_raw_data_count > 0:
            self.logger.info(f"Deleted {deleted_raw_data_count} existing extracted data documents")

    def _extract_faq_data(self, use_llm: bool, source_id: str, created_by: str) -> Dict[str, Any]:
        """Extract FAQ data using specified method."""
        if use_llm:
            return self._extract_via_llm(source_id, created_by)
        else:
            return self._extract_via_scraping(source_id, created_by)

    def _extract_via_llm(self, source_id: str, created_by: str) -> Dict[str, Any]:
        """Extract FAQ data using LLM."""
        try:
            text_extractor = PWFAQScrappingEngine()
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

            result = loop.run_until_complete(text_extractor.analyze_url_content(self.url))

            if result["status"] != "success":
                error_msg = result.get("error_message", "This link is not accessible")
                self.logger.error(f"Text extraction failed: {error_msg}")
                return {"success": False, "details": error_msg + self.url}

            text = result.get("text_content", "")
            if not text:
                self.logger.warning("Extracted text is empty")
                return {"success": False, "details": f"No content extracted from page - {self.url}"}

            faq_list, token, cost, error = self.extract_faq_via_llm(
                faq_contents=text,
                active_model=self.active_model
            )

            if error:
                return {"success": False, "details": "data extraction failed"}

            # Save extracted data
            extracted_data_id = None
            if text:
                extracted_data_id = self.extracted_data_manager.insert_extracted_data(
                    extracted_data=text,
                    source_id=source_id or "",
                    created_by=created_by,
                    extraction_method="llm",
                    model_used=self.active_model,
                    token_count=int(token) if token else None,
                    cost=float(cost) if cost else None
                )

                if extracted_data_id:
                    self.logger.info(f"Extracted data saved with ID: {extracted_data_id}")

            return {
                "success": True,
                "data":{
                "faq_list": faq_list,
                "extracted_data_id": extracted_data_id
                }
            }

        except Exception as e:
            self.logger.error(f"Error in LLM extraction: {e}", exc_info=True)
            return {"success": False, "details": "Error while extracting FAQ data"}

    def _extract_via_scraping(self, source_id: str, created_by: str) -> Dict[str, Any]:
        """Extract FAQ data using rules-based scraping."""
        try:
            faq_scrape_engine = BSFAQScrappingEngine()
            faq_list = faq_scrape_engine.scrape_and_process(url=self.url, output_format="list")

            if isinstance(faq_list, dict):  # Error case
                return {"success": False, "message": "Scraping failed"}

            # Save extraction metadata
            extracted_data_id = None
            if faq_list:
                extracted_data_id = self.extracted_data_manager.insert_extracted_data(
                    extracted_data=f"Functional extraction from {self.url}",
                    source_id=source_id or "",
                    created_by=created_by,
                    extraction_method="functional",
                    model_used=None,
                    token_count=None,
                    cost=None
                )

                if extracted_data_id:
                    self.logger.info(f"Scraping metadata saved with ID: {extracted_data_id}")

            return {
                "success": True,
                "faq_list": faq_list or [],
                "extracted_data_id": extracted_data_id
            }

        except Exception as e:
            self.logger.error(f"Error in scraping extraction: {e}", exc_info=True)
            return {"success": False, "message": str(e)}

    def create_faq(self, faq_list: List[Dict[str, Any]], created_by: str) -> Dict[str, Any]:
        """
        Create one or more manual FAQ entries.

        Args:
            faq_list: List of FAQ items, each containing 'question' and 'answer'
            created_by: ID of the admin creating the entries

        Returns:
            dict: Operation result summary
        """
        self.logger.debug("Creating manual FAQ entries")

        try:
            # Validate and sanitize input
            sanitized = []
            for item in (faq_list or []):
                question = str(item.get("question", "")).strip()
                answer = str(item.get("answer", "")).strip()

                if question and answer:
                    sanitized.append({"question": question, "answer": answer})

            if not sanitized:
                self.logger.warning("No valid FAQ entries supplied")
                return {"status": "error", "message": "Question and answer cannot be empty"}

            # Insert FAQ entries
            result = self.faq_manager.insert_faq_into_db(
                faq_data=sanitized,
                created_by=created_by,
                source_id="",  # Manual entry has no source
                extracted_data_id=None  # Manual entry has no extracted data
            )

            if result:
                self.logger.info("Manual FAQ entries created successfully")
                return {
                    "status": "success",
                    "message": "Manual FAQ entries created successfully",
                    "details": result
                }

            return {"status": "error", "message": "Failed to create FAQ entries"}

        except Exception as exc:
            self.logger.error(f"Error creating manual FAQ entries: {exc}", exc_info=True)
            return {"status": "error", "message": str(exc)}

    def resolve_source_and_upload_faqs(
            self,
            faq_list: List[Dict[str, Any]],
            created_by: str,
            link: Optional[str] = "",
            source_id: Optional[str] = "",
            language: str = "english",
    ) -> Dict[str, Any]:
        try:
            # Reject if both source_id and a non-empty link is provided
            if source_id and (link or "") != "":
                self.logger.error("Both source_id and link provided; only one is allowed")
                return {
                    "status": "error",
                    "message": "Cannot provide both source_id and link. Please supply only one.",
                }

            final_source_id = source_id

            # Resolve source_id via link only if source_id not explicitly given
            if final_source_id == "":
                normalized_link = link or ""

                if normalized_link != "":
                    # Non-empty link: reuse if exists, else insert new
                    try:
                        existed_link = self.link_data_manager.find_link(link=normalized_link)
                        if existed_link:
                            final_source_id = existed_link.get("_id") or existed_link.get("id")
                        else:
                            # Insert new link
                            if hasattr(self.link_data_manager, "insert_link"):
                                inserted = self.link_data_manager.insert_link(
                                    link=normalized_link, created_by=created_by, need_normalization=True
                                )
                            elif hasattr(self.link_data_manager, "insert_document"):
                                inserted = self.link_data_manager.insert_document({"link": normalized_link}, created_by)
                            else:
                                self.logger.error("No method available to insert link")
                                return {
                                    "status": "error",
                                    "message": "Cannot insert link: no insertion method available",
                                }

                            final_source_id = ( inserted.get("_id") if isinstance(inserted, dict) else inserted
                                              ) or (inserted.get("id") if isinstance(inserted, dict) else None)
                    except Exception as e:
                        self.logger.error(f"Error resolving non-empty link '{normalized_link}': {e}", exc_info=True)
                        return {"status": "error", "message": f"Failed to resolve link"}
                else:
                    # Empty link: always insert new (no existence check)
                    try:
                        if hasattr(self.link_data_manager, "insert_link"):
                            inserted = self.link_data_manager.insert_link(
                                link="", created_by=created_by, need_normalization=False
                            )
                        elif hasattr(self.link_data_manager, "insert_document"):
                            inserted = self.link_data_manager.insert_document({"link": ""}, created_by)
                        else:
                            self.logger.error("No method available to insert empty link")
                            return {
                                "status": "error",
                                "message": "Cannot insert empty link: no insertion method available",
                            }

                        final_source_id = (
                                              inserted.get("_id") if isinstance(inserted, dict) else inserted
                                          ) or (inserted.get("id") if isinstance(inserted, dict) else None)
                    except Exception as e:
                        self.logger.error(f"Error inserting empty link: {e}", exc_info=True)
                        return {"status": "error", "message": f"Failed to insert empty link"}

            if not final_source_id:
                self.logger.error("Final source_id could not be resolved or created")
                return {"status": "error", "message": "source_id resolution failed"}

            # Enrich FAQ entries: only include `link` if source_id was not explicitly provided
            enriched = []
            include_link_field = not source_id
            for faq in faq_list:
                faq_copy = faq.copy()
                faq_copy["source_id"] = final_source_id
                if include_link_field:
                    faq_copy["link"] = link or ""
                enriched.append(faq_copy)

            # Insert into FAQ collection
            try:
                insert_result = self.faq_manager.insert_faq_into_db(
                    faq_data=enriched,
                    created_by=created_by,
                    source_id=final_source_id,
                    extracted_data_id=None,
                )
            except Exception as e:
                self.logger.error(f"Exception during FAQ insertion: {e}", exc_info=True)
                return {"status": "error", "message": f"Failed to insert FAQ entries"}

            if insert_result:
                return {
                    "status": "success",
                    "message": "FAQ data uploaded successfully",
                    "source_id": final_source_id,
                }
            else:
                self.logger.error("FAQ insertion returned falsy result")
                return {"status": "error", "message": "Failed to insert FAQ entries"}

        except Exception as exc:
            self.logger.error(f"Unhandled error in resolve_source_and_upload_faqs: {exc}", exc_info=True)
            return {"status": "error", "message": "Failed to insert FAQ entries" }

    def get_faq_paginated_list(self, page: int, page_size: int, base_url: str) -> Dict[str, Any]:
        """
        Get paginated list of FAQs.

        Args:
            page: Page number
            page_size: Number of items per page
            base_url: Base URL for pagination links

        Returns:
            dict: Paginated FAQ data
        """
        self.logger.info("Fetching paginated FAQ list")
        try:
            data = self.faq_manager.search_faq(
                base_url=base_url,
                page=page,
                page_size=page_size
            )
            self.logger.debug(f"FAQ list retrieved: {len(data.get('data', []))} items")
            return data
        except Exception as e:
            self.logger.error(f"Error in get_faq_paginated_list: {e}", exc_info=True)
            return {"data": [], "meta": {}, "error": str(e)}

    def get_faq_by_source_id_paginated(self, source_id: str, page: int, page_size: int, base_url: str) -> Dict[
        str, Any]:
        """
            Retrieves a paginated list of FAQ entries filtered by source_id.

            Args:
                source_id (str): The unique identifier used to filter FAQ records.
                page (int): The page number to retrieve.
                page_size (int): The number of FAQ entries per page.
                base_url (str): Base URL used for constructing pagination links.

            Returns:
                dict: A dictionary containing:
                    - 'data': A list of FAQ records.
                    - 'meta': Pagination metadata (e.g., total pages, current page).
                    - 'error': Error message if any occurred during retrieval.
    """
        return self.faq_manager.search_documents(
            base_url=base_url,
            page=page,
            page_size=page_size,
            additional_query={"source_id": source_id}
        )

    def get_faqs_from_empty_links(self, base_url: str, page: int = 1, page_size: int = 10, search_text="") -> Dict[str, Any]:
        """
        Retrieves FAQ documents that are associated with documents having empty link fields.

        Process:
        1. Find all documents with empty "link" field
        2. Extract their document_ids
        3. Use those document_ids as source_ids to find corresponding FAQ documents

        Args:
            base_url: Base URL for pagination links.
            page: Page number for pagination.
            page_size: Number of items per page.

        Returns:
            dict: FAQ results with pagination metadata, or error information.
        """
        self.logger.debug("Getting FAQs from documents with empty links")

        try:
            # Step 1: Find all documents with empty link field using search_links
            empty_link_query = {
                "$or": [
                    {"link": {"$exists": False}},
                    {"link": None},
                    {"link": ""},
                    {"link": {"$regex": r"^\s*$"}}  # matches whitespace-only strings
                ]
            }

            # Get all document IDs from documents with empty links
            document_ids = []
            current_page = 1
            max_page_size = 1000  # Use large page size to minimize API calls

            while True:
                # Use search_links with empty search_text and the empty_link_query
                result = self.link_data_manager.search_links(
                    base_url="",  # We don't need URLs for this internal operation
                    search_text=None,  # No text search needed
                    page=current_page,
                    page_size=max_page_size,
                    additional_query=empty_link_query
                )

                if "error" in result:
                    raise Exception(f"Error searching links: {result['error']}")

                # Extract document IDs from the current page
                page_ids = [doc.get("id") for doc in result.get("data", []) if doc.get("id")]
                document_ids.extend(page_ids)

                # Check if we've reached the last page
                meta = result.get("meta", {})
                if current_page >= meta.get("total_pages", 0) or not page_ids:
                    break

                current_page += 1

            # Step 2: We now have all document_ids
            self.logger.debug(f"Found {len(document_ids)} documents with empty links")

            # Step 3: Find FAQs using these document_ids as source_ids
            faq_query = {"source_id": {"$in": document_ids}}

            # Use the existing pagination method to get FAQ results
            result = self.faq_manager.search_documents(
                page=page,
                page_size=page_size,
                additional_query=faq_query,
                base_url=base_url,
                search_text=search_text,
                search_fields=["question", "answer"]
            )

            self.logger.debug(f"Found {result.get('meta', {}).get('total_count', 0)} FAQs associated with empty links")

            return result

        except Exception as e:
            err = f"Error getting FAQs from empty links: {e}"
            self.logger.error(err, exc_info=True)
            return {
                "data": [],
                "meta": {
                    "current_page": page,
                    "total_pages": 0,
                    "total_count": 0,
                    "page_size": page_size,
                    "next_page_url": None,
                },
                "error": err
            }



    def delete_faq_data_by_id(self, ids: List[str], language: str = "english") -> JSONResponse | dict:
        self.logger.debug(f"Deleting FAQ data for {len(ids)} IDs")

        try:
            count, not_found_ids = self.faq_manager.delete_faq_data_by_id(ids=ids)
            self.logger.info(f"Successfully deleted {count} FAQ entries")

            if count > 0 and not not_found_ids:
                return {
                    "message": get_language_text(language=language, text_key="delete_faq_data_success_message")
                }

            elif count == 0 and not_found_ids:
                return JSONResponse(
                    status_code=404,
                    content={
                        "details": {"message": "no ID found"}
                    }
                )

            else:
                return JSONResponse(
                    status_code=400,
                    content={
                        "details": {"message":get_language_text(language=language, text_key="delete_faq_data_failure_message"),
                                    }
                    }
                )

        except Exception as e:
            self.logger.error(f"Error in delete_faq_data_by_id: {e}", exc_info=True)
            return JSONResponse(
                status_code=500,
                content={
                    "message": get_language_text(language=language, text_key="delete_faq_data_failure_message"),
                    "details": "Internal server error."
                }
            )

    def update_faq_data(self, updated_data: List[Dict[str, Any]], updated_by: str = "") -> Dict[str, Any]:
        """
        Bulk update FAQ items.

        Args:
            updated_data: List of FAQ updates, each containing '_id' and update fields
            updated_by: User performing the update

        Returns:
            dict: Update result with status, count, and message
        """
        self.logger.debug("Updating FAQ data")

        try:
            # Basic validation
            if not isinstance(updated_data, list) or not updated_data:
                msg = "updated_data must be a non-empty list"
                self.logger.warning(msg)
                return {"status": "error", "message": msg, "updated_count": 0}

            # Perform bulk update
            modified_count = self.faq_manager.update_faq_data(
                updated_data=updated_data,
                updated_by=updated_by or "system"
            )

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

    def search_faq_data(self, search_text: str, page: int, page_size: int, base_url: str,
                        search_fields: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Search FAQ data with pagination.

        Args:
            search_text: Text to search for
            page: Page number
            page_size: Items per page
            base_url: Base URL for pagination
            search_fields: Fields to search in (optional)

        Returns:
            dict: Search results with pagination
        """
        self.logger.debug(f"Searching FAQ data with text: '{search_text}'")
        try:
            data = self.faq_manager.search_faq(
                base_url=base_url,
                search_text=search_text,
                page=page,
                page_size=page_size,
                search_fields=search_fields
            )
            self.logger.debug(f"Search returned {len(data.get('data', []))} results")
            return data
        except Exception as e:
            self.logger.error(f"Error in search_faq_data: {e}", exc_info=True)
            return {"data": [], "meta": {}, "error": str(e)}

    # Additional utility methods
    def get_extraction_statistics(self, source_id: str = None) -> Dict[str, Any]:
        """
        Get statistics about FAQ extractions.

        Args:
            source_id: Optional source ID to filter by

        Returns:
            dict: Statistics about extractions
        """
        try:
            if source_id:
                faqs = self.faq_manager.get_faqs_by_source(source_id)
                extracted_data = self.extracted_data_manager.get_extracted_data_by_source(source_id)
            else:
                # This would require additional methods in managers
                faqs = []
                extracted_data = []

            return {
                "total_faqs": len(faqs),
                "total_extractions": len(extracted_data),
                "source_id": source_id
            }

        except Exception as e:
            self.logger.error(f"Error getting extraction statistics: {e}", exc_info=True)
            return {"error": str(e)}

    def validate_faq_link(self, url: str) -> bool:
        """
        Checks if the given FAQ link exists.
        """
        self.logger.debug("Checking if FAQ link exists")
        return self.link_data_manager.link_exists(link=url)

    def get_all_faq_links(self, page: int, page_size: int, base_url: str, additional_query: dict = None):
        """
            Retrieves all FAQ links with pagination.

            Args:
                page (int): Current page number.
                page_size (int): Number of items per page.
                base_url (str): Base URL used for constructing pagination links.

            Returns:
                dict: A dictionary containing paginated FAQ link data and metadata.
            """
        return self.link_data_manager.search_links(base_url=base_url, page=page, page_size=page_size, additional_query=additional_query)

    def delete_link_and_related_data(self, source_id: str) -> Dict[str, Any]:
        """
        Deletes related data from the FAQ, extracted data, and link collections by source_id.

        Deletion order (sequential and dependent):
            1. FAQ documents
            2. Extracted data documents
            3. Link documents

        Args:
            source_id (str): The source ID used to delete related documents.

        Returns:
            Dict[str, Any]: Summary of deletion results or failure details.
        """
        self.logger.debug("Starting deletion of link and related data for source_id: %s", source_id)

        try:
            # Check if the link exists first
            if not self.link_data_manager.get_link_by_id(link_id=source_id):
                return {
                    "success": False,
                    "message": f"Source with ID {source_id} not found",
                    "error": "SOURCE_NOT_FOUND"
                }

            # Step 1: Delete FAQs
            faq_deleted_count = self.faq_manager.delete_faqs_by_source_id(source_id=source_id) or 0
            self.logger.info(f"Deleted {faq_deleted_count} FAQ documents for source_id: {source_id}")

            # Step 2: Delete Extracted Data
            extracted_deleted_count = self.extracted_data_manager.delete_extracted_data_by_source_id(source_id=source_id) or 0
            self.logger.info(f"Deleted {extracted_deleted_count} extracted data documents for source_id: {source_id}")

            # Step 3: Delete Link Data
            link_deleted_count = self.link_data_manager.delete_link_by_id(link_id=source_id) or 0
            self.logger.info(f"Deleted {link_deleted_count} link documents for source_id: {source_id}")

            return {
                "success": True,
                "data": {
                    "faq_deleted": faq_deleted_count,
                    "extracted_data_deleted": extracted_deleted_count,
                    "link_deleted": link_deleted_count
                }
            }

        except Exception as e:
            self.logger.error(f"Deletion failed for source_id {source_id}: {e}", exc_info=True)
            return {
                "success": False,
                "message": f"Deletion failed for source_id: {source_id}",
                "error": str(e)
            }



    # FAQ Search Section - Start

    def search_faq_comprehensive(self, base_url:str, search_query: str, page: int = 1, page_size: int = 10) -> Dict[str, Any]:
        """
        Comprehensive search across FAQ links, questions, and answers with highlighting.
        Returns paginated results grouped by links.

        Args:
            base_url (str): Base URL used for constructing pagination links.
            search_query (str): The search text to look for
            page (int): Page number for pagination (1-based)
            page_size (int): Number of links per page

        Returns:
            dict: Search results with pagination metadata
            Format: {
                'data': [
                    {
                        'link': 'https://example.com',
                        'link_id': 'source_id_123',
                        'faqs': [
                            {
                                'faq_id': 'faq_id_1',
                                'question': 'highlighted question',
                                'answer': 'highlighted answer'
                            }
                        ],
                        'total_matching_faqs': 5
                    }
                ],
                'meta': {
                    'current_page': 1,
                    'page_size': 10,
                    'total_links': 25,
                    'total_pages': 3,
                    'total_matching_faqs': 150
                }
            }
        """
        try:
            if not search_query or not search_query.strip():
                return {
                    'data': [],
                    'meta': {
                        'current_page': page,
                        'page_size': page_size,
                        'total_links': 0,
                        'total_pages': 0,
                        'total_matching_faqs': 0
                    }
                }

            search_query = search_query.strip()
            self.logger.info(f"Comprehensive FAQ search for query: '{search_query}'")

            # Step 1: Search in links
            matching_links = self._search_links(search_query)

            # Step 2: Search in FAQ questions and answers
            matching_faqs = self._search_faqs(search_query)

            # Step 3: Combine and organize results
            combined_results = self._combine_search_results(
                matching_links, matching_faqs, search_query
            )

            # Step 4: Apply pagination
            paginated_results = self._paginate_search_results(
                combined_results, page, page_size, base_url=base_url, search_query=search_query
            )

            return paginated_results

        except Exception as e:
            self.logger.error(f"Error in comprehensive FAQ search: {e}", exc_info=True)
            return {
                'data': [],
                'meta': {
                    'current_page': page,
                    'page_size': page_size,
                    'total_links': 0,
                    'total_pages': 0,
                    'total_matching_faqs': 0,
                    'error': str(e)
                }
            }

    def _search_links(self, search_query: str) -> List[Dict[str, Any]]:
        """Search for matching links."""
        try:
            # Create regex pattern for case-insensitive search
            pattern = re.compile(re.escape(search_query), re.IGNORECASE)

            # Search in link collection
            query = {"link": {"$regex": pattern}}
            matching_links = self.link_data_manager.db_manager.find_documents(query)

            results = []
            if matching_links:
                for link_doc in matching_links:
                    link_url = link_doc.get('link', '')
                    created_by = link_doc.get('created_by', '')
                    created_at = link_doc.get('created_at', '')
                    updated_by = link_doc.get('updated_by', '')
                    updated_at = link_doc.get('updated_at', '')
                    highlighted_link = self._highlight_text(link_url, search_query)

                    results.append({
                        'link_id': str(link_doc.get('_id')),
                        'link': highlighted_link,
                        'created_by': created_by,
                        'created_at': created_at,
                        'updated_by': updated_by,
                        'updated_at': updated_at,
                        'matched_in': 'link'
                    })

            self.logger.debug(f"Found {len(results)} matching links")
            return results

        except Exception as e:
            self.logger.error(f"Error searching links: {e}", exc_info=True)
            return []

    def _search_faqs(self, search_query: str) -> List[Dict[str, Any]]:
        """Search for matching FAQs in questions and answers."""
        try:
            # Create regex pattern for case-insensitive search
            pattern = re.compile(re.escape(search_query), re.IGNORECASE)

            # Search in FAQ collection (both question and answer fields)
            query = {
                "$or": [
                    {"question": {"$regex": pattern}},
                    {"answer": {"$regex": pattern}}
                ]
            }

            matching_faqs = self.faq_manager.db_manager.find_documents(query)
            results = []
            if matching_faqs:
                for faq_doc in matching_faqs:
                    question = faq_doc.get('question', '')
                    answer = faq_doc.get('answer', '')
                    source_id = faq_doc.get('source_id', '')
                    created_by = faq_doc.get('created_by', '')
                    created_at = faq_doc.get('created_at', '')
                    updated_by = faq_doc.get('updated_by', '')
                    updated_at = faq_doc.get('updated_at', '')

                    # Determine what matched
                    question_matches = bool(re.search(pattern, question))
                    answer_matches = bool(re.search(pattern, answer))

                    matched_in = []
                    if question_matches:
                        matched_in.append('question')
                    if answer_matches:
                        matched_in.append('answer')

                    # Highlight matching text
                    highlighted_question = self._highlight_text(question,
                                                                search_query) if question_matches else question
                    highlighted_answer = self._highlight_text(answer, search_query) if answer_matches else answer

                    results.append({
                        'faq_id': str(faq_doc.get('id')),
                        'source_id': source_id,
                        'question': highlighted_question,
                        'answer': highlighted_answer,
                        'created_by': created_by,
                        'created_at': created_at,
                        'updated_by': updated_by,
                        'updated_at': updated_at,
                        'matched_in': matched_in
                    })

            self.logger.debug(f"Found {len(results)} matching FAQs")
            return results

        except Exception as e:
            self.logger.error(f"Error searching FAQs: {e}", exc_info=True)
            return []

    def _highlight_text(self, text: str, search_query: str) -> str:
        """Add <b> tags around matching text."""
        if not text or not search_query:
            return text

        try:
            # Use case-insensitive replacement while preserving original case
            pattern = re.compile(re.escape(search_query), re.IGNORECASE)
            highlighted = pattern.sub(lambda m: f'<b>{m.group(0)}</b>', text)
            return highlighted
        except Exception as e:
            self.logger.error(f"Error highlighting text: {e}")
            return text

    from collections import defaultdict
    from typing import Any, Dict, List

    def _combine_search_results(self, matching_links: List[Dict], matching_faqs: List[Dict],
                                search_query: str) -> Dict[str, Dict]:
        """Combine link and FAQ search results, organizing by link."""
        try:
            # Dictionary to store results organized by source_id/link_id
            # Now includes placeholders for link metadata.
            combined = defaultdict(lambda: {
                'link': '',
                'link_id': '',
                'created_by': '',
                'created_at': '',
                'updated_by': '',
                'updated_at': '',
                'faqs': [],
                'link_matched': False,
                'total_matching_faqs': 0
            })

            # Add links that matched directly, now including their metadata
            for link_result in matching_links:
                link_id = link_result['link_id']
                combined[link_id].update({
                    'link': link_result['link'],
                    'link_id': link_id,
                    'created_by': link_result.get('created_by'),
                    'created_at': link_result.get('created_at'),
                    'updated_by': link_result.get('updated_by'),
                    'updated_at': link_result.get('updated_at'),
                    'link_matched': True
                })

            # Add FAQs and their corresponding links
            for faq_result in matching_faqs:
                source_id = faq_result['source_id']

                if source_id:  # Only process FAQs with a source link
                    # If we don't have the link info yet, fetch it along with its metadata
                    if source_id not in combined or not combined[source_id]['link']:
                        link_doc = self.link_data_manager.get_link_by_id(source_id)
                        if link_doc:
                            link_url = link_doc.get('link', '')
                            highlighted_link = self._highlight_text(link_url, search_query)
                            if '<b>' in highlighted_link:
                                combined[source_id]['link_matched'] = True

                            combined[source_id].update({
                                'link': highlighted_link,
                                'link_id': source_id,
                                'created_by': link_doc.get('created_by'),
                                'created_at': link_doc.get('created_at'),
                                'updated_by': link_doc.get('updated_by'),
                                'updated_at': link_doc.get('updated_at'),
                            })

                    # Add the FAQ with its own metadata to the link's results
                    combined[source_id]['faqs'].append(self._structure_faq_data(faq_result))
                    combined[source_id]['total_matching_faqs'] += 1

                else:
                    # Handle FAQs without a source_id (manual entries)
                    manual_key = f"manual_{faq_result['faq_id']}"
                    combined[manual_key].update({
                        'link': '',  # No link for manual entries
                        'link_id': '',
                        'created_by': '',
                        'created_at': '',
                        'updated_by': '',
                        'updated_at': '',
                        'faqs': [self._structure_faq_data(faq_result)],
                        'total_matching_faqs': 1
                    })

            return dict(combined)

        except Exception as e:
            self.logger.error(f"Error combining search results: {e}", exc_info=True)
            return {}

    def _structure_faq_data(self,faq_data) -> Dict:
        return {
                    'faq_id': faq_data['faq_id'],
                    'question': faq_data['question'],
                    'answer': faq_data['answer'],
                    'created_by': faq_data.get('created_by'),
                    'created_at': faq_data.get('created_at'),
                    'updated_by': faq_data.get('updated_by'),
                    'updated_at': faq_data.get('updated_at'),
                    'matched_in': faq_data['matched_in']
                }


    def _paginate_search_results(
            self,
            combined_results: Dict,
            page: int,
            page_size: int,
            base_url: str,
            search_query: str
    ) -> Dict[str, Any]:
        """Apply pagination to search results and clean up for final output."""
        try:
            results_list = []
            total_matching_faqs = 0

            # Calculate total FAQs and relevance score for sorting
            for link_id, data in combined_results.items():
                if not data.get('link', '').strip():
                    continue

                total_matching_faqs += data['total_matching_faqs']

                relevance_score = 0
                if data['link_matched']:
                    relevance_score += 100
                relevance_score += data['total_matching_faqs']

                results_list.append({
                    **data,
                    '_relevance_score': relevance_score
                })

            # Sort by relevance (descending)
            results_list.sort(key=lambda x: x['_relevance_score'], reverse=True)

            # Pagination logic
            total_links = len(results_list)
            total_pages = (total_links + page_size - 1) // page_size if total_links > 0 else 0

            start_idx = (page - 1) * page_size
            end_idx = start_idx + page_size
            paginated_data = results_list[start_idx:end_idx]

            # Clean up internal fields from the final output data
            for result in paginated_data:
                result.pop('_relevance_score', None)
                result.pop('link_matched', None)
                result.pop('total_matching_faqs', None)

            # **New:** Determine next and previous page numbers
            next_page = page + 1 if page < total_pages else None
            previous_page = page - 1 if page > 1 else None

            # Generate next page URL if available
            next_page_url = (
                f"{base_url}?page={next_page}&page_size={page_size}&search_text={search_query}"
                if next_page else None
            )

            return {
                'data': paginated_data,
                'meta': {
                    'current_page': page,
                    'page_size': page_size,
                    'total': total_links,
                    'total_pages': total_pages,
                    'total_matching_faqs': total_matching_faqs,
                    'has_next': bool(next_page),
                    'has_previous': bool(previous_page),
                    'next': next_page,  # Added
                    'previous': previous_page,  # Added
                    'next_page_url': next_page_url
                }
            }

        except Exception as e:
            self.logger.error(f"Error paginating search results: {e}", exc_info=True)
            return {
                'data': [],
                'meta': {
                    'current_page': page,
                    'page_size': page_size,
                    'total': 0,
                    'total_pages': 0,
                    'total_matching_faqs': 0,
                    'has_next': False,
                    'has_previous': False,
                    'next': None,  # Added
                    'previous': None,  # Added
                    'next_page_url': None,
                    'error': str(e)
                }
            }

    # Additional utility method for getting search suggestions
    def get_search_suggestions(self, partial_query: str, limit: int = 10) -> List[str]:
        """
        Get search suggestions based on partial query.

        Args:
            partial_query (str): Partial search text
            limit (int): Maximum number of suggestions to return

        Returns:
            List[str]: List of suggested search terms
        """
        try:
            if not partial_query or len(partial_query.strip()) < 2:
                return []

            suggestions = set()
            pattern = re.compile(re.escape(partial_query.strip()), re.IGNORECASE)

            # Get suggestions from FAQ questions and answers
            query = {
                "$or": [
                    {"question": {"$regex": pattern}},
                    {"answer": {"$regex": pattern}}
                ]
            }

            faqs = self.faq_manager.db_manager.find_documents(query)

            if faqs:
                for faq in faqs:
                    question = faq.get('question', '')
                    answer = faq.get('answer', '')

                    # Extract words that contain the partial query
                    for text in [question, answer]:
                        words = re.findall(r'\b\w*' + re.escape(partial_query) + r'\w*\b', text, re.IGNORECASE)
                        suggestions.update(word.lower() for word in words if len(word) >= len(partial_query))

                    if len(suggestions) >= limit:
                        break

            return list(suggestions)[:limit]

        except Exception as e:
            self.logger.error(f"Error getting search suggestions: {e}", exc_info=True)
            return []

    # FAQ Search Section - End




