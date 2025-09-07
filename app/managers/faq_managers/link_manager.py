from typing import List, Dict, Any, Optional
from urllib.parse import urlparse
from app.managers.mongodb_manager import MongoDBManager
from app.managers.faq_managers.base_manager import FaqBaseManager


class LinkManager(FaqBaseManager):
    """
    Manages all business logic for Link data operations.
    Inherits common functionality from FaqBaseManager.
    """

    def __init__(self, db_manager: MongoDBManager):
        """
        Initializes the LinkManager with a database manager instance.

        Args:
            db_manager: An instance of MongoDBManager for database operations.
        """
        super().__init__(db_manager)

    def get_collection_name(self) -> str:
        """Returns the collection name for Link documents."""
        return "faq_links"

    def _validate_url(self, url: str) -> bool:
        """
        Validates if a string is a valid URL.

        Args:
            url (str): The URL string to validate.

        Returns:
            bool: True if valid URL, False otherwise.
        """
        try:
            if not url or not url.strip():
                return False

            parsed = urlparse(url.strip())
            return bool(parsed.scheme and parsed.netloc)
        except Exception:
            return False

    def _normalize_url(self, url: str) -> str:
        """
        Normalizes a URL by adding https:// if no scheme is present.

        Args:
            url (str): The URL to normalize.

        Returns:
            str: Normalized URL.
        """
        url = url.strip()
        if not url.startswith(('http://', 'https://')):
            url = 'https://' + url
        return url

    def _generate_url_variations(self, url: str) -> set[str]:
        """
        Generates normalized variations of a URL for comprehensive matching.

        Args:
            url (str): The input URL.

        Returns:
            set[str]: A set of URL variations.
        """
        normalized_url = url.lower().strip().rstrip('/')

        # Ensure the URL starts with a scheme
        if not normalized_url.startswith(('http://', 'https://')):
            normalized_url = 'https://' + normalized_url

        variations = set()
        variations.add(normalized_url)

        # Add/remove www
        if '://www.' in normalized_url:
            variations.add(normalized_url.replace('://www.', '://'))
        if '://' in normalized_url and '://www.' not in normalized_url:
            variations.add(normalized_url.replace('://', '://www.'))

        # Add both http and https variants
        if normalized_url.startswith('https://'):
            variations.add(normalized_url.replace('https://', 'http://'))
        if normalized_url.startswith('http://'):
            variations.add(normalized_url.replace('http://', 'https://'))

        # Add trailing slash versions
        base_variations = list(variations)
        for variation in base_variations:
            variations.add(variation.rstrip('/') + '/')

        self.logger.debug(f"Checking for variations: {variations}")
        return variations

    def insert_link(self, link: str, created_by: str , need_normalization:bool = False) -> Optional[str]:
        """
        Inserts a single link into the database.

        Args:
            link (str): The URL to insert.
            created_by (str): User creating the link.
            need_normalization (bool): Whether the link should be normalized or not.

        Returns:
            str: Document ID if successful, None otherwise.
        """
        try:
            if need_normalization:
                normalized_link = self._normalize_url(link)

                document = {
                    "link": normalized_link,
                }
            else:
                document = {
                    "link": link,
                }

            # Use base class method for insertion with audit fields
            result = self.insert_document(document, created_by)
            if result:
                self.logger.info(f"Link inserted successfully with ID: {result[0]}")

            return result[0]

        except Exception as e:
            self.logger.error(f"Error inserting link: {e}", exc_info=True)
            return None

    def insert_multiple_links(self, links: List[str], created_by: str) -> Dict[str, Any]:
        """
        Inserts multiple links into the database.

        Args:
            links (List[str]): List of URLs to insert.
            created_by (str): User creating the links.

        Returns:
            dict: Summary of insertion results.
        """
        try:
            if not links:
                return {"inserted_count": 0, "failed_count": 0, "duplicates": 0, "invalid": 0}

            inserted_count = 0
            failed_count = 0
            duplicate_count = 0
            invalid_count = 0
            inserted_ids = []

            for link in links:

                normalized_link = self._normalize_url(link)

                # Check for duplicates
                if self.link_exists(normalized_link):
                    self.logger.warning(f"Duplicate link, skipping: {normalized_link}")
                    duplicate_count += 1
                    continue

                # Insert the link
                result = self.insert_link(normalized_link, created_by, True)
                if result:
                    inserted_count += 1
                    inserted_ids.append(result)
                else:
                    failed_count += 1

            self.logger.info(f"Bulk link insertion completed: {inserted_count} inserted, "
                             f"{failed_count} failed, {duplicate_count} duplicates, {invalid_count} invalid")

            return {
                "inserted_count": inserted_count,
                "failed_count": failed_count,
                "duplicates": duplicate_count,
                "invalid": invalid_count,
                "inserted_ids": inserted_ids
            }

        except Exception as e:
            self.logger.error(f"Error in bulk link insertion: {e}", exc_info=True)
            return {"inserted_count": 0, "failed_count": len(links), "duplicates": 0, "invalid": 0}

    def find_link(self, link: str):
        normalized_link = self._normalize_url(link)
        variations = list(self._generate_url_variations(normalized_link))
        query = {"link": {"$in": variations}}
        result = self.db_manager.find_document(query)
        if result:
            return result
        return None

    def link_exists(self, link: str) -> bool:
        """
        Checks if a link already exists in the database, considering URL variations.

        Args:
            link (str): The URL to check.

        Returns:
            bool: True if any variation of the link exists, False otherwise.
        """
        self.logger.debug("Checking if link exists")
        try:
            normalized_link = self._normalize_url(link)
            variations = list(self._generate_url_variations(normalized_link))
            query = {"link": {"$in": variations}}
            result = self.db_manager.find_document(query)
            self.logger.debug(f"---------------Link exists: {result}")
            return result is not None
        except Exception as e:
            self.logger.error(f"Error checking link existence: {e}", exc_info=True)
            return False

    def get_link_by_id(self, link_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieves a single link by its document ID.
        Uses base class method.

        Args:
            link_id (str): The string representation of the link's ObjectId.

        Returns:
            dict: The link document if found, otherwise None.
        """
        return self.get_by_id(link_id)

    def get_links_by_ids(self, ids: List[str]) -> List[str]:
        """
        Retrieves only the 'link' values for the given MongoDB ObjectIds.

        Args:
            ids (List[str]): List of document IDs as strings.

        Returns:
            list: List of link strings.
        """
        try:
            documents = self.get_by_ids(ids)
            return [doc["link"] for doc in documents if "link" in doc]
        except Exception as e:
            self.logger.error(f"Error fetching only links by IDs: {e}", exc_info=True)
            return []

    def get_all_links(self) -> List[Dict[str, Any]]:
        """
        Retrieves all links with optional pagination.

        Returns:
            list: List of link documents.
        """
        try:
            query = {}
            results = self.db_manager.find_documents(query)
            return list(results) if results else []
        except Exception as e:
            self.logger.error(f"Error retrieving all links: {e}", exc_info=True)
            return []

    def get_links_by_creator(self, created_by: str) -> List[Dict[str, Any]]:
        """
        Retrieves all links created by a specific user.

        Args:
            created_by (str): The user identifier.

        Returns:
            list: List of link documents created by the user.
        """
        try:
            query = {"created_by": created_by}
            results = self.db_manager.find_documents(query)
            return list(results) if results else []
        except Exception as e:
            self.logger.error(f"Error retrieving links by creator '{created_by}': {e}", exc_info=True)
            return []

    def search_links(self, base_url: str, search_text: str = None, page: int = 1,
                     page_size: int = 10, search_fields: List[str] = None, additional_query: dict = None) -> Dict[str, Any]:
        """
        Searches link data with pagination.
        Uses base class method with link-specific search fields.

        Args:
            base_url: Base URL for pagination.
            search_text: Text to search for.
            page: Page number.
            page_size: Items per page.
            search_fields: Fields to search in (default to link field).

        Returns:
            dict: Search results with pagination.
        """
        self.logger.debug("Searching link data")

        if search_fields is None:
            search_fields = ["link"]

        return self.search_documents(
            base_url=base_url,
            search_text=search_text,
            page=page,
            page_size=page_size,
            search_fields=search_fields,
            additional_query=additional_query
        )

    def update_link(self, link_id: str, new_link: str, updated_by: str) -> int:
        """
        Updates a link by its ID.

        Args:
            link_id (str): The ID of the link to update.
            new_link (str): The new URL.
            updated_by (str): User performing the update.

        Returns:
            int: Number of documents modified (0 or 1).
        """
        try:

            normalized_link = self._normalize_url(new_link)

            # Check if the new link already exists (excluding the current document)
            existing_link = self.db_manager.find_document({"link": normalized_link})
            if existing_link and str(existing_link.get("_id")) != link_id:
                self.logger.warning(f"Cannot update: link already exists: {normalized_link}")
                return 0

            update_data = {"link": normalized_link}
            return self.update_document_by_id(link_id, update_data, updated_by)

        except Exception as e:
            self.logger.error(f"Error updating link: {e}", exc_info=True)
            return 0

    def delete_link_by_id(self, link_id: str) -> int:
        """
        Deletes a single link by its ID.
        Uses base class method.

        Args:
            link_id (str): The ID of the link to delete.

        Returns:
            int: Number of documents deleted (0 or 1).
        """
        return self.delete_by_id(link_id)

    def delete_links_by_ids(self, ids: List[str], batch_size: int = 100) -> Optional[int]:
        """
        Delete multiple links by their MongoDB _id values.
        Uses base class method.

        Args:
            ids (List[str]): Document IDs as 24-char hex strings.
            batch_size (int): Number of IDs to a process per batch.

        Returns:
            int: Number of documents actually deleted.
        """
        return self.delete_by_ids(ids, batch_size)

    def delete_links_by_creator(self, created_by: str) -> int:
        """
        Deletes all links created by a specific user.

        Args:
            created_by (str): The user identifier.

        Returns:
            int: Number of documents deleted.
        """
        if not created_by:
            return 0

        try:
            self.logger.info(f"Attempting to delete all links created by: {created_by}")
            query = {"created_by": created_by}
            deleted_count = self.db_manager.delete_many(query)
            self.logger.info(f"Deleted {deleted_count} link(s) created by: {created_by}")
            return deleted_count
        except Exception as e:
            self.logger.error(f"Error deleting links for creator {created_by}: {e}")
            return 0

    def get_link_statistics(self) -> Dict[str, Any]:
        """
        Gets statistics about links in the database.

        Returns:
            dict: Statistics including total count, unique domains, etc.
        """
        try:
            # Get all links
            all_links = self.get_all_links()

            total_count = len(all_links)
            domains = set()
            creators = set()

            for link_doc in all_links:
                link_url = link_doc.get("link", "")
                created_by = link_doc.get("created_by", "")

                if link_url:
                    try:
                        parsed = urlparse(link_url)
                        if parsed.netloc:
                            domains.add(parsed.netloc)
                    except Exception:
                        pass

                if created_by:
                    creators.add(created_by)

            return {
                "total_links": total_count,
                "unique_domains": len(domains),
                "unique_creators": len(creators),
                "domains": list(domains),
                "top_creators": list(creators)  # Could be enhanced to show counts
            }

        except Exception as e:
            self.logger.error(f"Error getting link statistics: {e}", exc_info=True)
            return {"error": str(e)}

    def validate_and_categorize_links(self, check_accessibility: bool = False) -> Dict[str, Any]:
        """
        Validates all links and categorizes them by status.

        Args:
            check_accessibility: If True, attempts to check if URLs are accessible.

        Returns:
            dict: Categorized links by validation status.
        """
        try:
            all_links = self.get_all_links()

            valid_links = []
            invalid_links = []

            for link_doc in all_links:
                link_url = link_doc.get("link", "")

                if self._validate_url(link_url):
                    if check_accessibility:
                        # Could add HTTP request to check accessibility
                        # For now, just mark as valid if URL format is correct
                        valid_links.append(link_doc)
                    else:
                        valid_links.append(link_doc)
                else:
                    invalid_links.append(link_doc)

            return {
                "total_processed": len(all_links),
                "valid_count": len(valid_links),
                "invalid_count": len(invalid_links),
                "valid_links": valid_links,
                "invalid_links": invalid_links
            }

        except Exception as e:
            self.logger.error(f"Error validating links: {e}", exc_info=True)
            return {"error": str(e)}