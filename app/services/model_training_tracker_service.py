import logging
import os
from datetime import datetime, timezone
from typing import Dict, Any, Optional, List

from app.managers.mongodb_manager import MongoDBManager
from logging_config import logger


class ModelTrainingTracker:
    """Tracks and manages model training statuses in the database."""

    def __init__(self, bot_id: str):
        self.bot_id = bot_id
        self.logger = logger if not logger is None else logging.getLogger('ElxChatbot_Logger')
        self.db_manager = MongoDBManager(org_id="model_tracker_collection", bot_id="model", document_name="tracker")

    def _get_current_timestamp(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def start_training(self, model_type: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        """Records the start of model training, updating if a record exists."""
        try:
            if not self.db_manager.is_database_available():
                self.logger.info("Database not available. Creating database...")
                self.db_manager.get_database()

            query = {"bot_id": self.bot_id, "model_type": model_type}
            existing_data = self.db_manager.fetch_paginated_data(page=1, page_size=1, query=query, need_id=True)
            training_data = {
                "bot_id": self.bot_id,
                "model_type": model_type,
                "status": "in_progress",
                "start_time": self._get_current_timestamp(),
                "metadata": metadata or {}
            }

            if existing_data["data"]:
                training_data["id"] = existing_data["data"][0]["id"]
                self.db_manager.update_data( updated_data = [training_data])
                self.logger.info(f"Updated training record for {model_type} (bot_id: {self.bot_id})")
            else:
                self.db_manager.insert_data([training_data])
                self.logger.info(f"Model training started for {model_type} (bot_id: {self.bot_id})")
        except Exception as e:
            self.logger.error(f"Failed to record model start: {e}")

    def complete_training(self, model_type: str, success: bool, metadata: Optional[Dict[str, Any]] = None) -> None:
        """Records the completion of model training with success or failure."""
        try:
            if not self.db_manager.is_database_available():
                self.logger.info("Model Tracking database not available. Creating database...")
                self.db_manager.get_database()
            query = {"bot_id": self.bot_id, "model_type": model_type}
            existing_data = self.db_manager.fetch_paginated_data(page=1, page_size=1, query=query, need_id=True)


            update_data = {
                "id": existing_data["data"][0]["id"],
                "bot_id": self.bot_id,
                "model_type": model_type,
                "status": "completed" if success else "failed",
                "completion_time": self._get_current_timestamp(),
                "metadata": metadata or {}
            }
            self.db_manager.update_data( updated_data = [update_data])
            status_msg = "successfully" if success else "with failure"
            self.logger.info(f"Model training completed {status_msg} for {model_type} (bot_id: {self.bot_id})")
        except Exception as e:
            self.logger.error(f"Failed to record model completion: {e}")

    def get_training_status(self, model_type: str) -> Optional[Dict[str, Any]]:
        """Fetches the latest training status of a given model type."""
        try:
            if not self.db_manager.is_database_available():
                self.logger.info("Database not available. Creating database...")
                self.db_manager.get_database()

            query = {"bot_id": self.bot_id, "model_type": model_type}
            result = self.db_manager.fetch_paginated_data(page=1, page_size=1, query=query, need_id=False)
            if result["data"]:
                return result["data"][0]
            return None
        except Exception as e:
            self.logger.error(f"Failed to fetch training status: {e}")
            return None

    def get_all_training_history(self) -> List[Dict[str, Any]]:
        """Fetches the complete training history for the bot."""
        try:
            if not self.db_manager.is_database_available():
                self.logger.info("Database not available. Creating database...")
                self.db_manager.get_database()

            query = {"bot_id": self.bot_id}
            result = self.db_manager.fetch_paginated_data(page=1, page_size=100, query=query, need_id=False)
            self.logger.debug(
                f"Fetched training history for bot_id: {self.bot_id}, total records: {len(result['data'])}"
            )
            return result["data"] if "data" in result else []
        except Exception as e:
            self.logger.error(f"Failed to fetch training history: {e}")
            return []