from abc import ABC, abstractmethod
import os
from datasets import DatasetDict
import logging
from typing import Any, Dict, Optional, Type, List

from app.services import ModelCrudService
from app.services.external_api_handler import ExternalAPIHandler
from app.services.model_training_tracker_service import ModelTrainingTracker
from config import BaseConfig
from app.managers.mongodb_manager import MongoDBManager
from logging_config import logger


class BaseModelManager(ABC):
    def __init__(self, org_id: str, bot_id: str, db_name: str, document_name: str):
        self.logger = logger if logger else logging.getLogger('BaseModelManager_Logger')
        self.org_id = org_id
        self.bot_id = bot_id
        self.config = BaseConfig()
        self.folder_path = f"{self.config.MODEL_BASE_PATH}/{self.org_id}/{self.bot_id}"
        self.api_handler = ExternalAPIHandler(base_url=self.config.ADMIN_BASE_URL)
        self.mongodb_manager = MongoDBManager(org_id, bot_id, document_name)
        self.train_tracker = ModelTrainingTracker( bot_id=bot_id)
        os.makedirs(self.folder_path, exist_ok=True)

    @abstractmethod
    def train_model(self, *args, **kwargs) -> None:
        """Abstract method to train the model."""
        pass

    def _fetch_data(self, model_type: str) -> List[Dict[str, Any]]:
        """
        Fetch data from the MongoDB collection with exception handling.

        Args:
            query (Dict[str, Any], optional): MongoDB query to filter data. Default to {} (fetch all data).

        Returns:
            List[Dict[str, Any]]: List of product data fetched from MongoDB.
        """
        if self.mongodb_manager is None:
            self.logger.error("MongoDB collection is not initialized.")
            self.train_tracker.complete_training(model_type=model_type, success=False,
                                                 metadata={"org_id": self.org_id,
                                                           "error_msg": "MongoDB collection is not initialized."})

        try:
            data = self.mongodb_manager.find_documents(query={}, need_id=False)
            self.logger.info(f"Fetched {len(data)} records from MongoDB.")
            return data
        except Exception as e:
            self.logger.error(f"Failed to fetch data from MongoDB: {e}")
            self.train_tracker.complete_training(model_type=model_type, success=False,
                                                 metadata={"org_id": self.org_id,
                                                           "error_msg": "Failed to fetch data from MongoDB."})
            return []


    def save_model(self, model_type: str, model_data: DatasetDict, model_name: str = "model",
                   site_type: str = None) -> None:
        """Save the model to disk using datasets.save_to_disk with exception handling."""
        try:
            file_path = f"{self.folder_path}/{model_name}"
            old_file_path = f"{self.folder_path}/{model_name}_old"

            # Handle old model versions
            if os.path.exists(old_file_path):
                os.system(f"rm -r {old_file_path}")  # Remove the old model folder
            if os.path.exists(file_path):
                os.rename(file_path, old_file_path)  # Rename current model as old

            # Save the new model using datasets.save_to_disk
            model_data.save_to_disk(file_path)

            self.train_tracker.complete_training(
                model_type=model_type,
                success=True,
                metadata={"error_msg": "", "org_id": self.org_id}
            )

            self.logger.info(f"Model saved successfully at {file_path}.")
        except Exception as e:
            self.logger.error(f"Failed to save model: {e}")
            self.train_tracker.complete_training(
                model_type=model_type,
                success=False,
                metadata={"error_msg": "Failed to save model.", "org_id": self.org_id}
            )

