import os
import sys
from typing import Type
import io
from dotenv import load_dotenv
import pickle
import shutil

# Get the parent directory of the current file
current_dir = os.path.dirname(os.path.realpath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, os.pardir))

# Add the parent directory to the Python path
sys.path.append(parent_dir)

from app.managers.aws_manager import AWSS3Manager
from config import BaseConfig

# Logger --------------------------------------------------
import logging
from logging_config import logger
# ---------------------------------------------------------

load_dotenv()


class ModelCrudService:
    def __init__(self, org_id: str, bot_id: str, model_url: any):
        self.logger = logger if not logger is None else logging.getLogger('ElxChatbot_Logger')
        self.model_url = model_url
        self.bot_id = bot_id
        self.org_id = org_id
        self.config = BaseConfig()

        self.s3_url = os.getenv("S3_BUCKET_URL")
        self.aws_access_key_id = os.getenv("AWS_ACCESS_KEY_ID")
        self.aws_secret_access_key = os.getenv("AWS_SECRET_ACCESS_KEY")
        self.aws_region = os.getenv("AWS_REGION")

        self.base_url = f"{self.org_id}/{self.bot_id}"
        self.local_folder_path = f"{self.config.MODEL_BASE_PATH}/{self.org_id}/{self.bot_id}"
        self.__set_bucket_url()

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
        print(f"Bucket name --- {self.bucket_name}")
        self.file_path = f"{self.base_url}/model/"

    def upload_model(self, model_name: str):
        """
        Fetches data from a given URL and processes it.

        Returns:
            dict: A dictionary containing either the processed data or an error message.
        """
        self.logger.debug("Uploading model")
        try:
            with open(self.model_url, 'rb') as f:
                model = pickle.load(f)

            # Get the latest model's S3 key
            new_model_path = f"{self.file_path}{model_name}"

            # Check if an "old" version exists and delete it
            old_model_path = f"{self.file_path}{model_name.replace('.pkl', '_old.pkl')}"
            try:
                self.s3_manager.delete_object(
                    bucket_name=self.bucket_name,
                    object_name=old_model_path
                )
            except Exception as e:
                self.logger.debug(f"No existing old model file found: {e}")

                # Download current model
                current_model = self.s3_manager.load_file(
                    bucket_name=self.bucket_name,
                    object_name=new_model_path
                )

                # Upload it as old model
                self.s3_manager.upload_file(
                    file_path=old_model_path,
                    bucket_name=self.bucket_name,
                    object_name=current_model
                )
            # Upload the new model
            return self.__add_model_to_s3(model, new_model_path)
        except Exception as e:
            self.logger.error(f"Error uploading model: {e}")

    def __add_model_to_s3(self, model, model_path):
        """
        Uploads the model to S3 and returns the file URL.

        Args:
            model: Any pickleable object
            model_path: The S3 key for the model file

        Returns:
            dict: A dictionary containing the upload status and S3 key.
        """
        self.logger.debug("Uploading the model to s3")
        try:
            # Serialize the model to bytes
            buffer = io.BytesIO()
            pickle.dump(model, buffer)
            buffer.seek(0)
            serialized_model = buffer.getvalue()

            # Use the AWSS3Manager to upload the file
            upload_success = self.s3_manager.upload_file(
                file_path=model_path,
                bucket_name=self.bucket_name,
                object_name=serialized_model
            )

            if not upload_success:
                self.logger.error(f"Failed to save model to S3")

            self.logger.info(f"Uploaded model to s3: s3://{self.bucket_name}/{model_path}")
        except Exception as e:
            self.logger.error(f"Error in __add_model_to_s3: {e}")

    def fetch_model_from_s3(self):
        """
        Fetches the file from S3 using AWSS3Manager.

        Returns:
            dict: The fetched data as a dictionary or an error message.
        """
        self.logger.debug("Fetching model from s3")
        try:
            model_path = f"{self.file_path}{self.org_id}_{self.bot_id}.pkl"
            serialized_model = self.s3_manager.load_file(
                bucket_name=self.bucket_name,
                object_name=model_path
            )

            # Deserialize the model
            buffer = io.BytesIO(serialized_model)
            model = pickle.load(buffer)

            temp_folder = os.getenv("TEMP_MODEL_BASE_PATH")
            os.makedirs(temp_folder, exist_ok=True)
            temp_file_path = os.path.join(temp_folder, f"{self.file_path}/{self.org_id}_{self.bot_id}.pkl")

            with open(temp_file_path, "wb") as f:
                pickle.dump(model, f)

            self.logger.info(f"Model fetched from s3: model_path: {self.org_id}_{self.bot_id}.pkl")
        except Exception as e:
            self.logger.error(f"Error in fetch_model_from_s3: {e}")

    def delete_model_from_s3(self):
        try:
            result = self.s3_manager.remove_folder(bucket_name=self.bucket_name, parent_folder=self.org_id,
                                                   subfolder_name=self.bot_id, dry_run=False)
            self.logger.debug(f"result --- {result}")
            return result
        except Exception as e:
            self.logger.error(f"No existing old model file found: {e}")
            return False

    def delete_model_directory(self):
        """
        Delete the subdirectory containing model files with exception handling.

        Removes the entire folder associated with this specific model,
        including all files and subdirectories within it.
        """
        try:
            # Construct the full path to the model's directory
            model_directory = self.local_folder_path

            # Check if the directory exists before attempting to remove
            if os.path.exists(model_directory):
                # Use shutil.rmtree to recursively delete the directory and its contents
                shutil.rmtree(model_directory)

                self.logger.info(f"Model directory deleted successfully: {model_directory}")

            else:
                self.logger.warning(f"Model directory does not exist: {model_directory}")

        except Exception as e:
            self.logger.error(f"Failed to delete model directory: {e}")
