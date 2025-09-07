from typing import Type
import sys
import os
import boto3
from botocore.exceptions import ClientError
import logging
from logging_config import logger

# Get the parent directory of the current file
current_dir = os.path.dirname(os.path.realpath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, os.pardir))

# Add the parent directory to the Python path
sys.path.append(parent_dir)


class AWSS3Manager:
    def __init__(self, aws_access_key_id, aws_secret_access_key, region_name):
        self.logger = logger if not logger is None else logging.getLogger('ElxChatbot_Logger')
        self.s3_client = boto3.client(
            's3',
            aws_access_key_id=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key,
            region_name=region_name
        )

    def upload_file(self, file_path, bucket_name, object_name=None):
        if object_name is None:
            object_name = file_path

        try:
            print(f"{file_path}, {bucket_name}")
            self.s3_client.put_object(
                Bucket=bucket_name,
                Key=file_path,
                Body=object_name
            )
            self.logger.info(f"File {file_path} uploaded successfully to {bucket_name}")
            return True
        except ClientError as e:
            self.logger.error(f"Error uploading file {file_path}: {e}")
            return False

    def load_file(self, bucket_name, object_name):
        try:
            s3_object = self.s3_client.get_object(Bucket=bucket_name, Key=object_name)
            file_content = s3_object['Body'].read()
            self.logger.info(f"File {object_name} loaded successfully from {bucket_name} ")
            return file_content
        except ClientError as e:
            self.logger.error(f"Error downloading file {object_name}: {e}")
            return {}

    def list_objects(self, bucket_name, prefix=''):
        try:
            response = self.s3_client.list_objects_v2(Bucket=bucket_name, Prefix=prefix)
            return [obj['Key'] for obj in response.get('Contents', [])]
        except ClientError as e:
            self.logger.error(f"Error listing objects in bucket {bucket_name}: {e}")
            return []

    def delete_object(self, bucket_name, object_name):
        try:
            self.s3_client.delete_object(Bucket=bucket_name, Key=object_name)
            self.logger.debug(f"Object {object_name} deleted successfully from {bucket_name}")
            return True
        except ClientError as e:
            self.logger.error(f"Error deleting object {object_name}: {e}")
            return False

    def remove_folder(self, bucket_name, parent_folder, subfolder_name, dry_run: bool = False):
        """
        Deletes an S3 folder using the AWS CLI.
        :param bucket_name: Name of the S3 bucket.
        :param folder_name: Name of the folder to delete (prefix).
        """
        # Ensure proper path formatting
        parent_folder = parent_folder.rstrip('/') + '/'
        subfolder_name = subfolder_name.rstrip('/') + '/'
        full_path = f'{parent_folder}{subfolder_name}'

        try:
            # List objects in the specific subfolder
            paginator = self.s3_client.get_paginator('list_objects_v2')
            page_iterator = paginator.paginate(
                Bucket=bucket_name,
                Prefix=full_path
            )

            # Collect all objects to delete
            objects_to_delete = []
            for page in page_iterator:
                if 'Contents' in page:
                    for obj in page['Contents']:
                        objects_to_delete.append({'Key': obj['Key']})

            # Check if any objects exist
            if not objects_to_delete:
                self.logger.warning(f"No objects found in {full_path}")
                return False

            # Dry run - just log what would be deleted
            if dry_run:
                self.logger.info("Dry Run - Would delete the following objects:")
                for obj in objects_to_delete:
                    self.logger.info(f"  - {obj['Key']}")
                return True

            # Perform actual deletion in batches (S3 has a limit of 1000 objects per request)
            while objects_to_delete:
                batch = objects_to_delete[:1000]
                objects_to_delete = objects_to_delete[1000:]

                # Delete the batch of objects
                response = self.s3_client.delete_objects(
                    Bucket=bucket_name,
                    Delete={'Objects': batch}
                )

                # Log any errors in the batch deletion
                if 'Errors' in response:
                    for error in response['Errors']:
                        self.logger.error(f"Error deleting {error['Key']}: {error['Message']}")

            self.logger.info(f"Successfully deleted contents of {full_path}")
            return True

        except Exception as e:
            self.logger.error(f"Error deleting folder: {str(e)}")
            return False
