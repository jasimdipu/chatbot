import logging

from app.managers.mongodb_manager import MongoDBManager
from logging_config import logger

class BaseService:
    def __init__(self, org_id, bot_id, document_name):
        self.bot_id = bot_id
        self.org_id = org_id
        self.document_name = document_name
        self.logger = logger if not logger is None else logging.getLogger('ElxChatbot_Logger')

    def delete_database(self):
        try:
            manager = MongoDBManager(org_id=self.org_id, bot_id=self.bot_id, document_name=self.document_name)
            return manager.drop_collection()
        except Exception as e:
            self.logger.error(f"Error in delete_database: {e}")
            return False