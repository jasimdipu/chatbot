import logging
from logging_config import logger
import pandas as pd

import numpy as np
import torch

from app.managers.magento_mapping_manager import MagentoMappingManager
from app.managers.dynamic_mapping_manager import DynamicMappingManager
from app.training.base_model_manager import BaseModelManager
from transformers import AutoTokenizer, AutoModel
from datasets import Dataset


class ProductModelManager(BaseModelManager):
    def __init__(self, org_id, bot_id):
        super().__init__(org_id, bot_id, db_name=bot_id, document_name="product")
        self.model_type = "product"
        self.logger = logger if logger else logging.getLogger('BaseModelManager_Logger')

        self.model_ckpt = "sentence-transformers/multi-qa-mpnet-base-dot-v1"
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_ckpt)
        self.model = AutoModel.from_pretrained(self.model_ckpt)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        self.model.to(self.device)

    def cls_pooling(self,model_output):
        return model_output.last_hidden_state[:, 0]

    def get_embeddings(self,text_list):
        encoded_input = self.tokenizer(
            text_list, padding=True, truncation=True, return_tensors="pt"
        )
        encoded_input = {k: v.to(self.device) for k, v in encoded_input.items()}
        model_output = self.model(**encoded_input)
        return self.cls_pooling(model_output)

    def train_model(self, site_type: str):
        """Train TF-IDF and BERT models."""
        try:
            self.logger.info(f"Model training started")
            data = self._fetch_data(model_type=self.model_type)
            df = pd.DataFrame(data=data)
            lat_data = df.copy()
            if "_id" in lat_data.columns and not lat_data["_id"].isnull().all():
                lat_data.drop(columns="_id", inplace=True)
            lat_data['text'] = self.__generic_processor(dataframe=df, site_type=site_type)

            comments_dataset = Dataset.from_pandas(lat_data)

            embeddings_dataset = comments_dataset.map(
                lambda x: {"embeddings": self.get_embeddings(x["text"]).detach().cpu().numpy()[0]}
            )
            # Save models after training
            self.save_model(model_type=self.model_type, model_data=embeddings_dataset,
                            model_name=f"product_recommender_{self.org_id}_{self.bot_id}", site_type = site_type)
        except Exception as e:
            self.logger.error(f"Training failed: {e}")
            self.train_tracker.complete_training(model_type="product", success=False, metadata={"error_msg": f"Training failed {e}", "org_id": self.org_id })

    def __generic_processor(self, dataframe: pd.DataFrame, site_type):
        """Preprocess data based on site type."""
        try:
            text_features = self.__preprocess_product(dataframe, site_type)
            return text_features
        except Exception as e:
            self.logger.error(f"Failed to preprocess data from MongoDB: {e}")
            self.train_tracker.complete_training(model_type=self.model_type, success=False,
                                                 metadata={"org_id": self.org_id,
                                                           "error_msg": "Failed to preprocess data from MongoDB."})
            return None

    def __preprocess_product(self, data, site_type):
        """General preprocessing for a product, with dynamic adjustments based on site type."""
        try:
            text_features = ""
            mmm = MagentoMappingManager()
            dmm = DynamicMappingManager()
            if site_type.lower() == 'magento':
                text_features = mmm.analysis(data=data)
            else:
                text_features = dmm.analysis(data=data)
            return text_features
        except Exception as e:
            self.logger.error(f"Preprocessing failed: {e}")
            self.train_tracker.complete_training(model_type=self.model_type, success=False,
                                                 metadata={"org_id": self.org_id,
                                                           "error_msg": "Preprocessing failed."})
            return None
