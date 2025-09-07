import os
import torch
import logging
import pandas as pd
import numpy as np
from transformers import AutoTokenizer, AutoModel
from datasets import load_from_disk
from sentence_transformers.util import cos_sim as pytorch_cos_sim  # Ensure correct import

from app.managers.mongodb_manager import MongoDBManager
from logging_config import logger


class FaqRecommenderEngine:
    def __init__(self, org_id: str, bot_id: str):
        self.logger = logger if logger else logging.getLogger('ElxChatbot_Logger')
        self.org_id = org_id
        self.bot_id = bot_id

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        self.model_ckpt = "sentence-transformers/all-MiniLM-L6-v2"
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_ckpt)
        self.model = AutoModel.from_pretrained(self.model_ckpt).to(self.device)

        self.faq_dataset = None
        self.faq_embeddings = None
        self.faq_ids = None
        self.model_base_path = os.getenv("TEMP_MODEL_BASE_PATH", ".")
        self.file_path = f'{self.model_base_path}/{self.org_id}/{self.bot_id}'
        os.makedirs(self.file_path, exist_ok=True)

        self.mongodb_manager = MongoDBManager(org_id, bot_id, "faq")

    def cls_pooling(self, model_output):
        return model_output.last_hidden_state[:, 0]

    def get_query_embedding(self, query: str):
        encoded_input = self.tokenizer(query, padding=True, truncation=True, return_tensors="pt")
        encoded_input = {k: v.to(self.device) for k, v in encoded_input.items()}
        model_output = self.model(**encoded_input)
        return self.cls_pooling(model_output).detach().cpu().numpy()

    def load_models(self, model_name: str = "faq_recommender") -> None:
        try:
            file_path = f"{self.file_path}/{model_name}"
            if not os.path.exists(file_path):
                self.logger.error(f"Trained model not found: {file_path}")
                return

            self.faq_dataset = load_from_disk(file_path)

            # Debug log to inspect dataset columns
            self.logger.debug(f"Loaded dataset columns: {self.faq_dataset.column_names}")

            # Ensure 'id' column exists before accessing
            if "id" not in self.faq_dataset.column_names:
                self.logger.error(f"Missing 'id' column in dataset. Current columns: {self.faq_dataset.column_names}")
                return

            self.faq_embeddings = torch.tensor(self.faq_dataset["embeddings"]).to(self.device)
            self.faq_ids = self.faq_dataset["id"]
            self.logger.info(f"Model loaded successfully from {file_path}.")
        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")

    def recommend(self, query: str, top_n: int = 5):
        result = []
        try:
            self.load_models(model_name=f"faq_recommender_{self.org_id}_{self.bot_id}")

            if self.faq_embeddings is None or len(self.faq_embeddings) == 0:
                self.logger.error("FAQ embeddings are not loaded.")
                return {}

            # Fetch FAQ data from MongoDB
            self.faq_data = self.mongodb_manager.find_documents({})
            if not self.faq_data:
                self.logger.warning("No FAQ data available.")
                return {}

            df = pd.DataFrame(self.faq_data).reset_index(drop=True)

            # Compute query embedding
            query_embedding = self.get_query_embedding(query)
            query_embedding_tensor = torch.tensor(query_embedding).to(self.device)

            # Ensure faq_embeddings are on the correct device
            cosine_scores = pytorch_cos_sim(query_embedding_tensor, self.faq_embeddings).flatten()

            # Clamp top_n to avoid out-of-bounds error
            num_faqs = self.faq_embeddings.shape[0]
            top_n = min(top_n, num_faqs)

            # Get top results
            top_results = torch.topk(cosine_scores, k=top_n).indices.tolist()
            self.logger.info(f"Top K indices: {top_results}")

            # Ensure valid indices
            for idx in top_results:
                idx = int(idx)  # Ensure it's an integer
                if 0 <= idx < len(df):  # Check bounds
                    result.append({
                        "question": df.iloc[idx]["question"],
                        "answer": df.iloc[idx]["answer"],
                        "source_id": df.iloc[idx]["source_id"]
                    })
                else:
                    self.logger.warning(f"Index {idx} is out of bounds for FAQ dataset.")

            return result
        except Exception as e:
            self.logger.error(f"Recommendation failed: {e}")
            return result
