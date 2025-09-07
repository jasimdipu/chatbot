import os
import sys
import re
from dotenv import load_dotenv

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from sentence_transformers import SentenceTransformer, util
import torch
from datasets import load_from_disk

import logging
import numpy as np
import pandas as pd
import pickle
from typing import Any, Type, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import OneHotEncoder
from sentence_transformers import SentenceTransformer

from app.managers.mongodb_manager import MongoDBManager
from logging_config import logger

nltk.download('stopwords')
nltk.download('punkt_tab')

# Get the parent directory of the current file
current_dir = os.path.dirname(os.path.realpath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, os.pardir))

# Add the parent directory to the Python path
sys.path.append(parent_dir)

load_dotenv()

class ProductRecommenderEngine:
    def __init__(self, org_id: str, bot_id: str):
        # Initialize logger
        self.logger = logger if not logger is None else logging.getLogger('ElxChatbot_Logger')
        self.combined_features = None
        self.org_id = org_id
        self.bot_id = bot_id
        self.stop_words = set(stopwords.words('english'))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        self.model = SentenceTransformer('sentence-transformers/multi-qa-mpnet-base-dot-v1').to(self.device)

        self.product_embeddings = None
        self.product_ids = None

        # Initialize models
        self.products_dataset = None

        # Define paths for saving models
        self.model_base_path = os.getenv("TEMP_MODEL_BASE_PATH", ".")
        self.file_path = f'{self.model_base_path}/{self.org_id}/{self.bot_id}'
        os.makedirs(self.file_path, exist_ok=True)

        # MongoDB manager initialization
        self.mongodb_manager = MongoDBManager(org_id, bot_id, "product")
        self.encoder = OneHotEncoder(sparse_output=False)
        self.default_columns = ['id', 'name', 'price', 'description','stock']


    def __fetch_data(self):
        """Fetch product data from MongoDB with exception handling."""
        try:
            products = self.mongodb_manager.find_documents(query={}, need_id=False)
            return products
        except Exception as e:
            self.logger.error(f"Failed to fetch data from MongoDB: {e}")
            return []

    def load_models(self, model_name: str = "model") -> None:
        """Load the trained model from disk using datasets.load_from_disk with exception handling."""
        try:
            file_path = f"{self.file_path}/{model_name}"

            if not os.path.exists(file_path):
                self.logger.error(f"Trained model not found: {file_path}")

            # Load the model using datasets.load_from_disk
            self.products_dataset = load_from_disk(file_path)
            self.product_embeddings = torch.tensor(self.products_dataset["embeddings"]).to(self.device)
            self.product_ids = self.products_dataset["id"]

            self.logger.debug(f"Model loaded successfully from {file_path}.")
        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")

    def recommend(self, query: str, query_intention, top_n: int = 2) :
        try:
            self.load_models(model_name=f"product_recommender_{self.org_id}_{self.bot_id}")
            products_data = self.__fetch_data()
            if not products_data:
                self.logger.warning("No product data available.")
                return {}

            df = pd.DataFrame.from_dict(products_data).reset_index(drop=True)

            # Base columns to always use
            columns_to_use = self.default_columns or list(df.columns)

            # Always ensure 'id' is present
            if 'id' not in columns_to_use:
                columns_to_use = ['id'] + columns_to_use

            # Optional dynamic columns
            optional_columns = ['parentId', 'parentName', 'collection', 'category', 'currency', 'stock_count','allPrices', 'image', 'url', 'price_range']
            available_optional_columns = [col for col in optional_columns if col in df.columns]

            # Combine default + available optional columns
            final_columns = list(set(columns_to_use + available_optional_columns))

            df = df[final_columns]

            # Ensure embeddings are available
            if self.product_embeddings is None or len(self.product_embeddings) == 0:
                self.logger.error("Product embeddings are not loaded.")
                return {}

            query_embedding = self.model.encode(query, convert_to_tensor=True).to(self.device)
            cos_scores = util.cos_sim(query_embedding, self.product_embeddings)[0]

            # Clamp top_n to avoid an out-of-bounds error
            num_data = self.product_embeddings.shape[0]
            top_n = min(top_n, num_data)

            top_results = torch.topk(cos_scores, k=top_n)
            indices = top_results.indices.cpu().numpy()

            valid_product_ids = [self.product_ids[idx] for idx in indices if idx < len(self.product_ids)]
            recommended_df = df[df["id"].isin(valid_product_ids)]
            filtered_list = self.__apply_price_filter(recommended_products=recommended_df, intention=query_intention)
            recommendations = {
                str(row["id"]): row for row in filtered_list
            }
            return recommendations
        except Exception as e:
            self.logger.error(f"Failed to apply recommendations: {e}")

    def __parse_price(self, price_str):
        try:
            price_str = str(price_str).strip()

            # Extract numeric part
            price_match = re.search(r'[\d.,]+', price_str)
            price = float(price_match.group().replace(',', '')) if price_match else 0.0

            # Extract currency part (any non-digit characters)
            currency_match = re.search(r'[^\d.,\s]+', price_str)
            currency = currency_match.group() if currency_match else ""

            return price, currency
        except Exception as e:
            self.logger.error(f"Failed to parse price: {e}")
            return 0.0, ""

    def __parse_price_range(self, range_str):
        try:
            range_str = str(range_str).strip()

            # Extract numbers that look like prices (with optional currency prefixes)
            # This pattern will find numbers even if they have currency symbols before them
            price_matches = re.findall(r'(?:[^\d]*)(\d+(?:\.\d{1,2})?)(?:[^\d\-\.]*)', range_str)

            # Find currency symbol/code - look for non-numeric characters at the beginning
            currency_match = re.search(r'^[^\d\s]+|[A-Za-z]{3}', range_str)

            # Convert found prices to float
            min_price = float(price_matches[0]) if len(price_matches) > 0 else 0.0
            max_price = float(price_matches[1]) if len(price_matches) > 1 else min_price

            # Extract currency from the match if found
            currency = currency_match.group().strip() if currency_match else ""

            self.logger.debug(f"Extracted prices: {min_price}, {max_price}, currency: {currency}")

            return min_price, max_price, currency
        except Exception as e:
            self.logger.error(f"Failed to parse price range: {e}")
            return 0.0, 0.0, ""

    def __apply_price_filter(self, recommended_products: pd.DataFrame, intention: dict) :
        """Apply price filtering on recommended products and return as a DataFrame."""
        try:
            min_price = intention.get('min_price', 0.0)
            max_price = intention.get('max_price', float('inf'))

            filtered_products = []

            for _, row in recommended_products.iterrows():
                raw_price = row.get("price", "0.0")
                raw_range = row.get("price_range", "")
                raw_currency = row.get("currency", "")

                # Parse values
                parsed_price, extracted_currency = self.__parse_price(raw_price)
                min_range, max_range, range_currency = self.__parse_price_range(raw_range)

                currency = raw_currency or extracted_currency or range_currency
                # Determine what to display
                if parsed_price != 0.0:
                    display_price = parsed_price
                    numeric_price = parsed_price
                elif min_range != 0.0 or max_range != 0.0:
                    display_price = f"{min_range} - {max_range}" if min_range != max_range else min_range
                    numeric_price = min_range
                else:
                    display_price = 0.0
                    numeric_price = 0.0

                if min_price and numeric_price < min_price:
                    continue
                if max_price and numeric_price > max_price:
                    continue
                # Append updated row with resolved price & currency
                row_dict = row.to_dict()
                row_dict.update({
                    "price": display_price,
                    "currency": currency
                })
                filtered_products.append(row_dict)
            return filtered_products

        except Exception as e:
            self.logger.error(f"Failed to apply price filter: {e}")
            return recommended_products  # Fallback to unfiltered
