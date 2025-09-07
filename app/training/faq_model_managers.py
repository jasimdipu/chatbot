import logging
import torch
import pandas as pd
import numpy as np
from transformers import AutoTokenizer, AutoModel
from datasets import Dataset
import gc
from typing import List
import math

from app.training.base_model_manager import BaseModelManager
from logging_config import logger


class FAQModelManager(BaseModelManager):
    def __init__(self, org_id: str, bot_id: str, batch_size: int = 32, max_length: int = 512):
        super().__init__(org_id, bot_id, db_name=bot_id, document_name="faq")
        self.model_type = "faq"
        self.logger = logger if logger else logging.getLogger('ElxChatbot_Logger')

        # Memory optimization parameters
        self.batch_size = batch_size
        self.max_length = max_length

        self.model_ckpt = "sentence-transformers/all-MiniLM-L6-v2"
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_ckpt)

        # Device selection with memory considerations
        self.device = self._get_optimal_device()

        # The Model will be loaded only when needed
        self.model = None

    def _get_optimal_device(self):
        """Select a device based on available memory."""
        if torch.cuda.is_available():
            # Check CUDA memory
            total_memory = torch.cuda.get_device_properties(0).total_memory
            allocated_memory = torch.cuda.memory_allocated(0)
            free_memory = total_memory - allocated_memory

            # Only use CUDA if we have sufficient free memory (>2GB for this model)
            if free_memory > 2 * 1024 ** 3:  # 2GB
                self.logger.info(f"Using CUDA. Free memory: {free_memory / 1024 ** 3:.2f}GB")
                return torch.device("cuda")
            else:
                self.logger.warning(f"Limited CUDA memory ({free_memory / 1024 ** 3:.2f}GB), falling back to CPU")

        if torch.backends.mps.is_available():
            return torch.device("mps")

        return torch.device("cpu")

    def _load_model(self):
        """Load model only when needed and with memory optimization."""
        if self.model is None:
            self.logger.info(f"Loading model on {self.device}")
            self.model = AutoModel.from_pretrained(self.model_ckpt)

            # Enable memory efficient attention if available
            if hasattr(self.model.config, 'use_memory_efficient_attention'):
                self.model.config.use_memory_efficient_attention = True

            self.model.to(self.device)
            self.model.eval()  # Set to evaluation mode

            # Clear cache after loading
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

    def unload_model(self):
        """Unload model to free memory."""
        if self.model is not None:
            del self.model
            self.model = None
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            self.logger.info("Model unloaded to free memory")

    def cls_pooling(self, model_output):
        return model_output.last_hidden_state[:, 0]

    def get_embeddings(self, text_list: List[str]) -> np.ndarray:
        """Generate embeddings for a list of text with memory optimization."""
        if not isinstance(text_list, list) or not all(isinstance(t, str) for t in text_list):
            raise ValueError("text_list must be a list of strings.")

        self._load_model()

        all_embeddings = []

        try:
            # Process in batches to manage memory
            num_batches = math.ceil(len(text_list) / self.batch_size)

            with torch.no_grad():  # Disable gradient computation
                for i in range(num_batches):
                    start_idx = i * self.batch_size
                    end_idx = min((i + 1) * self.batch_size, len(text_list))
                    batch_texts = text_list[start_idx:end_idx]

                    self.logger.info(f"Processing batch {i + 1}/{num_batches} ({len(batch_texts)} texts)")

                    # Tokenize with memory-conscious settings
                    encoded_input = self.tokenizer(
                        batch_texts,
                        padding=True,
                        truncation=True,
                        max_length=self.max_length,
                        return_tensors="pt"
                    )

                    # Move to a device
                    encoded_input = {k: v.to(self.device) for k, v in encoded_input.items()}

                    # Get embeddings
                    model_output = self.model(**encoded_input)
                    batch_embeddings = self.cls_pooling(model_output).detach().cpu().numpy()

                    all_embeddings.append(batch_embeddings)

                    # Clear intermediate tensors
                    del encoded_input, model_output

                    # Clear GPU cache periodically
                    if self.device.type == "cuda" and (i + 1) % 10 == 0:
                        torch.cuda.empty_cache()

            # Concatenate all embeddings
            final_embeddings = np.vstack(all_embeddings)

            # Final cleanup
            del all_embeddings
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

            return final_embeddings

        except Exception as e:
            self.logger.error(f"Error generating embeddings: {e}")
            raise
        finally:
            # Always unload model after use to free memory
            self.unload_model()

    def train_model(self):
        """Train Sentence Transformer model for FAQ with memory optimization."""
        try:
            self.logger.info("FAQ model training started")

            # Check available memory before starting
            if self.device.type == "cuda":
                free_memory = torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated(0)
                self.logger.info(f"Available CUDA memory: {free_memory / 1024 ** 3:.2f}GB")

            data = self._fetch_data(model_type=self.model_type)
            if not data:
                self.logger.error("No data fetched from MongoDB for training.")
                return

            df = pd.DataFrame(data)
            df.drop(columns="_id", inplace=True, errors='ignore')

            # Ensure 'id' column exists
            if "id" not in df.columns:
                df["id"] = range(len(df))

            # Preprocess text
            df['text'] = self.__preprocess_faq(df)

            # Convert to list and log sample
            text_list = df["text"].astype(str).tolist()
            self.logger.info(f"Processing {len(text_list)} FAQ entries")
            self.logger.info(f"Sample preprocessed text: {text_list[:3]}")

            # Adjust batch size based on data size and available memory
            if len(text_list) > 1000:
                self.batch_size = min(self.batch_size, 16)  # Reduce batch size for large datasets
                self.logger.info(f"Adjusted batch size to {self.batch_size} for large dataset")

            # Create dataset
            faq_dataset = Dataset.from_pandas(df[["id", "question", "answer", "text"]])

            # Generate embeddings with memory optimization
            self.logger.info("Generating embeddings...")
            embeddings = self.get_embeddings(text_list)

            # Add embeddings to dataset
            faq_dataset = faq_dataset.add_column("embeddings", embeddings.tolist())

            # Clean up large variables
            del embeddings, text_list, df
            gc.collect()

            # Save model
            self.save_model(
                model_type=self.model_type,
                model_data=faq_dataset,
                model_name=f"faq_recommender_{self.org_id}_{self.bot_id}"
            )

            self.logger.info("FAQ model training completed successfully.")

            # Final memory cleanup
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
                final_memory = torch.cuda.memory_allocated(0)
                self.logger.info(f"Final CUDA memory usage: {final_memory / 1024 ** 3:.2f}GB")

        except Exception as e:
            self.logger.error(f"Training failed: {e}")
            # Ensure cleanup on error
            self.unload_model()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            raise

    def __preprocess_faq(self, data: pd.DataFrame) -> pd.Series:
        """Preprocess the FAQ data by combining questions and answers."""
        if "question" not in data.columns or "answer" not in data.columns:
            self.logger.error("The data must contain 'question' and 'answer' columns.")
            raise ValueError("Missing 'question' or 'answer' column in the data.")

        # More memory-efficient string concatenation
        questions = data["question"].fillna("").astype(str)
        answers = data["answer"].fillna("").astype(str)
        text = questions + " " + answers

        self.logger.info(f"Preprocessed {len(data)} FAQ records.")
        return text

    def __del__(self):
        """Cleanup when an object is destroyed."""
        self.unload_model()