import re
import pandas as pd
from app.managers.base_manager import BaseManager as base


class DynamicMappingManager(base):
    def __init__(self):
        super().__init__()


    def clean_price(self, price: str) -> float:
        """Extracts numeric value from price string."""
        if not isinstance(price, str):
            return 0.0

        cleaned_price = re.sub(r'[^\d.]', '', price)
        return float(cleaned_price) if cleaned_price else 0.0



    def dynamic_structure_document(self, row):
        """Structures Dynamic data into a standardized format."""
        return {
            "id": str(self.safe_get(row,"id",str)),
            "name": self.safe_get(row,"name",str),
            "description": self.remove_html_tags(self.safe_get(row, "description", str)),
            "sku": self.safe_get(row,"sku",str),
            "status": self.safe_get(row,"status",str),
            "price": self.safe_get(row,"price",str),
            "prevPrice": self.safe_get(row,"prevPrice",float),
            "currency": self.safe_get(row,"currency",str),
            "giftcard": self.safe_get(row,"giftcard",bool),
            "image": self.safe_get(row,"image",str),
            "tags": self.safe_get(row,"tags",list),
            "vendor": self.safe_get(row,"vendor",str),
            "productHandle": self.safe_get(row,"productHandle",str),
            "parentId": self.safe_get(row,"parentId",str),
            "parentName": self.safe_get(row,"parentName",str),
            "collection": self.safe_get(row,"collection",str),
            "category": self.safe_get(row,"category",str),
            "stock_count": self.safe_get(row,"stock",int),
            "stock": self.safe_get(row,"available",bool),
            "updatedAt": self.safe_get(row,"updatedAt",str),
            "url": self.safe_get(row,"url",str),
            "allPrices": self.safe_get(row,"allPrices",str),
        }

    def analysis(self, data: pd.DataFrame) -> pd.Series:
        """Cleans, processes, and vectorized product data for recommendation."""
        # Define columns to include in the final feature text
        required_columns = ["id", "name", "description", "tags", "parentName", "stock", "collection", "category"]

        if "id" not in data.columns:
            raise ValueError("DataFrame must contain 'id' column")

        df = data.copy()

        for col in required_columns:
            if col not in df.columns:
                df[col] = ""

        df.drop_duplicates(subset="id", inplace=True)

        # Ensure no None or NaN values in 'description' and 'name' before processing
        df['description'] = df['description'].fillna("").apply(self.remove_html_tags)
        df['description'] = df['description'].apply(self.normalize_text)
        df['description'] = df['description'].apply(self.remove_stop_words)
        df['description'] = df['description'].apply(self.expand_synonyms)

        df['name'] = df['name'].astype(str)

        # Handle the 'tags' column with a proper check
        df['tags'] = df['tags'].apply(lambda x: ' '.join(x) if isinstance(x, list) else str(x) if x is not None else "")
        df['tags'] = df['tags'].apply(self.normalize_text)

        df['stock'] = df['stock']

        # Combine key fields into a single feature string
        text_features = (
                df["id"].astype(str) + " " +
                df["name"].astype(str) + " " +
                df["description"].astype(str) + " " +
                df["tags"].astype(str) + " " +
                df["parentName"].astype(str) + " " +
                df["stock"].astype(str) + " " +
                df["collection"].astype(str) + " " +
                df["category"].astype(str)
        )

        return text_features
