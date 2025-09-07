import pandas as pd
from logging_config import logger
from app.managers.base_manager import BaseManager as base

class MagentoMappingManager(base):
    def __init__(self):
        super().__init__()

    def magento_structure_document(self, row):
        # Get availability with special handling for stock status
        availability = self.safe_get(row, 'availability', str)
        is_in_stock = availability.lower().strip() == "in stock" if availability else False
        return {
            "id": str(self.safe_get(row, 'id', str)),
            "name": self.safe_get(row, 'title', str),
            "url": self.safe_get(row, 'link', str),
            "image": self.safe_get(row, 'image_link', str),
            "stock": is_in_stock,
            "price": self.safe_get(row, 'price', str),
            "description": self.remove_html_tags(self.safe_get(row, "description", str)),
            "shipping_weight": self.safe_get(row, 'shipping_weight', str),
            "measurement_sold_in": {
                "size": self.safe_get(row, 'measurement_sold_in_size', str),
                "unit": self.safe_get(row, 'measurement_sold_in_unit', str)
            },
            "product_type": self.safe_get(row, 'product_type', str),
            "price_range": self.safe_get(row, 'price_range', "float_range_str"),
            "attributes": {
                "parent": self.safe_get(row, 'parent', str),
                "color": self.safe_get(row, 'color', str),
                "size": self.safe_get(row, 'size', str),
                "width": self.safe_get(row, 'width', str),
                "discount": self.safe_get(row, 'discount', str),
                "style": self.safe_get(row, 'style', str)
            }
        }
        return text


    def analysis(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Perform comprehensive data cleaning and feature preparation.

        Args:
            data (pd.DataFrame): Input DataFrame to clean

        Returns:
            pd.DataFrame: Cleaned and processed DataFrame
        """
        try:
            # Validate input
            required_columns = ["id", "name", "stock", "description"]
            if not all(col in data.columns for col in required_columns):
                logger.error(f"DataFrame must contain columns: {required_columns}")

            # Create a copy to avoid SettingWithCopyWarning
            df = data[required_columns].copy()
            # Remove duplicates
            df.drop_duplicates(inplace=True)


            # Ensure no None or NaN values in 'description' and 'name' before processing
            df['description'] = df['description'].fillna("").apply(self.remove_html_tags)
            df['description'] = df['description'].apply(self.normalize_text)
            df['description'] = df['description'].apply(self.remove_stop_words)
            df['description'] = df['description'].apply(self.expand_synonyms)

            df['name'] = df['name'].astype(str)

            # Combine fields for feature generation
            text_features = (
                    df["id"].astype(str) + " " +
                    df["name"].astype(str) + " " +
                    df["stock"].astype(str) + " " +
                    df["description"].astype(str)
            )
            return text_features
        except Exception as e:
            logger.error(f"-------  Error in analysis: {e}", exc_info=True)
            return ""
