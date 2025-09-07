# product_model.py

class Product:
    def __init__(self, id: int, name: str, description: str, keywords: str, vendor: str, price: float,
                 product_type: str, currency: str):
        self.id = id
        self.name = name
        self.description = description
        self.keywords = keywords
        self.vendor = vendor
        self.price = price
        self.product_type = product_type
        self.currency = currency


    def to_dict(self):
        """Dynamically converts the Product object to a dictionary."""
        return self.__dict__  # This converts all instance variables into a dictionary
