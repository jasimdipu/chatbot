from app.managers.product_manager import ProductManager
from app.managers.mongodb_manager import MongoDBManager

class Helper:
    def __init__(self):
        pass

    def search_product_from_db(self, org_id, bot_id, document_name, search_term):
        try:
            manager = ProductManager(MongoDBManager(org_id=org_id, bot_id=bot_id, document_name=document_name))
            product = manager.search_product_data(search_text=search_term, search_fields=["id"])
            return product["data"]
        except Exception as e:
            print(e)
            return []