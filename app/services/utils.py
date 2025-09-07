import json
from logging_config import logger


class ServiceUtils:
    def __init__(self):
        pass

    def clean_string_to_list_data(self, content):
        logger.debug("clean_string_to_list_data")
        list_data = []
        try:
            # Step 1: Strip the Markdown and extra quotes
            cleaned = content.strip("`'")

            # Step 2: Find the JSON part
            start_index = cleaned.find('[')
            end_index = cleaned.rfind(']') + 1
            json_str = cleaned[start_index:end_index]

            # Step 3: Load as a Python list of dicts
            list_data = json.loads(json_str)
            logger.debug(f"list_data - {list_data}")
            return list_data
        except Exception as e:
            logger.error(e, exc_info=True)
            return list_data