from app.engines.llm_engine import faq_extraction_engine
from config import BaseConfig
from logging_config import logger


class ServiceHelper:
    def __init__(self):
        pass

    def extract_faq_via_llm(self, faq_contents, active_model):
        logger.info(f"extract_faq_via_llm")
        engine = faq_extraction_engine.FaqExtractionEngine(
            user_session_id="",
            org_id="",
            bot_id="",
            active_model=active_model,
            gpt_access_key=BaseConfig.GPT_ACCESS_KEY,
            gpt_org_id=BaseConfig.GPT_ORG_ID,
            gemini_api_key=BaseConfig.GEMINI_API_KEY,
            gemini_model=BaseConfig.GEMINI_MODEL_NAME
        )
        faq_list = engine.ask(context=faq_contents)
        logger.debug(f"faq_list={faq_list}")
        return faq_list