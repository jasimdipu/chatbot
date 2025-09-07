import tasks
import json

from app.managers.faq_managers.link_manager import LinkManager
from app.managers.mongodb_manager import MongoDBManager
from app.models import DataIOParamModel
from app.agents.chat_agent import ChatAgent
from app.engines.recommendation_engine.faq_recommender import FaqRecommenderEngine
from app.engines.llm_engine.faq_response_generator_engine import FAQResponseGeneratorEngine
from app.engines.llm_engine.description_summarizer_engine import DescriptionSummarizerEngine
from app.services.data_crud_services.faq_crud_service import FaqCRUDService
from language import get_language_text
from logging_config import logger
from config import BaseConfig
import time

def run_agent(org_id, bot_id, request_dict): # Import here to avoid circular imports

    agent = ChatAgent(
        user_session_id=request_dict["user_session_id"],

        active_model=request_dict["active_model"],
        gpt_access_key=BaseConfig.GPT_ACCESS_KEY,
        gpt_org_id=BaseConfig.GPT_ORG_ID,
        gemini_api_key=BaseConfig.GEMINI_API_KEY,
        gemini_model_name=BaseConfig.GEMINI_MODEL_NAME,

        redis_url=BaseConfig.REDIS_URL,
        redis_port=BaseConfig.REDIS_PORT,
        redis_host=BaseConfig.REDIS_HOST,
        redis_ttl=BaseConfig.REDIS_TTL,
        org_id=org_id,
        bot_id=bot_id,
        end_conversation=False,
        verify_certs=BaseConfig.USE_SSL,
        connection_retries=BaseConfig.CONNECTION_RETRIES,
        retry_on_timeout=True,
        request_timeout=BaseConfig.REQUEST_TIMEOUT,
        verbose=BaseConfig.DEBUG_ENABLED,
    )

    return agent.respond(
    query=request_dict["query"],
    language=request_dict["language"],
    goal=request_dict["goal"],
    top_n=request_dict["top_n"],
    site_type=request_dict["platform"].lower(),
    company_description=request_dict["company_description"],
    name=request_dict["customer_name"],
    email=request_dict["customer_email"],
    bot_name=request_dict["bot_name"]
    )


def recommend_and_refined_answer(org_id, bot_id, query: str, language: str, active_model:str, top_n: int = 4):
    ai_response = ""
    tokens = 0
    cost = 0
    try:
        start = time.time()
        recommendations = []
        try:
            faq_engine = FaqRecommenderEngine(org_id=org_id, bot_id=bot_id)
            recommendations = faq_engine.recommend(query, top_n)
            logger.debug(f"recommendations: length {len(recommendations)} {recommendations}")
        except Exception as e:
            logger.error(f"Error in recommend_faq: {e}")

        refiner = FAQResponseGeneratorEngine(
            user_session_id="",
            org_id=org_id,
            bot_id=bot_id,
            active_model=active_model,
            gpt_access_key=BaseConfig.GPT_ACCESS_KEY,
            gpt_org_id=BaseConfig.GPT_ORG_ID,
            gemini_api_key=BaseConfig.GEMINI_API_KEY,
            gemini_model=BaseConfig.GEMINI_MODEL_NAME,
            redis_url=BaseConfig.REDIS_URL,
            redis_port=BaseConfig.REDIS_PORT,
            redis_ttl=BaseConfig.REDIS_TTL,
            user_query=query,
            language=language,
        )

        # Ask the model
        ai_response, source_ids, tokens, cost, error = refiner.ask(query=query, faq_data=json.dumps(recommendations))

        # Get links from source_ids
        links_db_manager = MongoDBManager(
            org_id=org_id,
            bot_id=bot_id,
            document_name="faq_links"
        )
        link_data_manager = LinkManager(links_db_manager)
        links = link_data_manager.get_links_by_ids(source_ids)

        logger.debug(f"Time taken: {time.time() - start}")

        return {
            "ai_response": ai_response,
            "links": links,
            "tokens": tokens,
            "cost": cost,
            "error": error
        }

    except Exception as e:
        logger.error(f"recommend_and_refined_answer error: {e}")
        return {
            "ai_response": ai_response,
            "tokens": tokens,
            "cost": cost,
            "error": True
        }


def description_summarizer(data, language, active_model):
    try:
        engine = DescriptionSummarizerEngine(user_session_id="",
                                            org_id="",
                                            bot_id="",
                                            active_model=active_model,
                                            gpt_access_key=BaseConfig.GPT_ACCESS_KEY,
                                            gpt_org_id=BaseConfig.GPT_ORG_ID,
                                            gemini_api_key=BaseConfig.GEMINI_API_KEY,
                                            gemini_model=BaseConfig.GEMINI_MODEL_NAME
                                            )
        summarized_description, token, cost, error = engine.ask(query="",description_data=str(data))
        return summarized_description, token, cost, error
    except Exception as e:
        logger.error(f"description_summarizer error: {e}")
        return "", 0, 0.0, True

def validate_and_upload_faq_data_from_link(data: DataIOParamModel):
    service = FaqCRUDService(bot_id=data.bot_id, org_id=data.org_id, document_name="faq", active_model=data.active_model)
    if service.validate_faq_link(data.url):
        return {"status": False,
            "message": get_language_text(language=data.language, text_key="faq_link_exist")}

    logger.debug(f"Link is valid: {data.url} , initiated faq task")
    task = tasks.upload_faq_data_task.delay(org_id=data.org_id, bot_id=data.bot_id, url=data.url, use_llm=True, created_by=data.created_by,
                                            active_model=data.active_model)
    return {"status": True,"message": get_language_text(language=data.language, text_key="upload_faq_data_success_message"),
            "data": {"task_id": task.id}}