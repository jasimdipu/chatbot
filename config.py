import os
from dotenv import load_dotenv

load_dotenv()


class BaseConfig:
    USE_SSL = os.getenv("USE_SSL", 'False').lower() == 'true'
    CONNECTION_RETRIES = int(os.getenv("MAX_RETRIES", 5))
    REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", 60))

    MONGO_DB_URL = os.getenv("MONGO_DB_URL")

    GPT_ACCESS_KEY = os.getenv("GPT_ACCESS_KEY")
    GPT_ORG_ID = os.getenv("GPT_ORG_ID")
    GPT_MODEL_NAME = os.getenv("GPT_MODEL_NAME")

    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    GEMINI_MODEL_NAME = os.getenv("GEMINI_MODEL_NAME")

    REDIS_HOST = os.getenv('REDIS_HOST')
    REDIS_URL = f"redis://{REDIS_HOST}"
    REDIS_PORT = int(os.getenv('REDIS_PORT', 6379))
    REDIS_TTL = int(os.getenv("REDIS_TTL", 300))

    API_PORT = os.getenv('API_PORT', '8000')
    API_HOST = os.getenv('API_HOST', '0.0.0.0')

    S3_BUCKET_URL = os.getenv("S3_BUCKET_URL")
    AWS_ACCESS_KEY_ID= os.getenv("AWS_ACCESS_KEY_ID")
    AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
    AWS_REGION = os.getenv("AWS_REGION")

    BOT_BASE_URL = os.getenv("BOT_BASE_URL")
    ADMIN_BASE_URL = os.getenv("ADMIN_BASE_URL")
    ADMIN_SECONDARY_BASE_URL = os.getenv("ADMIN_SECONDARY_BASE_URL")
    ADMIN_ACCESS_KEY = os.getenv("ACCESS_KEY", "")

    DEBUG_ENABLED = os.getenv("DEBUG", "True").lower() == 'true'
    LOGGER_PREFIX = os.getenv('LOGGER_PREFIX', 'ElxChatbot_Logger')

    LOG_PATH = os.getenv("LOG_PATH", "./logs")

    CELERY_BROKER_URL: str = os.environ.get("CELERY_BROKER_URL")

    BOT_ANSWER_ON_ERROR: str = os.environ.get("BOT_ANSWER_ON_ERROR", "")
    NOTIFICATION_MESSAGE_ON_ERROR: str = os.environ.get("NOTIFICATION_MESSAGE_ON_ERROR", "")

    MODEL_BASE_PATH = os.getenv("MODEL_BASE_PATH", "temp_model_store")

    TRAINING_TRACKER_BASE_PATH = os.getenv("TRAINING_TRACKER_BASE_PATH", "temp_training_tracker")
