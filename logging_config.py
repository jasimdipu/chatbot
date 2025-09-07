import logging
from logging.handlers import TimedRotatingFileHandler
import os
import sys
from config import BaseConfig

def setup_logging(debug=True):
    """Sets up logging with console and file handlers."""

    # Get log directory and logger prefix from environment variables (with fallback)
    log_dir = BaseConfig.LOG_PATH  # Default to './logs' if not set
    logger_prefix = BaseConfig.LOGGER_PREFIX  # Default prefix

    # Ensure log directory exists
    os.makedirs(log_dir, exist_ok=True)

    # Define log filename (fixed filename with rotation, avoids new file each restart)
    log_file = os.path.join(log_dir, "ELX_CB.log")

    # Log formatting
    log_formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(funcName)s() - %(message)s",
        datefmt="%d-%m-%Y %H:%M:%S",
    )

    # Get or create logger
    logger = logging.getLogger(logger_prefix)

    # Prevent duplicate handlers
    if not logger.hasHandlers():
        # File Handler (rotates daily, keeps 5 backups)
        file_handler = TimedRotatingFileHandler(log_file, when="D", interval=1, backupCount=5)
        file_handler.setFormatter(log_formatter)
        logger.addHandler(file_handler)

        # Console Handler (for real-time logs)
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(log_formatter)
        logger.addHandler(console_handler)

    # Set logging level
    logger.setLevel(logging.DEBUG if debug else logging.INFO)

    return logger  # Return logger for use elsewhere


# Initialize logger when this module is imported
logger = setup_logging(BaseConfig.DEBUG_ENABLED)

if __name__ == "__main__":
    logger.info("Logger setup completed successfully.")
