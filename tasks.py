# app/tasks.py
import gc
import os
import torch
from celery import Celery, shared_task

from app.services.data_crud_services.faq_crud_service import FaqCRUDService
from app.services.data_crud_services.product_crud_service import ProductCRUDService
from app.services.model_training_tracker_service import ModelTrainingTracker
from app.services.external_api_handler import ExternalAPIHandler
from config import BaseConfig as bc

from app.training.product_model_managers import ProductModelManager
from app.training.faq_model_managers import FAQModelManager
from app.services.model_crud_service import ModelCrudService
from logging_config import logger

celery_app = Celery("tasks", broker=bc.CELERY_BROKER_URL)


@shared_task
def train_faq_recommender_task(org_id: str, bot_id: str, site_type: str, batch_size: int = 32):
    """
    Endpoint to trigger training of the recommendation model for a specific bot.

    Args:
        org_id: Organization ID
        bot_id: Bot ID
        site_type: Type of site
        batch_size: Batch size for processing (default: 32, reduce if memory issues)
    """
    train_tracker = ModelTrainingTracker(bot_id=bot_id)
    training_engine = None

    try:
        # Start training tracking
        train_tracker.start_training(
            model_type="faq",
            metadata={
                "site_type": site_type,
                "org_id": org_id,
                "batch_size": batch_size
            }
        )

        # Log initial memory state
        if torch.cuda.is_available():
            initial_memory = torch.cuda.memory_allocated(0)
            total_memory = torch.cuda.get_device_properties(0).total_memory
            logger.info(f"Initial CUDA memory: {initial_memory / 1024 ** 3:.2f}GB / {total_memory / 1024 ** 3:.2f}GB")

        # Initialize the FAQModelManager with memory optimization parameters
        training_engine = FAQModelManager(
            org_id=org_id,
            bot_id=bot_id,
            batch_size=batch_size,
            max_length=512  # Limit sequence length to save memory
        )

        # Preprocess and train the model
        logger.info(f"Starting FAQ model training for org_id: {org_id}, bot_id: {bot_id}")
        training_engine.train_model()

        # Mark training as successful
        train_tracker.complete_training(
            model_type="faq",
            success=True,
            metadata={
                "site_type": site_type,
                "org_id": org_id,
                "message": "FAQ model training completed successfully"
            }
        )

        logger.info(f"FAQ model training completed successfully for bot_id: {bot_id}")

    except torch.cuda.OutOfMemoryError as e:
        error_msg = f"CUDA Out of Memory in train_faq_recommender_task: {str(e)}"
        logger.error(error_msg)
        logger.info("Attempting to clear CUDA cache and retry with smaller batch size...")

        # Clear CUDA cache
        torch.cuda.empty_cache()
        gc.collect()

        # Retry with smaller batch size if original batch_size > 8
        if batch_size > 8:
            logger.info(f"Retrying with reduced batch size: {batch_size // 2}")
            try:
                if training_engine:
                    del training_engine

                training_engine = FAQModelManager(
                    org_id=org_id,
                    bot_id=bot_id,
                    batch_size=batch_size // 2,  # Reduce batch size
                    max_length=256  # Further reduce sequence length
                )

                training_engine.train_model()

                train_tracker.complete_training(
                    model_type="faq",
                    success=True,
                    metadata={
                        "site_type": site_type,
                        "org_id": org_id,
                        "message": f"FAQ model training completed with reduced batch size: {batch_size // 2}"
                    }
                )

                logger.info(f"FAQ model training completed with reduced batch size for bot_id: {bot_id}")

            except Exception as retry_error:
                train_tracker.complete_training(
                    model_type="faq",
                    success=False,
                    metadata={
                        "error_msg": f"Retry failed after OOM: {str(retry_error)}",
                        "org_id": org_id,
                        "original_error": error_msg
                    }
                )
                logger.error(f"Retry failed for bot_id: {bot_id}, error: {retry_error}")
                raise retry_error
        else:
            train_tracker.complete_training(
                model_type="faq",
                success=False,
                metadata={
                    "error_msg": error_msg,
                    "org_id": org_id,
                    "batch_size": batch_size
                }
            )
            raise e

    except Exception as e:
        error_msg = f"Error in train_faq_recommender_task: {str(e)}"
        logger.error(error_msg)

        train_tracker.complete_training(
            model_type="faq",
            success=False,
            metadata={
                "error_msg": error_msg,
                "org_id": org_id,
                "site_type": site_type
            }
        )
        raise e

    finally:
        # Cleanup resources
        if training_engine:
            try:
                # Force cleanup of the training engine
                if hasattr(training_engine, '_unload_model'):
                    training_engine._unload_model()
                del training_engine
            except Exception as cleanup_error:
                logger.warning(f"Error during cleanup: {cleanup_error}")

        # Final memory cleanup
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            final_memory = torch.cuda.memory_allocated(0)
            logger.info(f"Final CUDA memory after cleanup: {final_memory / 1024 ** 3:.2f}GB")


@shared_task
def train_faq_recommender_task_cpu_fallback(org_id: str, bot_id: str, site_type: str):
    """
    CPU-only fallback task for FAQ training when GPU memory is not enough.
    """
    train_tracker = ModelTrainingTracker(bot_id=bot_id)
    training_engine = None

    try:
        train_tracker.start_training(
            model_type="faq",
            metadata={
                "site_type": site_type,
                "org_id": org_id,
                "device": "cpu",
                "note": "CPU fallback due to GPU memory constraints"
            }
        )

        logger.info(f"Starting CPU-only FAQ model training for org_id: {org_id}, bot_id: {bot_id}")

        # Force CPU usage by temporarily disabling CUDA
        original_cuda_visible = None
        if 'CUDA_VISIBLE_DEVICES' in os.environ:
            original_cuda_visible = os.environ['CUDA_VISIBLE_DEVICES']
        os.environ['CUDA_VISIBLE_DEVICES'] = ''

        try:
            training_engine = FAQModelManager(
                org_id=org_id,
                bot_id=bot_id,
                batch_size=64,  # Can use larger batch size on CPU
                max_length=512
            )

            training_engine.train_model()

            train_tracker.complete_training(
                model_type="faq",
                success=True,
                metadata={
                    "site_type": site_type,
                    "org_id": org_id,
                    "device": "cpu",
                    "message": "FAQ model training completed successfully on CPU"
                }
            )

            logger.info(f"CPU FAQ model training completed successfully for bot_id: {bot_id}")

        finally:
            # Restore original CUDA visibility
            if original_cuda_visible is not None:
                os.environ['CUDA_VISIBLE_DEVICES'] = original_cuda_visible
            elif 'CUDA_VISIBLE_DEVICES' in os.environ:
                del os.environ['CUDA_VISIBLE_DEVICES']

    except Exception as e:
        error_msg = f"Error in CPU fallback train_faq_recommender_task: {str(e)}"
        logger.error(error_msg)

        train_tracker.complete_training(
            model_type="faq",
            success=False,
            metadata={
                "error_msg": error_msg,
                "org_id": org_id,
                "device": "cpu"
            }
        )

    finally:
        if training_engine:
            try:
                if hasattr(training_engine, '_unload_model'):
                    training_engine.unload_model()
                del training_engine
            except Exception as cleanup_error:
                logger.warning(f"Error during CPU cleanup: {cleanup_error}")

        gc.collect()

@shared_task
def product_data_upload_and_training_task(org_id: str, bot_id: str, url:str, site_type:str):
    """Endpoint to trigger training of the recommendation model for a specific bot."""
    train_tracker = ModelTrainingTracker(bot_id=bot_id)
    try:
        train_tracker.start_training(model_type="product",metadata={"site_type":site_type, "error_msg":"", "org_id":org_id,})
        service = ProductCRUDService(org_id=org_id, bot_id=bot_id,document_name="product", url=url, site_type=site_type.lower())
        data_inserted = service.fetch_data_and_insert_to_db(site_type)
        if data_inserted:
            # Initialize the RecommenderEngine with org_id and bot_id
            training_engine = ProductModelManager(org_id, bot_id)
            # Preprocess and train the model
            training_engine.train_model(site_type=site_type)
        else:
            train_tracker.complete_training(model_type="product", success= False, metadata={ "error_msg":"error in data insert to db", "org_id":org_id,})
    except Exception as e:
        train_tracker.complete_training(model_type="product", success=False, metadata={"error_msg":f"Error while training {e}", "org_id": org_id, })

@shared_task
def delete_bot_task(org_id: str, bot_id: str):
    try:
        service = ProductCRUDService(bot_id=bot_id, org_id=org_id, document_name="product")
        product_doc_delete = service.delete_database()
        service = FaqCRUDService(bot_id=bot_id, org_id=org_id, document_name="faq")
        faq_doc_delete = service.delete_database()
        if product_doc_delete and faq_doc_delete:
            modelService = ModelCrudService(org_id=org_id, bot_id=bot_id, model_url="")
            s3_model_delete = modelService.delete_model_from_s3()
            if s3_model_delete:
                modelService.delete_model_directory()
                print("chatbot deleted successfully")
            else:
                print("error in model delete from s3")
        else:
            print("error in data delete from db")
    except Exception as e:
        print("error in delete_bot_task")


@shared_task
def upload_faq_data_task(org_id: str, bot_id: str, url: str, use_llm: bool, created_by: str, active_model: str,
                         site_type=None):
    """
    Endpoint to trigger training of the faq model for a specific bot.

    Args:
        org_id (str): Organization ID
        bot_id (str): Bot ID
        url (str): URL to extract FAQ data from
        use_llm (bool): Whether to use LLM for extraction
        created_by (str): Name of the admin performing the action
        active_model (str): Model to use for LLM extraction
        site_type (str): Type of site (shopify, etc.)

    Returns:
        dict: Task result with status and details
    """
    api = ExternalAPIHandler(base_url=bc.ADMIN_BASE_URL)
    try:
        service = FaqCRUDService(
            org_id=org_id,
            bot_id=bot_id,
            url=url,
            site_type=site_type,
            document_name="faq",
            active_model=active_model
        )

        result = service.upload_link_and_faq_data(use_llm=use_llm, created_by=created_by)
        logger.debug(f"{result}")
        response = api.post_sync(endpoint=f"api/v1.0/feed/faq-feed/faq-link-count-update/?bot_id={bot_id}",
                                     data=result)

    except Exception as e:
        error_msg = f"Error in upload_faq_data_task: {str(e)}"
        logger.error(error_msg)
        result = {
            "success": False,
            "message": error_msg,
            "details": {"exception": str(e)}
        }
        response = api.post_sync(endpoint=f"api/v1.0/feed/faq-feed/faq-link-count-update/?bot_id={bot_id}",
                                 data=result)


@shared_task
def cleanup_orphaned_extracted_data_task(org_id: str, bot_id: str):
    """
    Task to clean up orphaned extracted data that no longer has associated FAQ entries.

    Args:
        org_id (str): Organization ID
        bot_id (str): Bot ID

    Returns:
        dict: Cleanup result
    """
    try:
        service = FaqCRUDService(
            org_id=org_id,
            bot_id=bot_id,
            document_name="faq"
        )

        result = service.cleanup_orphaned_extracted_data()
        print(f"Cleanup task completed: {result}")
        return result

    except Exception as e:
        error_msg = f"Error in cleanup_orphaned_extracted_data_task: {str(e)}"
        print(error_msg)
        return {
            "status": "error",
            "message": error_msg
        }


