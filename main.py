from typing import List, Optional

from fastapi.responses import JSONResponse
from fastapi import FastAPI, Response, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi import APIRouter
from pathlib import Path
import asyncio
import aiohttp
import concurrent.futures
import time


from app.models.api_response_model import AutoResponseMiddleware, register_exception_handlers
from app.models.conversation_model import ConversationRequest
from app.services.data_crud_services.faq_crud_service import FaqCRUDService
from app.services.data_crud_services.product_crud_service import ProductCRUDService
from app.services.model_training_tracker_service import ModelTrainingTracker
from app import app_settings

BASE_DIR = Path(__file__).resolve()

from logging_config import logger
from app.models.data_model import DataIOParamModel, TrainIOParamModel

from config import BaseConfig
import tasks

from language import get_language_text
import helper
import utils

app = FastAPI(swagger_ui_parameters={"syntaxHighlight": False})
register_exception_handlers(app)

process_pool = concurrent.futures.ProcessPoolExecutor()

origins = [
    BaseConfig.ADMIN_BASE_URL,
    BaseConfig.ADMIN_SECONDARY_BASE_URL,
]

if BaseConfig.DEBUG_ENABLED:
    origins.append("http://localhost:8000")

# Register your custom AutoResponseMiddleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(AutoResponseMiddleware)

base_url = BaseConfig.BOT_BASE_URL


@app.post(f"{base_url}/product/data/upload-and-train", status_code=201)
def upload_and_train__data(data: DataIOParamModel):
    """
    Upload and train product data from a given URL.

    - **data** (DataIOParamModel): Request body containing:
        - **bot_id** (str): Unique identifier for the bot.
        - **org_id** (str): Organization identifier.
        - **url** (str): URL containing client data.
        - **site_type** (str): Type of site (shopify, magento, WordPress).

    **Returns**:
        - **success** (bool): Operation success status.
        - **message** (str): Success message.
        - **data** (dict): Contains `task_id` for tracking the training process.

    **Status Codes**:
        - 201: Successfully created and started training.

    **Example Response:**
    ```json
    {
        "success": true,
        "message": "Data upload and training started successfully",
        "data": {
            "task_id": "123456789"
        }
    }
    ```
    """
    task = tasks.product_data_upload_and_training_task.delay(org_id=data.org_id, bot_id=data.bot_id, url=data.url, site_type=data.site_type.lower())
    return {"success": True,
            "message": get_language_text(language=data.language, text_key="upload_and_train_data_success_message"),
            "data":{"task_id": task.id}}


@app.get(f"{base_url}/data/product/search")
def search_product_data(org_id: str, bot_id: str, page: int = 1, search_text: str = None, page_size: int = 1):
    """
    Search product data based on a given text query across specified fields.

    - **org_id** (str): Organization ID associated with the request.
    - **bot_id** (str): Bot ID for which the data is being queried.
    - **page** (int, optional): Page number for paginated results. Defaults to 1.
    - **search_text** (str, optional): Text to search within product data fields. Defaults to None.
    - **page_size** (int, optional): Number of records per page. Defaults to 1.

    **Returns**:
        - **success** (bool): Indicates whether the operation was successful.
        - **data** (list): List of matching product data records.
        - **meta_data** (dict): Pagination metadata:
            - **total_results** (int): Total number of matches.
            - **page_size** (int): Number of records per page.
            - **page** (int): Current page number.

    **Example Response:**
    ```json
    {
        "success": true,
        "data": [],
        "meta_data": {
            "total_results": 0,
            "page_size": 1,
            "page": 1
        }
    }
    ```

    **Status Codes**:
        - 200: Successfully retrieved the search results.
        - 400: Bad request, invalid query parameters.
    """

    service = ProductCRUDService(bot_id=bot_id, org_id=org_id, document_name="product")
    result = service.search_product_data(search_text=search_text, page=page, page_size=page_size,
                                     base_url=f"{base_url}/data/product/search?org_id={org_id}&bot_id={bot_id}&", search_fields=["id", "name"])
    data = result["data"]
    meta_data = result["meta"]
    return {"data": data, "meta_data": meta_data}


@app.post(f"{base_url}/data/faq/link/upload")
def upload_faq_data_from_link(data: DataIOParamModel):
    """
    Upload FAQ data from a specified URL.

    - **data** (DataIOParamModel): Request body containing the following fields:
        - **bot_id** (str): Bot identifier.
        - **org_id** (str): Organization identifier.
        - **url** (str): URL containing the FAQ data.
        - **site_type** (str, optional): Not required for FAQ data.
        - **language** (str): Language of the FAQ content.
        - **created_by** (str): User ID of the uploader.

    **Returns**:
        - **success** (bool): Indicates whether the operation was successful.
        - **message** (str): Description of the result.
        - **data** (dict): Contains a `task_id` for tracking the upload process.

    **Example Response:**
    ```json
    {
        "success": true,
        "message": "FAQ data upload started successfully",
        "data": {
            "task_id": "123456789"
        }
    }
    ```

    **Status Codes**:
        - 200: FAQ data upload initiated successfully.
        - 400: Invalid input or URL; upload failed.
    """
    result = helper.validate_and_upload_faq_data_from_link(data=data)
    if result["status"]:
        return {"message": result["message"], "data": result["data"]}
    else:
        return JSONResponse(status_code=400, content={"message": result["message"]})


@app.post(f"{base_url}/data/faq/upload", status_code=201)
async def upload_faq_data(org_id: str, bot_id: str, created_by: str, data: List[dict], url:Optional[str] = "", source_id:Optional[str] = "", language: str = "english"):
    """
    Upload FAQ data directly to the database.

    - **org_id** (str): Organization identifier.
    - **bot_id** (str): Bot identifier.
    - **data** (List[dict]): List of FAQ entries to upload.
    - **url** (Optional[str], optional): Link URL. Defaults to an empty string.
    - **source_id** (Optional[str], optional): Source ID associated with the link. Defaults to an empty string.
    - **language** (str, optional): Response language. Defaults to "english".
    - **created_by** (str, optional): User ID of the uploader. Defaults to "admin".

    **Returns**:
        - **success** (bool): Indicates whether the operation was successful.
        - **message** (str): Success or error message.

    **Status Codes**:
        - 201: Successfully uploaded FAQ data.
        - 404: Upload failed due to missing resources or invalid data.

    **Example Response:**
    ```json
    {
        "success": true,
        "message": "FAQ data uploaded successfully"
    }
    ```
    """
    service = FaqCRUDService(bot_id=bot_id, org_id=org_id, document_name="faq")
    result = service.resolve_source_and_upload_faqs(faq_list=data, created_by=created_by, link=url, source_id=source_id, language=language)

    if result.get("status")=="success":
        return {"message": get_language_text(language=language, text_key="upload_faq_success_message")}
    else:
        return JSONResponse(status_code=400, content={"details": result.get("message", "Failed to upload FAQ")})


@app.get(f"{base_url}/data/faq/link/list")
async def faq_link_list(org_id: str, bot_id: str, page: int, page_size: int = 1, language: str = "english"):
    """
    Get a paginated list of FAQ links for a specific organization and bot.

    - **org_id** (str): The ID of the organization.
    - **bot_id** (str): The ID of the bot.
    - **page** (int): The page number to fetch (1-based index). Defaults to 1.
    - **page_size** (int): Number of items per page. Defaults to 1.

    **Returns**:
        - **success** (bool): Indicates whether the operation was successful.
        - **message** (str): Result message.
        - **data** (list): List of FAQ links (if successful).
        - **meta_data** (dict, optional): Pagination details including:
            - **total_results** (int): Total number of FAQ links.
            - **page_size** (int): Number of items per page.
            - **page** (int): Current page number.

    **Example Response:**
    ```json
    {
        "success": true,
        "message": "FAQ links fetched successfully",
        "data": [
            {"link_id": "123", "url": "https://example.com/faq1"},
            {"link_id": "124", "url": "https://example.com/faq2"}
        ],
        "meta_data": {
            "total_results": 25,
            "page_size": 1,
            "page": 1
        }
    }
    ```

    **Status Codes**:
        - 200: Successfully fetched FAQ links.
        - 404: No FAQ links found for the given organization and bot.
    """
    service = FaqCRUDService(org_id=org_id, bot_id=bot_id, document_name="faq")
    # Add filter for non-empty links
    additional_query = {
        "link": {"$ne": ""},  # Not equal to empty string
        "$and": [
            {"link": {"$exists": True}},  # Field exists
            {"link": {"$not": {"$regex": "^\\s*$"}}}  # Not just whitespace
        ]
    }
    result = service.get_all_faq_links(page=page, page_size=page_size, base_url=f"{base_url}/data/faq/link/list", additional_query= additional_query)

    # Check for empty data (treat as 404)
    if len(result["data"]) == 0:
        return JSONResponse({"details": result.get("message", "No FAQ links found")}, 400)

    return {
        "message": get_language_text("faq_links_fetched", language=language),
        "data": result["data"],
        "meta_data": result["meta"]
    }

@app.get(f"{base_url}/data/faq/ques_ans/list")
async def faq_ques_ans_list(
    org_id: str,
    bot_id: str,
    source_id: Optional[str] = None,
    page: int = 1,
    page_size: int = 10,
    language: str = "english",
    search_text: str = "",
    from_empty_links: bool = False
):
    """
    Fetches a paginated list of FAQ question-answer pairs filtered by source_id or documents with empty links.

    Args:
        org_id (str): Organization identifier.
        bot_id (str): Bot identifier.
        source_id (Optional[str]): Identifier of the FAQ source document.
        page (int, optional): Page number for pagination. Defaults to 1.
        page_size (int, optional): Number of items per page. Defaults to 10.
        language (str, optional): Language for the success message. Defaults to "english".
        from_empty_links (bool, optional): Whether to fetch FAQs linked to documents with empty links.
        search_text (str, optional): Search text for the query. Defaults to "".

    Returns:
        JSON response with data and pagination info, or 400 if no results found.
    """

    crud_service = FaqCRUDService(org_id=org_id, bot_id=bot_id, document_name="faq")

    # Decide the data fetching strategy
    if not source_id and from_empty_links:
        result = crud_service.get_faqs_from_empty_links(
            base_url=f"{base_url}/data/faq/ques_ans/list",
            page=page,
            page_size=page_size,
            search_text=search_text
        )
    elif source_id and not from_empty_links:
        result = crud_service.get_faq_by_source_id_paginated(
            source_id=source_id,
            page=page,
            page_size=page_size,
            base_url=f"{base_url}/data/faq/ques_ans/list"
        )
    else:
        result = crud_service.get_faq_paginated_list(
            page=page,
            page_size=page_size,
            base_url=f"{base_url}/data/faq/list")


    # Check for empty results
    if len(result.get("data", [])) == 0:
        return JSONResponse(
            {"details": result.get("message", "No FAQ data found")},
            status_code=400,
        )

    return {
        "message": get_language_text(language=language, text_key="fetch_faq_pagination_success_message"),
        "data": result["data"],
        "meta_data": result["meta"],
    }


@app.post(f"{base_url}/data/faq/list")
async def get_faq_paginated_list(org_id: str, bot_id: str, page: int, page_size: int = 1):
    """
    Retrieve a paginated list of all FAQ entries.

    - **org_id** (str): Organization identifier.
    - **bot_id** (str): Bot identifier.
    - **page** (int): Page number to retrieve (1-based index).
    - **page_size** (int, optional): Number of entries per page. Defaults to 1.

    **Returns**:
        - **success** (bool): Indicates whether the operation was successful.
        - **data** (list): List of FAQ entries for the requested page.
        - **meta_data** (dict): Pagination information:
            - **total_results** (int): Total number of FAQ entries.
            - **page_size** (int): Number of entries per page.
            - **page** (int): Current page number.

    **Example Response:**
    ```json
    {
        "success": true,
        "data": [
            {
                "id": "faq123",
                "question": "What are your business hours?",
                "answer": "We are open 9 AM to 5 PM, Monday through Friday"
            }
        ],
        "meta_data": {
            "total_results": 50,
            "page_size": 1,
            "page": 1
        }
    }
    ```

    **Status Codes**:
        - 200: Successfully retrieved FAQ entries.
        - 404: No FAQ entries found for the specified organization and bot.
    """

    service = FaqCRUDService(org_id=org_id, bot_id=bot_id, document_name="faq")
    result = service.get_faq_paginated_list(page=page, page_size=page_size, base_url=f"{base_url}/data/faq/list")
    data = result["data"]
    meta_data = result["meta"]
    return {"data": data, "meta_data": meta_data}


@app.patch(f"{base_url}/data/faq/update", status_code=200)
async def update_faq_data(org_id: str, bot_id: str, updated_by: str, data: List[dict], language: str = "english"):
    """
        Update existing FAQ entries with new data.

        - **org_id** (str): Organization identifier.
        - **bot_id** (str): Bot identifier.
        - **updated_by** (str): User ID of the person making the update.
        - **data** (List[dict]): List of FAQ entries to update, each containing:
            - **id** (str): FAQ entry identifier.
            - **question** (str): Updated question text.
            - **answer** (str): Updated answer text.
        - **language** (str, optional): Response language. Defaults to "english".

        **Returns**:
            - **success** (bool): Operation success status.
            - **message** (str): Success/error message.

        **Status Codes**:
            - 200: Successfully updated entries.
            - 404: No entries found for update.

        **Example Response:**
        ```json
        {
            "success": true,
            "message": "FAQ entries successfully updated"
        }
        ```
    """

    service = FaqCRUDService(bot_id=bot_id, org_id=org_id, document_name="faq")
    result = service.update_faq_data(updated_data=data, updated_by=updated_by)
    if result["status"] == "success":
        return {"message": get_language_text(language=language, text_key="update_faq_data_success_message")}
    else:
        return JSONResponse(status_code=400, content={"details": result.get("message", "Failed to upload FAQ")})


@app.get(f"{base_url}/data/faq/search")
async def search_faq_data(bot_id: str = Query(description="Bot ID"), org_id: str = Query(description="Organization ID"),  page: int = Query(default=1, description="Starting page number") ,
                          search_text: str = Query(default=" ", description="Search Query"), page_size: int = 1):
    """
    Search FAQ entries based on a text query with pagination.

    - **org_id** (str): Organization identifier.
    - **bot_id** (str): Bot identifier.
    - **page** (int, optional): Page number for results. Defaults to 1.
    - **search_text** (str, optional): Text to search in FAQ entries. Defaults to None.
    - **page_size** (int, optional): Number of results per page. Defaults to 1.

    **Returns**:
        - **success** (bool): Operation success status.
        - **data** (list of dict): List of matching FAQ entries.
        - **meta_data** (dict): Pagination information:
            - **total_results** (int): Total matching entries.
            - **page_size** (int): Current page size.
            - **page** (int): Current page number.

    **Example Response:**
    ```json
    {
        "success": true,
        "data": [
            {
                "link": "https://example.com/highlighted-<b>search</b>-term",
                "link_id": "507f1f77bcf86cd799439011",
                "faqs": [
                    {
                        "faq_id": "507f1f77bcf86cd799439012",
                        "question": "What is <b>search</b> functionality?",
                        "answer": "Search allows you to find content..."
                    }
                ],
                "total_matching_faqs": 3
            }
        ],
        "meta_data": {
            "total_results": 150,
            "page_size": 10,
            "page": 1
        }
    }
    ```
    """
    try:
        # Initialize the FAQ CRUD service
        faq_service = FaqCRUDService(
            org_id=org_id,
            bot_id=bot_id,
            document_name="faq"
        )

        # Perform the search
        search_results = faq_service.search_faq_comprehensive(
            search_query=search_text,
            page=page,
            page_size=page_size,
            base_url=f"{base_url}/data/faq/search?org_id={org_id}&bot_id={bot_id}&",
        )

        # Check for errors in the search results
        if 'error' in search_results.get('meta', {}):
            return JSONResponse(status_code=400, content={"details": f"Search failed: {search_results['meta']['error']}"})
        return  {"data": search_results['data'], "meta_data": search_results['meta']}
    except Exception as e:
        return JSONResponse(status_code=500, content={"detail": f"Internal server error: {str(e)}"})


@app.get(f"{base_url}/search/suggestions")
async def get_search_suggestions(
        org_id: str = Query(..., description="Organization ID"),
        bot_id: str = Query(..., description="Bot ID"),
        q: str = Query(..., description="Partial search query", min_length=2),
        limit: int = Query(10, ge=1, le=20, description="Maximum suggestions to return")
):
    """
    Get search suggestions based on a partial query.

    **Parameters**:
        - **org_id** (str): Organization ID associated with the request.
        - **bot_id** (str): Bot ID for which suggestions are being fetched.
        - **q** (str): The partial search query entered by the user. Must have at least 2 characters.
        - **limit** (int, optional): The maximum number of suggestions to return. Defaults to 10. It must be between 1 and 20.

    **Returns**:
        - **List[str]**: A list of suggested search terms based on existing FAQ content.

    **Example Response**:
    ```json
    [
        "business hours",
        "return policy",
        "international shipping"
    ]
    ```

    **Status Codes**:
        - 200: Successfully retrieved search suggestions.
        - 400: Bad request due to invalid parameters (e.g., invalid `q` or `limit`).
    """
    try:
        faq_service = FaqCRUDService(
            org_id=org_id,
            bot_id=bot_id,
            document_name="faq"
        )

        suggestions = faq_service.get_search_suggestions(
            partial_query=q,
            limit=limit
        )

        return {"data": suggestions}

    except Exception as e:
        return JSONResponse(status_code=500, content={"detail":f"Internal server error: {str(e)}"})


@app.delete(f"{base_url}/data/faq/ques_ans/delete", status_code=200)
async def delete_ques_ans_faq(org_id: str, bot_id: str, ids: List[str], language: str = "english"):
    """
    Delete multiple FAQ entries by their IDs. The IDs should be a list of strings.

    **Parameters**:
        - **org_id** (str): Organization identifier.
        - **bot_id** (str): Bot identifier.
        - **ids** (List[str]): List of FAQ entry IDs to delete.
        - **language** (str, optional): Response language. Defaults to "english".

    **Returns**:
        - **success** (bool): Indicates whether the operation was successful.
        - **message** (str): Success or error message.

    **Example Input:**
    ```json
    ["ads3542cv5432124354xa", "56473zxc13d5af3547xv"]
    ```

    **Example Response:**
    ```json
    {
        "success": true,
        "message": "FAQ entries successfully deleted"
    }
    ```

    **Status Codes**:
        - 200: Successfully deleted entries.
        - 404: No entries found for deletion.
    """

    service = FaqCRUDService(bot_id=bot_id, org_id=org_id, document_name="faq")
    return service.delete_faq_data_by_id(ids=ids, language=language)


@app.delete(f"{base_url}/data/faq/link/delete", status_code=200)
async def delete_faq_link_data(
        org_id: str,
        bot_id: str,
        source_id: Optional[str] = "",
        language: str = "english",
):
    """
    Delete a link and all related FAQ/extracted data by source_id.
    The **source_id** must be provided to delete the associated data.

    **Parameters**:
        - **org_id** (str): Organization identifier.
        - **bot_id** (str): Bot identifier.
        - **source_id** (str, optional): The identifier of the FAQ link to delete. This is required.
        - **language** (str, optional): Response language. Defaults to "english".

    **Returns**:
        - **success** (bool): Indicates whether the operation was successful.
        - **message** (str): Success or error message.

    **Example Response**:
    ```json
    {
        "success": true,
        "message": "FAQ link and associated data deleted successfully"
    }
    ```

    **Status Codes**:
        - 200: Successfully deleted the link and associated data.
        - 404: No link found with the provided source_id.
        - 400: Missing or invalid source_id.
    """
    if not source_id:
        return JSONResponse(status_code=400, content={"message": "source_id is required"})

    service = FaqCRUDService(bot_id=bot_id, org_id=org_id, document_name="faq")
    result = service.delete_link_and_related_data(source_id=source_id)

    if result.get("success"):
        return {
            "message": get_language_text(language=language, text_key="delete_faq_data_success_message"),
            "data": result["data"]
        }
    else:
        return JSONResponse(
            status_code=400,
            content={
                "details": result.get("message", "Failed to delete source data"),
                "error": result.get("error")
            }
        )


@app.post(f"{base_url}" + "/model/faq/train-recommender")
def train_faq_recommender(data: TrainIOParamModel):
    """
    Initiate the training process for the FAQ recommendation model with memory optimization.

    **Parameters**:
        - **data** (TrainIOParamModel): Contains the training parameters, including:
            - **org_id** (str): Organization identifier.
            - **bot_id** (str): Bot identifier.
            - **site_type** (str): Type of site/platform (e.g., "shopify", "magento").
            - **language** (str): Language used for training the model.
            - **batch_size** (int, optional): Processing batch size. Defaults to 32.
            - **max_length** (int, optional): Maximum sequence length for input. Defaults to 512.
            - **force_cpu** (bool, optional): Flag to force CPU usage instead of GPU. Defaults to False.
            - **memory_optimization** (str, optional): Level of memory optimization. Defaults to "auto" (other options could include "low", "medium", "high").

    **Returns**:
        - **success** (bool): Whether the training process was successfully initiated.
        - **message** (str): Success or error message.
        - **data** (dict): Contains task information for tracking the training progress:
            - **task_id** (str): The task identifier to track the status of training.

    **Example Response**:
    ```json
    {
        "success": true,
        "message": "Training process initiated successfully",
        "data": {
            "task_id": "123456789"
        }
    }
    ```

    **Status Codes**:
        - 200: Training process successfully initiated.
        - 400: Invalid parameters or missing required fields.
    """
    try:

        # Get device and memory information
        device_info = utils.get_device_info()

        # Adjust batch size based on memory optimization level and available memory
        optimized_params = utils.optimize_training_parameters(
            data, device_info, data.memory_optimization
        )

        # Select the appropriate task based on parameters
        if data.force_cpu or device_info["selected_device"] == "cpu":
            # Use CPU fallback task
            task = tasks.train_faq_recommender_task_cpu_fallback.delay(
                org_id=data.org_id,
                bot_id=data.bot_id,
                site_type=data.site_type
            )
            task_type = "cpu_fallback"
        else:
            # Use a standard GPU task with optimized parameters
            task = tasks.train_faq_recommender_task.delay(
                org_id=data.org_id,
                bot_id=data.bot_id,
                site_type=data.site_type,
                batch_size=optimized_params["batch_size"]
            )
            task_type = "gpu_optimized"

        return {
            "message": get_language_text(language=data.language, text_key="train_faq_recommender_success_message"),
            "data": {
                "task_id": task.id,
                "task_type": task_type,
                "device_info": device_info,
                "optimization_settings": optimized_params,
                "estimated_duration_minutes": utils.estimate_training_duration(
                    optimized_params, device_info
                )
            }
        }
    except Exception as e:
        logger.error(f"Error initiating FAQ recommender training: {str(e)}")
        return {"message": "Something went wrong"}


@app.post(f"{base_url}" + "/ai/faq/search/{org_id}/{bot_id}")
async def search_faq_ai(org_id: str, bot_id: str, query: str, language: str, active_model:str = "gpt"):
    """
    Search and refine FAQ answers based on customer queries.

    This endpoint processes a customer's query and returns a refined answer from
    the most relevant FAQ data. If no relevant FAQ is found, a language-specific
    fallback message will be returned.

    **Parameters**:
        - **org_id** (str): Organization identifier.
        - **bot_id** (str): Bot identifier.
        - **query** (str): Customer's question or query text.
        - **language** (str): Desired response language (e.g., "english", "spanish").
        - **active_model** (str): The model to use for generating the response (e.g., "bert", "gpt-3").

    **Returns**:
        - **data** (str): The AI-generated refined answer or fallback message.

    **Example Response**:
    ```json
    {
        "data": "Based on our FAQ, the return policy allows returns within 30 days of purchase."
    }
    ```

    **Status Codes**:
        - 200: Successfully retrieved the refined answer.
        - 400: Invalid input or query parameters.
        - 404: No relevant FAQ found for the query.
    """
    result = helper.recommend_and_refined_answer(org_id, bot_id, query, language, active_model=active_model)
    return result


class ConversationAPI:
    """
    API handler for managing conversational interactions with the chatbot.

    The API provides endpoints for sending messages and receiving AI-generated responses
    while managing conversation state and background processing.

    Parameters:
        - query (str): User's input message
        - user_session_id (str): Unique session identifier
        - goal (str): Conversation objective or context
        - top_n (int): Maximum number of responses to consider
        - language (str): Conversation language
        - platform (str): Client platform identifier
        - company_description (str): Company context information
        - customer_name (str): User's name
        - customer_email (str): User's email
        - bot_name (str): Chatbot identifier

    Returns:
        dict: Response containing:
            - ai_response (str): Generated response text
            - token (int): Number of tokens used
            - cost (float): Processing cost
            - error (bool): Error status
            - notification (str): Additional information or alerts
            - has_asked_for_order_status (bool): Order status query flag

    Example Response:
        {
            "ai_response": "Hello! How can I help you today?",
            "token": 1000,
            "cost": 1.23,
            "error": false,
            "notification": "",
            "has_asked_for_order_status": false
        }
    """
    def __init__(self):
        self.router = APIRouter()
        self.router.add_api_route(
            f"{base_url}" + "/ai/conversation/{org_id}/{bot_id}",
            self.post,
            methods=["POST"]
        )
        self.admin_response_back_url = BaseConfig.ADMIN_BASE_URL + app_settings.ADMIN_CONVERSATION_URL

    async def get_admin_request_payload(
        self, request_dict: dict, conv_type, ai_response, token, cost, error, notification, order_notification
    ) -> dict:
        """Build the payload for an admin request."""
        return {
            "session_id": request_dict["user_session_id"],
            "ai_response": {
                "ai_response": ai_response,
                "token": token,
                "cost": cost,
                "error": error,
                "notification": notification,
                "has_asked_for_order_status": order_notification,
                "meta_data": {
                    "message_received_time_by_ai": request_dict["sent_time"],
                    "query_intention": conv_type,
                    "reply_to_message_id": request_dict["reply_to_message_id"]
                }
            }
        }

    async def handle_ai_processing_and_notify(
        self, org_id: str, bot_id: str, request_dict: dict
    ):
        """This runs in the background after a client gets an immediate response."""
        start = time.perf_counter()

        # Offload a CPU-bound task to the process pool
        loop = asyncio.get_running_loop()
        conv_type ,ai_response, token, cost, error, notification, order_notification = await loop.run_in_executor(
            process_pool, helper.run_agent, org_id, bot_id, request_dict
        )

        request_data = await self.get_admin_request_payload(
            request_dict, conv_type,  ai_response, token, cost, error, notification, order_notification
        )

        async with aiohttp.ClientSession() as session:
            async with session.post(self.admin_response_back_url, json=request_data) as response:
                pass

        logger.debug(f"[{request_dict.get('user_session_id')}] Time taken: {time.perf_counter() - start}")

    async def post(self, org_id: str, bot_id: str, request: ConversationRequest):
        """
        Handle incoming conversation requests and process them asynchronously.

        Parameters:
            org_id (str): Organization identifier
            bot_id (str): Bot identifier
            request (ConversationRequest): Conversation request model containing:
                - message (str): User's message
                - session_id (str): Session identifier
                - additional parameters as defined in the class

        Returns:
            dict: Response containing:
                - success (bool): Request acceptance status
                - message (str): Status message

        Example Response:
            {
                "success": true,
                "message": "Message received.
                AI response processing started."
            }
        """
        request_dict = request.model_dump()

        # Start background task
        await self.handle_ai_processing_and_notify(org_id, bot_id, request_dict)

        return {
            "success": True,
            "message": "Message received. AI response processing started."
        }


@app.post(f"{base_url}" + "/chatbot/delete")
def delete_chatbot(org_id: str, bot_id: str, language: str = "english"):
    """
    Delete a chatbot and its associated data.

    **Parameters**:
        - **org_id** (str): Organization identifier.
        - **bot_id** (str): Bot identifier to delete.
        - **language** (str, optional): Response language. Defaults to "english".

    **Returns**:
        - **success** (bool): Indicates whether the deletion process was initiated successfully.
        - **message** (str): Success or error message describing the result.
        - **data** (dict): Contains `task_id` for tracking the deletion process.

    **Example Response**:
    ```json
    {
        "success": true,
        "message": "Chatbot deletion initiated successfully",
        "data": {
            "task_id": "123456789"
        }
    }
    ```

    **Status Codes**:
        - 200: Deletion process successfully initiated.
        - 404: No chatbot found with the provided `bot_id`.
        - 400: Invalid `org_id` or `bot_id`, or missing required parameters.
    """
    task = tasks.delete_bot_task.delay(org_id=org_id, bot_id=bot_id)

    return {"message": get_language_text(language=language, text_key="delete_chatbot_success_message"), "data": {"task_id": task.id}}


@app.get(f"{base_url}" + "/model/get-training-status/{bot_id}/")
async def training_status(model_type: str, bot_id: str, language: str = "english"):
    """
    Retrieve the current training status for a specific model type.

    **Parameters**:
        - **model_type** (str): Type of model to check (e.g., "faq", "product").
        - **bot_id** (str): Unique identifier for the bot.
        - **language** (str, optional): Response language. Defaults to "english".

    **Returns**:
        - **success** (bool): Indicates whether the request was successful.
        - **message** (str): Error message if the request fails.
        - **data** (dict, optional): Contains training status information if successful:
            - **status** (str): The current training state (e.g., "in_progress", "completed", "failed").
            - **start_time** (str): Timestamp of when training started.
            - **metadata** (dict): Additional training metadata, such as progress or accuracy.

    **Example Response**:
    ```json
    {
        "success": true,
        "data": {
            "status": "in_progress",
            "start_time": "2024-01-01T10:00:00Z",
            "metadata": {
                "progress": "50%"
            }
        }
    }
    ```

    **Status Codes**:
        - 200: Successfully retrieved the training status.
        - 404: No training data found for the given `model_type` and `bot_id`.
        - 400: Invalid `model_type`, `bot_id`, or missing required parameters.
    """

    service = ModelTrainingTracker( bot_id = bot_id)
    data = service.get_training_status(model_type=model_type)

    if data:
        return {"data": data}
    else:
        return {"message": get_language_text(language=language, text_key="training_status_error_message")}


@app.get(f"{base_url}" + "/model/get-training-history/{bot_id}/")
async def training_history (bot_id: str):
    """
    Retrieve the complete training history for a specific bot.

    **Parameters**:
        - **bot_id** (str): Bot identifier to fetch training history for.

    **Returns**:
        - **success** (bool): Indicates whether the request was successful.
        - **data** (List[dict]): List of training records for the specified bot, each containing:
            - **model_type** (str): Type of model trained (e.g., "faq", "product").
            - **start_time** (str): Timestamp when the training started.
            - **end_time** (str): Timestamp when the training was completed.
            - **status** (str): Outcome of the training process (e.g., "completed", "failed").
            - **metadata** (dict): Additional training metadata, such as accuracy, training duration, etc.

    **Example Response**:
    ```json
    {
        "success": true,
        "data": [
            {
                "model_type": "faq",
                "start_time": "2024-01-01T10:00:00Z",
                "end_time": "2024-01-01T10:30:00Z",
                "status": "completed",
                "metadata": {
                    "accuracy": 0.95,
                    "training_duration": "30 min"
                }
            }
        ]
    }
    ```

    **Status Codes**:
        - 200: Successfully retrieved the training history.
        - 404: No training records found for the given `bot_id`.
        - 400: Invalid or missing `bot_id`.
    """

    service = ModelTrainingTracker(bot_id=bot_id)
    history_data = service.get_all_training_history()
    return {"data": history_data}


@app.post(f"{base_url}"+ "/ai/description-summarization/{bot_id}/")
async def description_summarization(description_data: dict, model: str = "gpt", language: str = "english"):
    """
    Summarize product descriptions using AI.

    **Parameters**:
        - **description_data** (dict): Product description data to summarize. This should include the full product description text.
        - **language** (str, optional): Response language. Defaults to "english".

    **Returns**:
        - **success** (bool): Indicates whether the summary process was successful.
        - **data** (str, optional): Summarized product description if successful.
        - **message** (str, optional): Error message if the process was unsuccessful.

    **Example Response**:
    ```json
    {
        "success": true,
        "data": "Compact wireless earbuds with noise cancellation and 24-hour battery life."
    }
    ```

    **Error Response**:
    ```json
    {
        "success": false,
        "message": "Failed to process description"
    }
    ```

    **Status Codes**:
        - 200: Successfully summarized the product description.
        - 400: Invalid input or missing required data.
        - 500: Internal error while processing the description.
    """

    try:
        print(f"Description data: {description_data}")
        summarized_description, token, cost, error = helper.description_summarizer(data=description_data, language=language, active_model=model)

        if error:
            logger.error(f"Error in description summarization: {error}")
            return {"success": False, "message": get_language_text(language=language, text_key="description_summarization_error_message")}
        return {"data": summarized_description, "meta_data": {"token": token, "cost": cost, "error": error}}
    except Exception as e:
        logger.error(f"Error in description summarization: {e}")
        return {"message": get_language_text(language=language, text_key="description_summarization_error_message")}

# routes
app.include_router(ConversationAPI().router)