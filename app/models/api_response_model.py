import json
from typing import Callable

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.encoders import jsonable_encoder
from starlette.responses import JSONResponse, FileResponse, RedirectResponse, Response
from starlette.types import ASGIApp
from starlette.middleware.base import BaseHTTPMiddleware, _StreamingResponse
from starlette.status import HTTP_422_UNPROCESSABLE_ENTITY
from starlette.requests import Request

# HTTP status code to message mapping
STATUS_MESSAGES = {
    200: "Success",
    201: "Created successfully",
    204: "No content",
    400: "Bad request",
    401: "Unauthorized",
    403: "Forbidden",
    404: "Not found",
    422: "Validation error",
    500: "Internal server error",
}


class AutoResponseMiddleware(BaseHTTPMiddleware):
    """
    Middleware that automatically wraps API responses in a standardized format.

    Successful responses are wrapped with:
    {
        "success": true,
        "message": "...",
        "data": {...},
        "meta_data": {...}
    }

    Error responses are wrapped with:
    {
        "success": false,
        "message": "...",
        "details": {...}
    }
    """

    def __init__(self, app: ASGIApp):
        super().__init__(app)

    async def dispatch(self, request: Request, call_next: Callable):
        """Main middleware dispatch method that processes the response."""
        # ✅ Skip middleware for OpenAPI schema (Swagger UI needs this raw)
        if request.url.path in ["/openapi.json"]:
            return await call_next(request)

        response = await call_next(request)


        # Skip processing for file or redirect responses
        if isinstance(response, (FileResponse, RedirectResponse)):
            return response

        # Read the response body safely
        raw_body = b""
        async for chunk in response.body_iterator:
            raw_body += chunk

        # Reconstruct the original response for further processing
        original_media_type = response.media_type or "application/json"
        response = Response(
            content=raw_body,
            status_code=response.status_code,
            headers=dict(response.headers),
            media_type=original_media_type
        )

        # Skip processing for non-JSON content
        if "application/json" not in original_media_type:
            print("Skipping non-JSON response")
            return response

        # Parse JSON from response body
        try:
            data = json.loads(raw_body)
        except json.JSONDecodeError:
            print("Failed to parse JSON from response body")
            return response


        response_data = {'success': (response.status_code // 100) not in (4, 5)}

        if response_data['success']:
            response_data.update(self._process_successful_response(data, response))
        else:
            response_data.update(self._process_error_response(data, response))


        return JSONResponse(content=response_data, status_code=response.status_code)

    def _process_successful_response(self, data, response: _StreamingResponse):
        if response.status_code == 204:
            return {}

        response_data = {'message': STATUS_MESSAGES[response.status_code]}

        if 'code' in data:
            response_data['code'] = data['code']
            data.pop('code')

        if 'message' in data:
            response_data['message'] = data['message']
            data.pop('message')

        if 'meta_data' in data:
            response_data['meta_data'] = data['meta_data']
            data.pop('meta_data')

        if data:
            if 'data' in data:
                response_data['data'] = data['data']
            else:
                response_data['data'] = data

        return response_data

    def _process_error_response(self, data, response: _StreamingResponse):
        error_data = {}

        if 'message' in data:
            error_data['message'] = data['message']
        if 'details' in data:
            error_data['details'] = data['details']
        if 'detail' in data:
            error_data['details'] = data['detail']

        if not any(key in error_data for key in ('message', 'details')):
            if isinstance(data, list):
                error_data['message'] = STATUS_MESSAGES[response.status_code]
                error_data['details'] = data
            elif isinstance(data, dict):
                error_data['message'] = STATUS_MESSAGES[response.status_code]
                error_data['details'] = data

        return error_data


def register_exception_handlers(app: FastAPI) -> None:
    """
    Register global exception handlers for the FastAPI application.

    Handles:
    - HTTPException: Standard HTTP exceptions
    - RequestValidationError: Pydantic validation errors
    - Exception: General unhandled exceptions
    """

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        """Handle HTTP exceptions and return standardized error response."""
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "message": exc.detail,
                "details": {"error": exc.detail}
            }
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        """Handle request validation errors and return detailed error information."""
        return JSONResponse(
            status_code=HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "message": "Validation failed",
                "details": jsonable_encoder(exc.errors())
            }
        )

    @app.exception_handler(Exception)
    async def general_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        """Handle general unhandled exceptions and return error details."""
        return JSONResponse(
            status_code=500,
            content={
                "message": "Internal server error",
                "details": str(exc)
            }
        )