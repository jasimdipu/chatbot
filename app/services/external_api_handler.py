import httpx
import asyncio
import logging
from typing import Dict, Any, Optional, Union
from logging_config import logger


class ExternalAPIHandler:
    """
    API handler for making HTTP requests with retries, logging, and error handling.
    Supports both asynchronous and synchronous operations.
    """

    def __init__(
            self,
            base_url: str,
            api_key: Optional[str] = None,
            token: Optional[str] = None,
            timeout: int = 30,
            retries: int = 3
    ):
        self.logger = logger if logger else logging.getLogger('ElxChatbot_Logger')
        self.base_url = base_url.rstrip('/')
        self.api_key = api_key
        self.token = token
        self.timeout = timeout
        self.retries = retries

    def _prepare_headers(self, headers: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        """
        Prepare request headers with authentication.
        """
        default_headers = {
            'Content-Type': 'application/json',
            'Accept': 'application/json',
        }

        if self.api_key:
            default_headers['X-API-Key'] = self.api_key

        if self.token:
            default_headers['Authorization'] = f'Bearer {self.token}'

        if headers:
            default_headers.update(headers)

        return default_headers

    async def _make_request(
            self,
            method: str,
            endpoint: str,
            data: Optional[Union[Dict[str, Any], str]] = None,
            params: Optional[Dict[str, Any]] = None,
            headers: Optional[Dict[str, str]] = None
    ) -> Union[Dict[str, Any], None]:
        """
        Asynchronous HTTP request handler with a retry mechanism.
        """
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        headers = self._prepare_headers(headers)

        for attempt in range(self.retries):
            try:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    response = await client.request(
                        method=method.upper(),
                        url=url,
                        headers=headers,
                        params=params,
                        json=data if isinstance(data, dict) else None,
                        content=data if isinstance(data, str) else None,
                    )

                # Log successful request
                self.logger.info(f"{method.upper()} request to {url} - Status: {response.status_code} - params: {params} - data: {data}")

                response.raise_for_status()
                return response.json() if response.content else {}

            except httpx.HTTPStatusError as e:
                # Log HTTP error with a specific status code
                self.logger.warning(f"HTTP error on attempt {attempt + 1}: {e.response.status_code} - {e.response.text}")
                if 400 <= e.response.status_code < 500:
                    break  # No retry for client errors

            except (httpx.RequestError, httpx.TimeoutException) as e:
                self.logger.warning(f"Request error on attempt {attempt + 1}: {str(e)}")
                if attempt < self.retries - 1:
                    await asyncio.sleep(2 ** attempt)  # Exponential backoff

        self.logger.error(f"Request to {url} failed after {self.retries} attempts")
        return None

    def _make_request_sync(
            self,
            method: str,
            endpoint: str,
            data: Optional[Union[Dict[str, Any], str]] = None,
            params: Optional[Dict[str, Any]] = None,
            headers: Optional[Dict[str, str]] = None
    ) -> Union[Dict[str, Any], None]:
        """
        Synchronous HTTP request handler with a retry mechanism.
        """
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        headers = self._prepare_headers(headers)

        for attempt in range(self.retries):
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    response = client.request(
                        method=method.upper(),
                        url=url,
                        headers=headers,
                        params=params,
                        json=data if isinstance(data, dict) else None,
                        content=data if isinstance(data, str) else None,
                    )

                # Log successful request
                self.logger.info(f"{method.upper()} request to {url} - Status: {response.status_code} - params: {params} - data: {data}")

                response.raise_for_status()
                return response.json() if response.content else {}

            except httpx.HTTPStatusError as e:
                # Log HTTP error with a specific status code
                self.logger.warning(f"HTTP error on attempt {attempt + 1}: {e.response.status_code} - {e.response.text}")
                if 400 <= e.response.status_code < 500:
                    break  # No retry for client errors

            except (httpx.RequestError, httpx.TimeoutException) as e:
                self.logger.warning(f"Request error on attempt {attempt + 1}: {str(e)}")
                if attempt < self.retries - 1:
                    # Use synchronous sleep for exponential backoff
                    import time
                    time.sleep(2 ** attempt)

        self.logger.error(f"Request to {url} failed after {self.retries} attempts")
        return None

    # Asynchronous methods
    async def get(
            self,
            endpoint: str,
            params: Optional[Dict[str, Any]] = None,
            headers: Optional[Dict[str, str]] = None
    ) -> Union[Dict[str, Any], None]:
        """
        Perform an asynchronous GET request.
        """
        return await self._make_request('GET', endpoint, params=params, headers=headers)

    async def post(
            self,
            endpoint: str,
            data: Dict[str, Any],
            headers: Optional[Dict[str, str]] = None
    ) -> Union[Dict[str, Any], None]:
        """
        Perform an asynchronous POST request.
        """
        return await self._make_request('POST', endpoint, data=data, headers=headers)

    async def put(
            self,
            endpoint: str,
            data: Dict[str, Any],
            headers: Optional[Dict[str, str]] = None
    ) -> Union[Dict[str, Any], None]:
        """
        Perform an asynchronous PUT request.
        """
        return await self._make_request('PUT', endpoint, data=data, headers=headers)

    async def delete(
            self,
            endpoint: str,
            headers: Optional[Dict[str, str]] = None
    ) -> Union[Dict[str, Any], None]:
        """
        Perform an asynchronous DELETE request.
        """
        return await self._make_request('DELETE', endpoint, headers=headers)

    async def patch(
            self,
            endpoint: str,
            data: Dict[str, Any],
            headers: Optional[Dict[str, str]] = None
    ) -> Union[Dict[str, Any], None]:
        """
        Perform an asynchronous PATCH request.
        """
        return await self._make_request('PATCH', endpoint, data=data, headers=headers)

    # Synchronous methods
    def get_sync(
            self,
            endpoint: str,
            params: Optional[Dict[str, Any]] = None,
            headers: Optional[Dict[str, str]] = None
    ) -> Union[Dict[str, Any], None]:
        """
        Perform a synchronous GET request.
        """
        return self._make_request_sync('GET', endpoint, params=params, headers=headers)

    def post_sync(
            self,
            endpoint: str,
            data: Dict[str, Any],
            headers: Optional[Dict[str, str]] = None
    ) -> Union[Dict[str, Any], None]:
        """
        Perform a synchronous POST request.
        """
        return self._make_request_sync('POST', endpoint, data=data, headers=headers)

    def put_sync(
            self,
            endpoint: str,
            data: Dict[str, Any],
            headers: Optional[Dict[str, str]] = None
    ) -> Union[Dict[str, Any], None]:
        """
        Perform a synchronous PUT request.
        """
        return self._make_request_sync('PUT', endpoint, data=data, headers=headers)

    def delete_sync(
            self,
            endpoint: str,
            headers: Optional[Dict[str, str]] = None
    ) -> Union[Dict[str, Any], None]:
        """
        Perform a synchronous DELETE request.
        """
        return self._make_request_sync('DELETE', endpoint, headers=headers)

    def patch_sync(
            self,
            endpoint: str,
            data: Dict[str, Any],
            headers: Optional[Dict[str, str]] = None
    ) -> Union[Dict[str, Any], None]:
        """
        Perform a synchronous PATCH request.
        """
        return self._make_request_sync('PATCH', endpoint, data=data, headers=headers)