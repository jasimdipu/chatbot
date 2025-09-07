from __future__ import annotations

from .gpt_engine import GPTModel
from .gemini_engine import GeminiModel
from .base_langchain_engine import BaseLangChainEngine

from typing import Dict, Type, Any


class ModelFactory:
    """
    Factory class to create appropriate model instances based on active_model parameter
    """

    _models: Dict[str, Type[BaseLangChainEngine]] = {
        'gpt': GPTModel,
        'gemini': GeminiModel,
    }

    @classmethod
    def create_model(cls, active_model: str, **kwargs) -> BaseLangChainEngine:
        """
        Create and return a model instance based on the active_model parameter

        Args:
            active_model: String identifier for the model type ('gpt' or 'gemini')
            **kwargs: Additional arguments to pass to the model constructor

        Returns:
            An instance of the appropriate model class

        Raises:
            ValueError: If active_model is not supported
        """
        active_model = active_model.lower().strip()

        if active_model not in cls._models:
            supported_models = ', '.join(cls._models.keys())
            raise ValueError(f"Unsupported model: {active_model}. Supported models: {supported_models}")

        model_class = cls._models[active_model]
        return model_class(**kwargs)

    @classmethod
    def register_model(cls, name: str, model_class: Type[BaseLangChainEngine]):
        """
        Register a new model type with the factory

        Args:
            name: String identifier for the model
            model_class: The model class to register
        """
        cls._models[name.lower().strip()] = model_class

    @classmethod
    def get_supported_models(cls) -> list[str]:
        """
        Get a list of supported model names

        Returns:
            List of supported model names
        """
        return list(cls._models.keys())