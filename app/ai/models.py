import logging

from pydantic_ai.exceptions import (
    ModelConnectionError,
    ModelRateLimitError,
    ModelServerError,
    ModelUnavailableError,
    UserError,
)
from pydantic_ai.models import Model, infer_model
from pydantic_ai.models.fallback import FallbackModel

logger = logging.getLogger(__name__)

TRANSIENT_MODEL_ERRORS: tuple[type[Exception], ...] = (
    ModelUnavailableError,
    ModelRateLimitError,
    ModelServerError,
    ModelConnectionError,
)


def is_transient_model_error(error: BaseException) -> bool:
    """Return True when the AI provider failed with a temporary error that should be retried."""
    if isinstance(error, TRANSIENT_MODEL_ERRORS):
        return True
    if isinstance(error, BaseExceptionGroup):
        return bool(error.exceptions) and all(is_transient_model_error(e) for e in error.exceptions)
    return False


def build_model(primary: str, fallbacks: str = "") -> Model | FallbackModel:
    """Build a model with optional fallback models for transient provider errors."""
    primary_model = infer_model(primary)
    fallback_names = [
        name.strip()
        for name in fallbacks.split(",")
        if name.strip() and name.strip() != primary
    ]
    resolved_fallbacks: list[Model] = []
    for name in fallback_names:
        try:
            resolved_fallbacks.append(infer_model(name))
        except UserError as err:
            logger.warning("Skipping fallback model %s: %s", name, err)

    if not resolved_fallbacks:
        return primary_model
    return FallbackModel(primary_model, *resolved_fallbacks, fallback_on=TRANSIENT_MODEL_ERRORS)
