import logging

from .api_keys import (
    get_atlascloud_api_key,
    get_azure_openai_args,
    get_genai_api_key,
    get_openai_api_key,
    get_openrouter_api_key,
)
from .identity_reranker import IdentityReranker
from .rankllm import RankLLM

try:
    from .reranker import Reranker
except ImportError:
    Reranker = None

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("faiss.loader").setLevel(logging.WARNING)

__all__ = [
    "IdentityReranker",
    "RankLLM",
    "get_atlascloud_api_key",
    "get_azure_openai_args",
    "get_openai_api_key",
    "get_genai_api_key",
    "get_openrouter_api_key",
    "Reranker",
]
