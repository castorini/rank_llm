import os

try:
    from dotenv import load_dotenv
except ImportError:

    def load_dotenv(*args, **kwargs):
        return False


# Common OpenAI API key paths
paths = [
    "OPENAI_API_KEY",
    "OPEN_AI_API_KEY",
]


def get_openai_api_key() -> str:
    load_dotenv(dotenv_path=".env.local")

    for path in paths:
        if os.getenv(path) is not None:
            return os.getenv(path)
    return None


def get_azure_openai_args() -> dict[str, str]:
    load_dotenv(dotenv_path=".env.local")
    azure_args = {
        "api_type": "azure",
        "api_version": os.getenv("AZURE_OPENAI_API_VERSION"),
        "api_base": os.getenv("AZURE_OPENAI_API_BASE"),
    }

    # Sanity check
    assert all(list(azure_args.values())), (
        "Ensure that `AZURE_OPENAI_API_BASE`, `AZURE_OPENAI_API_VERSION` are set"
    )
    return azure_args


genai_path = "GEN_AI_API_KEY"


def get_genai_api_key(genai_path=genai_path) -> str:
    load_dotenv(dotenv_path=".env.local")
    if os.getenv(genai_path) is not None:
        return os.getenv(genai_path)
    return None


def get_openrouter_api_key() -> str:
    load_dotenv(dotenv_path=".env.local")
    if os.getenv("OPENROUTER_API_KEY") is not None:
        return os.getenv("OPENROUTER_API_KEY")
    return None


def get_atlascloud_api_key() -> str:
    load_dotenv(dotenv_path=".env.local")
    if os.getenv("ATLASCLOUD_API_KEY") is not None:
        return os.getenv("ATLASCLOUD_API_KEY")
    return None
