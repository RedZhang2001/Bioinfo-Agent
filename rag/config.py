import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


class Config:
    """RAG configuration, loaded from .env file"""

    BAILIAN_API_KEY = os.getenv("BAILIAN_API_KEY", "")
    BAILIAN_BASE_URL = os.getenv("BAILIAN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    BAILIAN_MODEL = os.getenv("BAILIAN_MODEL", "qwen-plus")
    BAILIAN_EMBEDDING_MODEL = os.getenv("BAILIAN_EMBEDDING_MODEL", "text-embedding-v3")
    CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", str(Path(__file__).parent.parent / "data" / "chroma_db"))
    BATCH_SIZE = int(os.getenv("BATCH_SIZE", "5"))

    @classmethod
    def validate(cls):
        if not cls.BAILIAN_API_KEY or cls.BAILIAN_API_KEY == "your_api_key_here":
            raise ValueError("BAILIAN_API_KEY not set! Please copy .env.template to .env and fill in your API Key.")
