from __future__ import annotations

import os
from dataclasses import dataclass, field


def env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class RAGSettings:
    backend: str = field(
        default_factory=lambda: os.getenv("RAG_BACKEND", "local").strip().lower()
    )
    paid_cloud_enabled: bool = field(
        default_factory=lambda: env_bool("ENABLE_PAID_CLOUD", False)
    )
    aws_region: str = field(default_factory=lambda: os.getenv("AWS_REGION", "us-east-1"))
    bedrock_embed_model_id: str = field(
        default_factory=lambda: os.getenv(
            "BEDROCK_EMBED_MODEL_ID", "amazon.titan-embed-text-v2:0"
        )
    )
    bedrock_chat_model_id: str = field(
        default_factory=lambda: os.getenv(
            "BEDROCK_CHAT_MODEL_ID", "anthropic.claude-3-sonnet-20240229-v1:0"
        )
    )
    opensearch_endpoint: str = field(default_factory=lambda: os.getenv("OPENSEARCH_ENDPOINT", ""))
    opensearch_index: str = field(
        default_factory=lambda: os.getenv("OPENSEARCH_INDEX", "jd-rag-chunks")
    )

    @property
    def is_aws(self) -> bool:
        return self.backend == "aws"

    def public_status(self) -> dict:
        return {
            "backend": self.backend,
            "paid_cloud_enabled": self.paid_cloud_enabled,
            "retrieval": "local-lsa-vector" if not self.is_aws else "bedrock-opensearch",
            "aws_region": self.aws_region if self.is_aws else None,
            "opensearch_index": self.opensearch_index if self.is_aws else None,
        }


def require_paid_cloud_enabled(settings: RAGSettings) -> None:
    if not settings.paid_cloud_enabled:
        raise RuntimeError(
            "AWS mode is disabled. This guard prevents accidental Bedrock or "
            "OpenSearch charges. To enable paid cloud calls, set both "
            "RAG_BACKEND=aws and ENABLE_PAID_CLOUD=true."
        )
