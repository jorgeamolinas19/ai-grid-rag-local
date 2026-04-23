from __future__ import annotations

from dataclasses import asdict
from typing import Iterable

from config import RAGSettings, require_paid_cloud_enabled
from rag_core import Chunk, Source, chunks_as_dicts


class AwsBedrockOpenSearchRAG:
    """Cloud adapter skeleton, disabled unless paid cloud is explicitly enabled.

    This class is intentionally conservative. Construction validates the billing
    guard before any AWS client is created, so simply having the file in the repo
    cannot call Bedrock or OpenSearch.
    """

    def __init__(self, chunks: Iterable[Chunk], settings: RAGSettings):
        require_paid_cloud_enabled(settings)
        self.settings = settings
        self.chunks = list(chunks)
        self._validate_settings()
        self._load_optional_clients()

    def _validate_settings(self) -> None:
        if not self.settings.opensearch_endpoint:
            raise RuntimeError("OPENSEARCH_ENDPOINT is required for AWS mode.")

    def _load_optional_clients(self) -> None:
        try:
            import boto3  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "boto3 is required for AWS mode. Install optional cloud dependencies "
                "with: python -m pip install -r requirements-cloud.txt"
            ) from exc

        self.bedrock = boto3.client("bedrock-runtime", region_name=self.settings.aws_region)

    def retrieve(self, query: str, top_k: int = 3) -> list[Source]:
        raise NotImplementedError(
            "AWS retrieval wiring is intentionally left as an explicit implementation step. "
            "Use Bedrock Titan embeddings for the query, then run OpenSearch hybrid/vector "
            "search against OPENSEARCH_INDEX."
        )

    def answer(self, query: str, top_k: int = 3) -> dict:
        sources = self.retrieve(query, top_k=top_k)
        return {
            "answer": (
                "AWS mode retrieved context successfully, but Bedrock generation has not "
                "been enabled in this guarded starter adapter."
            ),
            "sources": [asdict(source) for source in sources],
        }

    def as_chunks_response(self) -> list[dict]:
        return chunks_as_dicts(self.chunks)
