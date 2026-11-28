"""The gateway over HTTP: a thin FastAPI layer around `Gateway.handle`.

    python -m llm_reliability.gateway.app            # the critic loop behind the gateway
    python -m llm_reliability.gateway.app --bare     # a bare model call behind it

Deliberately thin, and deliberately not middleware. Middleware sees raw request and
response bytes; the output checks need the answer *and* the evidence it was given, as
structured data. So the checks live in a service layer the endpoint calls, and this
module only translates between HTTP and `GatewayResponse`.

Running it calls the real model: it reads the API key from `.env`, as the eval runners
do. Every response says what the gateway checked, did, and why.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .core import Gateway

# A ceiling, not a charge: Opus 5's hidden thinking counts against max_tokens, and a low
# one returns empty text with no error. Both answerers get the same headroom.
ANSWER_MAX_TOKENS = 16_000


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


def create_app(gateway: Gateway) -> FastAPI:
    app = FastAPI(title="LLM reliability gateway", version="1")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/ask")
    def ask(request: AskRequest) -> dict[str, Any]:
        return asdict(gateway.handle(request.question))

    return app


def build_gateway(bare: bool = False) -> Gateway:  # pragma: no cover - needs the real model
    from ..config import REPO_ROOT, load_settings
    from ..evaluator import Evaluator
    from ..llm.anthropic_client import AnthropicClient
    from ..rag.embeddings import LocalEmbedder
    from ..rag.loop import CriticLoop
    from ..rag.pipeline import BaselineRAG
    from ..rag.retrieval import Retriever
    from ..rag.routing import MetadataRouter, load_filings
    from ..rag.stack import build_retriever
    from ..rag.store import ChunkStore
    from .answerers import BareModelAnswerer, LoopAnswerer
    from .policy import load_policy

    settings = load_settings()
    client = AnthropicClient(settings.require_api_key())
    filings = load_filings(settings.corpus_path / "manifest.json")
    evaluator = Evaluator(client, settings.critic_model)
    max_tokens = ANSWER_MAX_TOKENS
    if bare:
        answerer: Any = BareModelAnswerer(client, settings.generation_model, max_tokens)
    else:
        rag = BaselineRAG(
            build_retriever(Retriever(LocalEmbedder(), ChunkStore(settings.chroma_path)), filings),
            client,
            settings.generation_model,
            max_tokens=max_tokens,
        )
        answerer = LoopAnswerer(CriticLoop(rag, evaluator))
    return Gateway(
        load_policy(REPO_ROOT / "config" / "gateway-policy.yaml"),
        answerer,
        MetadataRouter(filings),
        evaluator=evaluator,
    )


def main() -> None:  # pragma: no cover - starts a server
    import uvicorn

    parser = argparse.ArgumentParser(description="Serve the gateway.")
    parser.add_argument("--bare", action="store_true", help="front a bare model call instead")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(create_app(build_gateway(args.bare)), host="127.0.0.1", port=args.port)


if __name__ == "__main__":  # pragma: no cover
    main()
