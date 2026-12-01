from typing import Literal

from pydantic import BaseModel, Field

KbName = Literal["benchmark", "playground"]
StrategyName = Literal["bm25", "vector", "hybrid", "hybrid_rerank"]


class DocumentCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    text: str = Field(..., min_length=1)
    source_path: str = Field(..., min_length=1)
    license: str = "unknown"


class RebuildRequest(BaseModel):
    embed_backend: Literal["bge", "lsa", "openai_compat"] | None = None
    kb: KbName | None = None


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    strategy: StrategyName = "hybrid_rerank"
    top_k: int = Field(5, ge=1, le=20)
    kb: KbName | None = None


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    strategy: StrategyName = "hybrid_rerank"
    top_k: int = Field(5, ge=1, le=20)
    kb: KbName | None = None
    answer_mode: Literal["auto", "extractive"] = "auto"
    stream: bool = False


class EvalRunRequest(BaseModel):
    strategy: StrategyName = "hybrid_rerank"
    top_k: int = Field(5, ge=1, le=20)
    policy_path: str = "policies/default.yaml"
    out_dir: str = "dist"


class EvalJobCreate(BaseModel):
    strategy: StrategyName = "bm25"
    top_k: int = Field(5, ge=1, le=20)
