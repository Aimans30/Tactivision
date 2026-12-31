"""/api/analyst. Every request that reaches Gemini needs the access token and fits the limits."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from tactivision.analyst import access, agent, config, gemini

router = APIRouter(prefix="/api/analyst", tags=["analyst"])
MAX_BODY_BYTES = 64 * 1024


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["user", "assistant"]
    text: str = Field(min_length=1, max_length=4000)


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=1000)
    history: list[Turn] = Field(default_factory=list, max_length=8)


def _setup_problem() -> str | None:
    """What stops the analyst from running at all, if anything."""
    if not config.api_key():
        return "GEMINI_API_KEY is not set on the server."
    if not config.access_token():
        return (f"TACTIVISION_ANALYST_TOKEN is not set on the server (at least "
                f"{config.MIN_TOKEN_LENGTH} characters).")
    try:
        config.model(), config.timeout_seconds(), config.max_output_tokens()
        config.per_minute(), config.per_day(), config.tokens_per_day()
    except config.ConfigError as exc:
        return str(exc)
    return None


@router.get("/status")
def status() -> dict:
    problem = _setup_problem()
    return {"enabled": problem is None, "detail": problem}


async def _read(request: Request) -> Question:
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
        raise HTTPException(415, "send JSON")
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > MAX_BODY_BYTES:
            raise HTTPException(413, "The request is too large.")
    try:
        return Question.model_validate_json(bytes(body))
    except ValidationError:
        raise HTTPException(
            422, "A question of 1 to 1000 characters and at most 8 earlier turns are allowed."
        ) from None


def _answer(question: Question) -> dict:
    try:
        call_id = access.reserve()
        return agent.ask(
            question.question, [(t.role, t.text) for t in question.history], call_id
        )
    except access.LimitReached as exc:
        raise HTTPException(429, str(exc), {"Retry-After": str(exc.retry_after)}) from None
    except gemini.ProviderError as exc:
        raise HTTPException(exc.status, str(exc)) from None


@router.post("/chat")
async def chat(request: Request) -> dict:
    """``Authorization: Bearer <TACTIVISION_ANALYST_TOKEN>`` is checked before the body is read."""
    problem = _setup_problem()
    if problem:
        raise HTTPException(503, problem)
    if not access.authorized(request.headers.get("authorization")):
        raise HTTPException(401, "A valid access token is required.",
                            {"WWW-Authenticate": "Bearer"})
    question = await _read(request)
    return await run_in_threadpool(_answer, question)
