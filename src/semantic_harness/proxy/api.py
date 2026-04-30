from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from typing import Any, AsyncIterator

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .protocols import (
    AnthropicResponse,
    AnthropicContentBlock,
    AnthropicUsage,
    OpenAIResponse,
    OpenAIChoice,
    OpenAIUsage,
)

logger = logging.getLogger("semantic_harness.proxy")


def get_proxy_engine():

    return _proxy_engine


_proxy_engine: Any = None

PROVIDER_URL = os.environ.get("SH_PROXY_PROVIDER_URL", "")
PROVIDER_API_KEY = os.environ.get(
    "SH_PROXY_API_KEY", os.environ.get("ANTHROPIC_API_KEY", "")
)
OPENAI_URL = os.environ.get(
    "SH_PROXY_OPENAI_URL", "https://api.openai.com"
)
OPENAI_API_KEY = os.environ.get(
    "SH_PROXY_OPENAI_API_KEY", os.environ.get("OPENAI_API_KEY", "")
)
PROXY_TIMEOUT = float(os.environ.get("SH_PROXY_TIMEOUT", "120"))


def create_proxy_router(engine: Any) -> APIRouter:
    router = APIRouter(prefix="", tags=["proxy"])

    @router.get("/health")
    def health() -> dict:
        return {"status": "ok", "mode": "proxy"}

    @router.post("/v1/messages")
    async def anthropic_messages(request: Request):
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid JSON body")

        api_key = request.headers.get("x-api-key", PROVIDER_API_KEY)
        if not api_key:
            raise HTTPException(status_code=401, detail="Missing API key")

        model = body.get("model", "claude-3-5-sonnet-20241022")
        messages = body.get("messages", [])
        system = body.get("system")
        temperature = body.get("temperature")
        tools = body.get("tools")
        stream = body.get("stream", False)

        cached = engine.lookup(
            provider="anthropic",
            messages=messages,
            system=system,
            model=model,
            temperature=temperature,
            tools=tools,
        )

        if cached is not None and cached.hit and cached.response:
            logger.info("Cache hit for Anthropic call")
            return _build_anthropic_hit_response(cached.response, model, stream)

        return await _proxy_anthropic(body, api_key, engine, stream)

    @router.post("/v1/chat/completions")
    async def openai_chat_completions(request: Request):
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid JSON body")

        api_key = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
        if not api_key:
            api_key = OPENAI_API_KEY
        if not api_key:
            raise HTTPException(status_code=401, detail="Missing API key")

        model = body.get("model", "gpt-4o")
        messages = body.get("messages", [])
        temperature = body.get("temperature")
        tools = body.get("tools")
        stream = body.get("stream", False)

        cached = engine.lookup(
            provider="openai",
            messages=messages,
            system=None,
            model=model,
            temperature=temperature,
            tools=tools,
        )

        if cached is not None and cached.hit and cached.response:
            logger.info("Cache hit for OpenAI call")
            return _build_openai_hit_response(cached.response, model, stream)

        return await _proxy_openai(body, api_key, engine, stream)

    return router


def _build_anthropic_hit_response(
    response_text: str, model: str, stream: bool
) -> JSONResponse | StreamingResponse:
    msg_id = f"msg_cached_{uuid.uuid4().hex[:12]}"
    response_obj = AnthropicResponse(
        id=msg_id,
        model=model,
        role="assistant",
        content=[AnthropicContentBlock(type="text", text=response_text)],
        stop_reason="end_turn",
        usage=AnthropicUsage(input_tokens=0, output_tokens=0),
    )

    if not stream:
        return JSONResponse(content=response_obj.model_dump(exclude_none=True))

    return StreamingResponse(
        _stream_anthropic_hit(response_obj),
        media_type="text/event-stream",
        headers={
            "x-request-id": msg_id,
            "cache-control": "no-cache",
        },
    )


async def _stream_anthropic_hit(
    response: AnthropicResponse,
) -> AsyncIterator[str]:
    msg_id = response.id

    yield f"event: message_start\ndata: {json.dumps({'type': 'message_start', 'message': {'id': msg_id, 'type': 'message', 'role': 'assistant', 'content': [], 'model': response.model, 'stop_reason': None, 'stop_sequence': None, 'usage': {'input_tokens': 0, 'output_tokens': 0}}})}\n\n"

    for idx, block in enumerate(response.content):
        block_start = {
            "type": "content_block_start",
            "index": idx,
            "content_block": {"type": block.type, "text": ""},
        }
        yield f"event: content_block_start\ndata: {json.dumps(block_start)}\n\n"

        if block.text:
            delta = {
                "type": "content_block_delta",
                "index": idx,
                "delta": {"type": "text_delta", "text": block.text},
            }
            yield f"event: content_block_delta\ndata: {json.dumps(delta)}\n\n"

        stop_event = {"type": "content_block_stop", "index": idx}
        yield f"event: content_block_stop\ndata: {json.dumps(stop_event)}\n\n"

    delta_event = {
        "type": "message_delta",
        "delta": {"stop_reason": response.stop_reason or "end_turn", "stop_sequence": None},
        "usage": {"output_tokens": 0},
    }
    yield f"event: message_delta\ndata: {json.dumps(delta_event)}\n\n"

    yield f"event: message_stop\ndata: {json.dumps({'type': 'message_stop'})}\n\n"

    await asyncio.sleep(0)


def _build_openai_hit_response(
    response_text: str, model: str, stream: bool
) -> JSONResponse | StreamingResponse:
    msg_id = f"chatcmpl_cached_{uuid.uuid4().hex[:12]}"
    now = int(time.time())

    response_obj = OpenAIResponse(
        id=msg_id,
        created=now,
        model=model,
        choices=[
            OpenAIChoice(
                index=0,
                message={"role": "assistant", "content": response_text},
                finish_reason="stop",
            )
        ],
        usage=OpenAIUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
    )

    if not stream:
        return JSONResponse(content=response_obj.model_dump(exclude_none=True))

    return StreamingResponse(
        _stream_openai_hit(response_obj),
        media_type="text/event-stream",
        headers={
            "cache-control": "no-cache",
        },
    )


async def _stream_openai_hit(
    response: OpenAIResponse,
) -> AsyncIterator[str]:
    for choice in response.choices:
        content = choice.message.get("content", "")
        words = content.split()
        for i, word in enumerate(words):
            chunk = {
                "id": response.id,
                "object": "chat.completion.chunk",
                "created": response.created,
                "model": response.model,
                "choices": [
                    {
                        "index": choice.index,
                        "delta": {"content": word + (" " if i < len(words) - 1 else "")},
                        "finish_reason": None,
                    }
                ],
            }
            yield f"data: {json.dumps(chunk)}\n\n"

    final = {
        "id": response.id,
        "object": "chat.completion.chunk",
        "created": response.created,
        "model": response.model,
        "choices": [
            {
                "index": 0,
                "delta": {},
                "finish_reason": "stop",
            }
        ],
    }
    yield f"data: {json.dumps(final)}\n\n"
    yield "data: [DONE]\n\n"

    await asyncio.sleep(0)


async def _proxy_anthropic(
    body: dict[str, Any],
    api_key: str,
    engine: Any,
    stream: bool,
) -> JSONResponse | StreamingResponse:
    import httpx

    provider_url = PROVIDER_URL or "https://api.anthropic.com"
    url = f"{provider_url}/v1/messages"
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }

    async with httpx.AsyncClient(timeout=PROXY_TIMEOUT) as client:
        if stream:
            chunk_buffer: list[dict[str, Any]] = []
            request_body = dict(body)
            request_body["stream"] = True

            async def stream_and_tee() -> AsyncIterator[str]:
                async with client.stream("POST", url, json=request_body, headers=headers) as resp:
                    if resp.status_code >= 400:
                        error_text = await resp.aread()
                        logger.error(f"Provider error {resp.status_code}: {error_text[:500]}")
                        yield f"event: error\ndata: {json.dumps({'type': 'error', 'error': {'message': f'Upstream error: {resp.status_code}'}})}\n\n"
                        return

                    async for line in resp.aiter_lines():
                        if not line.strip():
                            continue
                        if line.startswith("data: "):
                            data_str = line[6:]
                            try:
                                event_data = json.loads(data_str)
                                chunk_buffer.append(event_data)
                            except json.JSONDecodeError:
                                pass
                        yield line + "\n"

                asyncio.create_task(_store_stream_chunks(engine, body, chunk_buffer))

            return StreamingResponse(
                stream_and_tee(),
                media_type="text/event-stream",
                headers={"x-request-id": f"proxy_{uuid.uuid4().hex[:12]}"},
            )
        else:
            resp = await client.post(url, json=body, headers=headers)
            if resp.status_code >= 400:
                error_body = resp.text
                logger.error(f"Provider error {resp.status_code}: {error_body[:500]}")
                return JSONResponse(
                    content=json.loads(error_body) if error_body else {"error": "Upstream error"},
                    status_code=resp.status_code,
                )

            data = resp.json()
            asyncio.create_task(_store_anthropic_nonstream(engine, body, data))
            return JSONResponse(content=data)


async def _proxy_openai(
    body: dict[str, Any],
    api_key: str,
    engine: Any,
    stream: bool,
) -> JSONResponse | StreamingResponse:
    import httpx

    base = OPENAI_URL or "https://api.openai.com"
    url = f"{base}/v1/chat/completions"
    headers = {
        "authorization": f"Bearer {api_key}",
        "content-type": "application/json",
    }

    async with httpx.AsyncClient(timeout=PROXY_TIMEOUT) as client:
        if stream:
            chunk_buffer: list[dict[str, Any]] = []
            request_body = dict(body)
            request_body["stream"] = True

            async def stream_and_tee() -> AsyncIterator[str]:
                async with client.stream("POST", url, json=request_body, headers=headers) as resp:
                    if resp.status_code >= 400:
                        error_text = await resp.aread()
                        logger.error(f"Provider error {resp.status_code}: {error_text[:500]}")
                        yield f"data: {json.dumps({'error': {'message': f'Upstream error: {resp.status_code}'}})}\n\ndata: [DONE]\n\n"
                        return

                    async for line in resp.aiter_lines():
                        if line.startswith("data: "):
                            data_str = line[6:]
                            if data_str.strip() == "[DONE]":
                                yield line + "\n"
                                continue
                            try:
                                event_data = json.loads(data_str)
                                chunk_buffer.append(event_data)
                            except json.JSONDecodeError:
                                pass
                        yield line + "\n"

                asyncio.create_task(_store_stream_openai_chunks(engine, body, chunk_buffer))

            return StreamingResponse(
                stream_and_tee(),
                media_type="text/event-stream",
                headers={"x-request-id": f"proxy_{uuid.uuid4().hex[:12]}"},
            )
        else:
            resp = await client.post(url, json=body, headers=headers)
            if resp.status_code >= 400:
                error_body = resp.text
                logger.error(f"Provider error {resp.status_code}: {error_body[:500]}")
                return JSONResponse(
                    content=json.loads(error_body) if error_body else {"error": "Upstream error"},
                    status_code=resp.status_code,
                )

            data = resp.json()
            asyncio.create_task(_store_openai_nonstream(engine, body, data))
            return JSONResponse(content=data)


async def _store_stream_chunks(
    engine: Any,
    request_data: dict[str, Any],
    chunks: list[dict[str, Any]],
) -> None:
    try:
        await asyncio.sleep(0)
        engine.store_from_anthropic_stream(request_data, chunks)
    except Exception:
        logger.debug("Background cache store failed", exc_info=True)


async def _store_anthropic_nonstream(
    engine: Any,
    request_data: dict[str, Any],
    response_data: dict[str, Any],
) -> None:
    try:
        await asyncio.sleep(0)
        engine.store_from_anthropic_response(request_data, response_data)
    except Exception:
        logger.debug("Background cache store failed", exc_info=True)


async def _store_stream_openai_chunks(
    engine: Any,
    request_data: dict[str, Any],
    chunks: list[dict[str, Any]],
) -> None:
    try:
        await asyncio.sleep(0)
        engine.store_from_openai_stream(request_data, chunks)
    except Exception:
        logger.debug("Background cache store failed", exc_info=True)


async def _store_openai_nonstream(
    engine: Any,
    request_data: dict[str, Any],
    response_data: dict[str, Any],
) -> None:
    try:
        await asyncio.sleep(0)
        engine.store_from_openai_response(request_data, response_data)
    except Exception:
        logger.debug("Background cache store failed", exc_info=True)
