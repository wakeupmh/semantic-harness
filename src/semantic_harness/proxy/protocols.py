from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class AnthropicMessageContent(BaseModel):
    type: Literal["text", "tool_use", "tool_result", "image"]
    text: str | None = None
    id: str | None = None
    name: str | None = None
    input: dict[str, Any] | None = None
    tool_use_id: str | None = None
    content: str | list[dict[str, Any]] | None = None
    source: dict[str, Any] | None = None


class AnthropicMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str | list[AnthropicMessageContent]


class AnthropicTool(BaseModel):
    name: str
    description: str | None = None
    input_schema: dict[str, Any] = Field(default_factory=dict)


class AnthropicUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int | None = None
    cache_read_input_tokens: int | None = None


class AnthropicRequest(BaseModel):
    model: str
    messages: list[AnthropicMessage]
    system: str | list[dict[str, Any]] | None = None
    max_tokens: int = 1024
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    stop_sequences: list[str] | None = None
    stream: bool = False
    tools: list[AnthropicTool] | None = None
    tool_choice: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None


class AnthropicContentBlock(BaseModel):
    type: str
    text: str | None = None
    id: str | None = None
    name: str | None = None
    input: dict[str, Any] | None = None


class AnthropicResponse(BaseModel):
    id: str
    type: str = "message"
    role: str = "assistant"
    model: str
    content: list[AnthropicContentBlock]
    stop_reason: str | None = None
    stop_sequence: str | None = None
    usage: AnthropicUsage = Field(default_factory=AnthropicUsage)


class AnthropicStreamEvent(BaseModel):
    type: str


class AnthropicMessageStart(AnthropicStreamEvent):
    type: str = "message_start"
    message: AnthropicResponse


class AnthropicContentBlockStart(AnthropicStreamEvent):
    type: str = "content_block_start"
    index: int
    content_block: AnthropicContentBlock


class AnthropicPing(AnthropicStreamEvent):
    type: str = "ping"


class TextDelta(BaseModel):
    type: str = "text_delta"
    text: str


class AnthropicContentBlockDelta(AnthropicStreamEvent):
    type: str = "content_block_delta"
    index: int
    delta: TextDelta


class AnthropicContentBlockStop(AnthropicStreamEvent):
    type: str = "content_block_stop"
    index: int


class AnthropicMessageDeltaUsage(BaseModel):
    output_tokens: int = 0


class AnthropicMessageDelta(BaseModel):
    stop_reason: str | None = None
    stop_sequence: str | None = None
    usage: AnthropicMessageDeltaUsage


class AnthropicMessageDeltaEvent(AnthropicStreamEvent):
    type: str = "message_delta"
    delta: AnthropicMessageDelta
    usage: AnthropicMessageDeltaUsage = Field(default_factory=AnthropicMessageDeltaUsage)


class AnthropicMessageStop(AnthropicStreamEvent):
    type: str = "message_stop"


class AnthropicErrorResponse(BaseModel):
    type: str = "error"
    error: dict[str, Any]


class CachedResponse(BaseModel):
    text: str
    model: str
    stop_reason: str = "end_turn"
    content_blocks: list[dict[str, Any]] = Field(default_factory=list)
    usage: AnthropicUsage = Field(default_factory=AnthropicUsage)


class OpenAIRequest(BaseModel):
    model: str
    messages: list[dict[str, Any]]
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    stream: bool = False
    stop: list[str] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    user: str | None = None
    response_format: dict[str, Any] | None = None


class OpenAIChoice(BaseModel):
    index: int = 0
    message: dict[str, Any] = Field(default_factory=dict)
    finish_reason: str | None = None
    delta: dict[str, Any] | None = None


class OpenAIUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class OpenAIResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int = 0
    model: str
    choices: list[OpenAIChoice]
    usage: OpenAIUsage = Field(default_factory=OpenAIUsage)


class OpenAICachedResponse(BaseModel):
    text: str
    model: str
    finish_reason: str = "stop"
    usage: OpenAIUsage = Field(default_factory=OpenAIUsage)
