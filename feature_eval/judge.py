import base64
from typing import Protocol

import anyio

from .prompts import Part, Picture

MEDIA_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}


class Judge(Protocol):
    name: str  # names the judgements file, so different judges never mix answers

    async def __call__(self, system_prompt: str, prompt: list[Part]) -> str: ...


class ClaudeCodeJudge(Judge):
    def __init__(self, model: str = "claude-sonnet-5-5", retries: int = 3):
        self.model = model
        self.retries = retries
        self.name = f"claude-code_{model}"

    async def __call__(self, system_prompt: str, prompt: list[Part]) -> str:
        for attempt in range(self.retries - 1):
            try:
                return await self.ask(system_prompt, prompt)
            except Exception:
                await anyio.sleep(10 * 2**attempt)
        return await self.ask(system_prompt, prompt)

    async def ask(self, system_prompt: str, prompt: list[Part]) -> str:
        # Imported here so that the package works without the SDK when another judge is used.
        from claude_agent_sdk import AssistantMessage, ClaudeAgentOptions, TextBlock, query

        # No tools, no saved session and none of the user's settings, hooks or CLAUDE.md, so the
        # judge answers from the prompt alone.
        options = ClaudeAgentOptions(
            tools=[],
            setting_sources=[],
            system_prompt=system_prompt,
            max_turns=1,
            model=self.model,
            extra_args={"no-session-persistence": None},
        )

        async def messages():
            yield {
                "type": "user",
                "message": {"role": "user", "content": [content_block(p) for p in prompt]},
                "parent_tool_use_id": None,
                "session_id": "judge",
            }

        text = ""
        async for message in query(prompt=messages(), options=options):
            if isinstance(message, AssistantMessage):
                text += "".join(b.text for b in message.content if isinstance(b, TextBlock))
        return text


def content_block(part: Part) -> dict:
    if isinstance(part, Picture):
        return {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": MEDIA_TYPES[part.path.suffix.lower()],
                "data": base64.b64encode(part.path.read_bytes()).decode(),
            },
        }
    return {"type": "text", "text": part.text}
