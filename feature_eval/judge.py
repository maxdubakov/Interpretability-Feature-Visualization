import base64
from typing import Protocol

import anyio

from .prompts import Part, Picture

MEDIA_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}


class Judge(Protocol):
    name: str

    async def __call__(self, system_prompt: str, prompt: list[Part]) -> str:
        """The judge's raw answer to one prompt."""
        ...


class ClaudeCodeJudge:
    """Claude through the local Claude Code CLI, using its logged-in subscription.

    The judge runs with no tools, no saved session, and none of the user's settings, hooks or
    CLAUDE.md, so it answers from the prompt alone.
    """

    def __init__(self, model: str = "claude-sonnet-5-5", retries: int = 3):
        self.model = model
        self.retries = retries
        self.name = f"claude-code_{model}"

    async def __call__(self, system_prompt: str, prompt: list[Part]) -> str:
        from claude_agent_sdk import AssistantMessage, ClaudeAgentOptions, TextBlock, query

        options = ClaudeAgentOptions(
            tools=[],
            setting_sources=[],
            system_prompt=system_prompt,
            max_turns=1,
            model=self.model,
            extra_args={"no-session-persistence": None},
        )
        content = [_content_block(part) for part in prompt]

        async def messages():
            yield {
                "type": "user",
                "message": {"role": "user", "content": content},
                "parent_tool_use_id": None,
                "session_id": "judge",
            }

        for attempt in range(self.retries):
            try:
                text = ""
                async for message in query(prompt=messages(), options=options):
                    if isinstance(message, AssistantMessage):
                        text += "".join(
                            b.text for b in message.content if isinstance(b, TextBlock)
                        )
                return text
            except Exception:
                if attempt == self.retries - 1:
                    raise
                await anyio.sleep(10 * 2**attempt)
        raise AssertionError("unreachable")


def _content_block(part: Part) -> dict:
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
