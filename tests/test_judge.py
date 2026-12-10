import base64

import anyio
from PIL import Image
import pytest

from feature_eval import judge
from feature_eval.judge import ClaudeCodeJudge, content_block
from feature_eval.prompts import Picture, Text


def test_a_picture_is_sent_as_a_base64_image_and_text_as_text(tmp_path):
    path = tmp_path / "red.png"
    Image.new("RGB", (2, 2), (255, 0, 0)).save(path)

    picture = content_block(Picture(path))

    assert picture["type"] == "image"
    assert picture["source"]["media_type"] == "image/png"
    assert base64.b64decode(picture["source"]["data"]) == path.read_bytes()
    assert content_block(Text("Test image:")) == {"type": "text", "text": "Test image:"}


class FlakyJudge(ClaudeCodeJudge):
    def __init__(self, failures: int):
        super().__init__(retries=3)
        self.failures = failures

    async def ask(self, system_prompt, prompt):
        if self.failures:
            self.failures -= 1
            raise ConnectionError("CLI exited")
        return "yes"


@pytest.fixture
def sleeps(monkeypatch):
    waited = []

    async def sleep(seconds):
        waited.append(seconds)

    monkeypatch.setattr(judge.anyio, "sleep", sleep)
    return waited


def test_a_failed_call_is_retried_after_a_growing_wait(sleeps):
    answer = anyio.run(FlakyJudge(failures=2), "system", [Text("question")])

    assert answer == "yes"
    assert sleeps == [10, 20]


def test_the_error_of_the_last_retry_is_raised(sleeps):
    with pytest.raises(ConnectionError):
        anyio.run(FlakyJudge(failures=3), "system", [Text("question")])
    assert sleeps == [10, 20]
