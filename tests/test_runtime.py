from contextlib import nullcontext

import pytest

from inferix.config import ModelConfig
from inferix.engine.runtime import ChatMessage, GenerationRequest, QwenRuntime


class FakeBatch(dict):
    def __init__(self) -> None:
        super().__init__(input_ids=[[11, 12]])
        self.device = None

    def to(self, device: str) -> "FakeBatch":
        self.device = device
        return self


class FakeTokenizer:
    pad_token_id = 0

    def __init__(self) -> None:
        self.messages = []

    def apply_chat_template(self, messages: list[object], **kwargs: object) -> FakeBatch:
        self.messages = messages
        assert kwargs["add_generation_prompt"] is True
        assert kwargs["tokenize"] is True
        assert kwargs["return_dict"] is True
        assert kwargs["return_tensors"] == "pt"
        return FakeBatch()

    def decode(self, token_ids: list[int], skip_special_tokens: bool) -> str:
        assert skip_special_tokens is True
        return "world" if token_ids == [13, 14] else ""


class FakeModel:
    def __init__(self) -> None:
        self.calls = []

    def generate(self, **kwargs: object) -> list[list[int]]:
        self.calls.append(kwargs)
        return [[11, 12, 13, 14]]


def test_runtime_loads_lazily_and_generates() -> None:
    model = FakeModel()
    load_count = 0

    def load(_: ModelConfig):
        nonlocal load_count
        load_count += 1
        return FakeTokenizer(), model, "cpu", nullcontext

    runtime = QwenRuntime(ModelConfig(), loader=load)

    assert runtime.is_loaded is False
    result = runtime.generate(GenerationRequest("hello", max_new_tokens=4, temperature=0))

    assert runtime.is_loaded is True
    assert load_count == 1
    assert result.text == "world"
    assert result.prompt_tokens == 2
    assert result.generated_tokens == 2
    assert result.finish_reason == "stop"
    assert model.calls[0]["do_sample"] is False


def test_runtime_sets_sampling_options() -> None:
    model = FakeModel()
    runtime = QwenRuntime(
        ModelConfig(),
        loader=lambda _: (FakeTokenizer(), model, "cpu", nullcontext),
    )

    runtime.generate(GenerationRequest("hello", temperature=0.5, top_p=0.8))

    assert model.calls[0]["do_sample"] is True
    assert model.calls[0]["temperature"] == 0.5
    assert model.calls[0]["top_p"] == 0.8


def test_runtime_accepts_chat_history() -> None:
    model = FakeModel()
    tokenizer = FakeTokenizer()
    runtime = QwenRuntime(
        ModelConfig(),
        loader=lambda _: (tokenizer, model, "cpu", nullcontext),
    )

    runtime.generate(
        GenerationRequest(
            messages=(
                ChatMessage(role="system", content="Be concise."),
                ChatMessage(role="user", content="hello"),
            )
        )
    )

    assert model.calls
    assert tokenizer.messages[0]["role"] == "system"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"prompt": ""}, "prompt"),
        ({"prompt": "hello", "max_new_tokens": 0}, "max_new_tokens"),
        ({"prompt": "hello", "temperature": -1}, "temperature"),
        ({"prompt": "hello", "top_p": 0}, "top_p"),
        ({}, "exactly one"),
        ({"prompt": "hello", "messages": ()}, "exactly one"),
    ],
)
def test_generation_request_rejects_invalid_options(
    kwargs: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        GenerationRequest(**kwargs)
