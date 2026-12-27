"""Reference PyTorch runtime for single-request Qwen 3 generation.

This module deliberately keeps model loading lazy: the HTTP service can start
without PyTorch or a checkpoint installed. The scheduler introduced in a later
milestone will take ownership of batched prefill and decode execution.
"""

from contextlib import nullcontext
from dataclasses import dataclass
from threading import Thread
from typing import Any, Callable, Optional

from inferix.config import ModelConfig


@dataclass(frozen=True)
class GenerationRequest:
    """One text-generation request for the reference runtime."""

    prompt: Optional[str] = None
    messages: Optional[tuple["ChatMessage", ...]] = None
    max_new_tokens: int = 128
    temperature: float = 0.7
    top_p: float = 0.9

    def __post_init__(self) -> None:
        has_prompt = self.prompt is not None
        has_messages = self.messages is not None
        if has_prompt == has_messages:
            raise ValueError("provide exactly one of prompt or messages")
        if self.prompt is not None and not self.prompt:
            raise ValueError("prompt must not be empty")
        if self.messages is not None and not self.messages:
            raise ValueError("messages must not be empty")
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1")
        if self.temperature < 0:
            raise ValueError("temperature must be non-negative")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in the interval (0, 1]")


@dataclass(frozen=True)
class GenerationResult:
    """Text and accounting metadata returned by a completed generation."""

    text: str
    prompt_tokens: int
    generated_tokens: int
    finish_reason: str
    cached_prompt_tokens: int = 0


@dataclass(frozen=True)
class ChatMessage:
    """A text-only chat message accepted by Qwen's chat template."""

    role: str
    content: str

    def __post_init__(self) -> None:
        if self.role not in {"system", "user", "assistant"}:
            raise ValueError("role must be system, user, or assistant")
        if not self.content:
            raise ValueError("content must not be empty")


Loader = Callable[[ModelConfig], tuple[Any, Any, str, Callable[[], Any]]]


class QwenRuntime:
    """Lazy, single-request Qwen runtime backed by Hugging Face PyTorch models."""

    def __init__(self, config: ModelConfig, loader: Optional[Loader] = None) -> None:
        self.config = config
        self._loader = loader or _load_model
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: Optional[str] = None
        self._inference_context: Callable[[], Any] = nullcontext

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Load tokenizer and model weights once, on first use."""
        if not self.is_loaded:
            self._tokenizer, self._model, self._device, self._inference_context = self._loader(
                self.config
            )

    def generate(self, request: GenerationRequest) -> GenerationResult:
        """Generate text for one prompt using standard autoregressive decoding."""
        self.load()
        encoded = self._encode(request)
        prompt_tokens = _sequence_length(encoded["input_ids"])

        with self._inference_context():
            output_ids = self._model.generate(**encoded, **self._generation_options(request))

        generated_ids = output_ids[0][prompt_tokens:]
        generated_tokens = _sequence_length(generated_ids)
        text = self._tokenizer.decode(generated_ids, skip_special_tokens=True)
        finish_reason = "length" if generated_tokens == request.max_new_tokens else "stop"
        return GenerationResult(
            text=text,
            prompt_tokens=prompt_tokens,
            generated_tokens=generated_tokens,
            finish_reason=finish_reason,
        )

    def stream(
        self,
        request: GenerationRequest,
        is_cancelled: Callable[[], bool] = lambda: False,
    ) -> Any:
        """Yield decoded response chunks while the model generates in a worker thread."""
        self.load()
        try:
            from transformers import StoppingCriteriaList, TextIteratorStreamer
        except ImportError as error:
            raise RuntimeError("Streaming requires the optional runtime dependencies.") from error

        streamer = TextIteratorStreamer(self._tokenizer, skip_prompt=True, skip_special_tokens=True)
        options = self._generation_options(request)
        options["streamer"] = streamer
        options["stopping_criteria"] = StoppingCriteriaList(
            [_make_cancellation_criteria(is_cancelled)]
        )
        errors: list[BaseException] = []

        def run_generation() -> None:
            try:
                with self._inference_context():
                    self._model.generate(**self._encode(request), **options)
            except BaseException as error:  # pragma: no cover - backend-dependent failures.
                errors.append(error)
                streamer.end()

        thread = Thread(target=run_generation, daemon=True)
        thread.start()
        yield from streamer
        thread.join()
        if errors:
            raise errors[0]

    def _encode(self, request: GenerationRequest) -> Any:
        messages = request.messages
        if messages is None:
            messages = (ChatMessage(role="user", content=request.prompt or ""),)
        encoded = self._tokenizer.apply_chat_template(
            [{"role": message.role, "content": message.content} for message in messages],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        return _move_to_device(encoded, self._device)

    def _generation_options(self, request: GenerationRequest) -> dict[str, Any]:
        options: dict[str, Any] = {
            "max_new_tokens": request.max_new_tokens,
            "pad_token_id": _pad_token_id(self._tokenizer),
        }
        if request.temperature == 0:
            options["do_sample"] = False
        else:
            options.update(
                do_sample=True,
                temperature=request.temperature,
                top_p=request.top_p,
            )
        return options


def _make_cancellation_criteria(is_cancelled: Callable[[], bool]) -> Any:
    """Create a Transformers stopping criterion without importing it at server startup."""
    from transformers import StoppingCriteria

    class CancellationCriteria(StoppingCriteria):
        def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
            return is_cancelled()

    return CancellationCriteria()


def _move_to_device(encoded: Any, device: Optional[str]) -> Any:
    """Move a tokenizer batch to the loaded model device when it supports ``to``."""
    if device is not None and hasattr(encoded, "to"):
        return encoded.to(device)
    return encoded


def _sequence_length(token_ids: Any) -> int:
    """Return the final sequence dimension for tensor-like or list-like IDs."""
    shape = getattr(token_ids, "shape", None)
    if shape is not None:
        return int(shape[-1])
    if token_ids and isinstance(token_ids[0], (list, tuple)):
        return len(token_ids[0])
    return len(token_ids)


def _pad_token_id(tokenizer: Any) -> Optional[int]:
    """Read a pad token ID from a tokenizer."""
    return getattr(tokenizer, "pad_token_id", None)


def _load_model(config: ModelConfig) -> tuple[Any, Any, str, Callable[[], Any]]:
    """Load a tokenizer and the selected forward implementation."""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as error:
        message = (
            "Runtime dependencies are missing or too old. Install with: "
            "pip install -e '.[runtime]'"
        )
        raise RuntimeError(message) from error

    device = _resolve_device(config.device, torch)
    dtype = _resolve_dtype(config.dtype, device, torch)
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_id,
        trust_remote_code=config.trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if config.model_impl == "native":
        from inferix.native_qwen3 import load_native_qwen3

        model = load_native_qwen3(config.model_id, device, dtype)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            config.model_id,
            torch_dtype=dtype,
            trust_remote_code=config.trust_remote_code,
        )
        model.to(device)
        model.eval()
    return tokenizer, model, device, torch.inference_mode


def _resolve_device(requested: str, torch: Any) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _resolve_dtype(requested: str, device: str, torch: Any) -> Any:
    supported = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    if requested == "auto":
        return torch.float16 if device.split(":", 1)[0] in {"cuda", "mps"} else torch.float32
    if requested not in supported:
        choices = ", ".join(("auto", *supported))
        raise ValueError(f"dtype must be one of: {choices}")
    return supported[requested]
