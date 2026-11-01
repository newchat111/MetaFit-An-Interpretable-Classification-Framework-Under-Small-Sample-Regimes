"""Text generation with local Hugging Face models or OpenAI-compatible APIs.

Dependencies are imported only when their respective agent is initialized.
Each call to ``generate`` is independent and returns the generated text.
"""

from abc import ABC, abstractmethod
from typing import Any


class Agent(ABC):
    """Shared interface for language-model agents."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        **generation_kwargs: Any,
    ) -> str:
        """Return generated text for a prompt."""
        pass


class LocalAgent(Agent):
    """Load a causal model with separate loading and generation options.

    ``model_kwargs`` accepts dtype, device_map, quantization_config, revision,
    and other model-loading options. ``tokenizer_kwargs`` configures tokenizer
    loading. ``generation_kwargs`` and ``chat_template_kwargs`` store defaults
    that can be overridden in ``generate``.
    """

    def __init__(
        self,
        model_name: str,
        temperature: float = 0.7,
        *,
        device: str | None = None,
        max_new_tokens: int = 512,
        model_kwargs: dict[str, Any] | None = None,
        tokenizer_kwargs: dict[str, Any] | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.generation_kwargs = dict(generation_kwargs or {})
        self.chat_template_kwargs = dict(chat_template_kwargs or {})
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, **(tokenizer_kwargs or {}))
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **(model_kwargs or {}))
        if (model_kwargs or {}).get("device_map") is None:
            self.model.to(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.eval()

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        *,
        chat_template_kwargs: dict[str, Any] | None = None,
        **generation_kwargs: Any,
    ) -> str:
        """Generate text, overriding stored generation and template defaults.

        A zero temperature selects greedy decoding. Models with a chat template
        receive formatted messages; other models receive plain text.
        """
        import torch

        if self.tokenizer.chat_template:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                **{**self.chat_template_kwargs, **(chat_template_kwargs or {})},
            )
            inputs = self.tokenizer(
                text, return_tensors="pt", add_special_tokens=False
            )
        else:
            text = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
            inputs = self.tokenizer(text, return_tensors="pt")
        inputs = inputs.to(self.model.device)

        params = {
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            **self.generation_kwargs,
            **generation_kwargs,
        }
        temperature = params.pop("temperature")
        params.setdefault("do_sample", temperature > 0)
        if params["do_sample"]:
            params["temperature"] = temperature
        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id
        if pad_token_id is not None:
            params.setdefault("pad_token_id", pad_token_id)

        with torch.inference_mode():
            output = self.model.generate(**inputs, **params)
        sequences = output.sequences if hasattr(output, "sequences") else output
        new_tokens = sequences[0, inputs["input_ids"].shape[-1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)


class APIAgent(Agent):
    """Generate text with OpenAI Chat Completions or a compatible endpoint.

    ``client_kwargs`` accepts timeout, max_retries, and other client options.
    ``generation_kwargs`` stores endpoint-specific defaults such as top_p,
    max_completion_tokens, response_format, reasoning_effort, and extra_body.
    Use ``temperature=None`` to omit temperature from requests.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str = "gpt-4",
        temperature: float | None = 0.7,
        *,
        base_url: str | None = None,
        client_kwargs: dict[str, Any] | None = None,
        generation_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Use the supplied key, or OPENAI_API_KEY when it is omitted."""
        from openai import OpenAI

        self.model_name = model_name
        self.temperature = temperature
        self.generation_kwargs = dict(generation_kwargs or {})
        self.client = OpenAI(api_key=api_key, base_url=base_url, **(client_kwargs or {}))

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        **generation_kwargs: Any,
    ) -> str:
        """Return one non-streaming reply, overriding stored generation defaults."""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        params = {"temperature": self.temperature, **self.generation_kwargs, **generation_kwargs}
        if params["temperature"] is None:
            params.pop("temperature")
        response = self.client.chat.completions.create(
            model=self.model_name, messages=messages, **params
        )
        return response.choices[0].message.content
