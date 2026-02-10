import logging
import time
from collections.abc import Iterator, Sequence

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

import langextract as lx

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


_ANTHROPIC_API_PARAMS = frozenset({
    "metadata", "stop_sequences", "system", "temperature",
    "tool_choice", "tools", "top_k", "top_p",
})


@lx.providers.registry.register(r"^claude/", priority=10)
class ClaudeLanguageModel(lx.core.base_model.BaseLanguageModel):
    def __init__(
        self,
        model_id: str,
        use_batch_api: bool = False,
        batch_poll_interval: int = 60,
        max_tokens: int = 4096,
        **kwargs,
    ):
        super().__init__()
        if model_id.startswith("claude/"):
            self.model_id = model_id[len("claude/"):]
        else:
            self.model_id = model_id
        self.original_model_id = model_id
        self.use_batch_api = use_batch_api
        self.batch_poll_interval = batch_poll_interval
        self.max_tokens = max_tokens
        self.provider_kwargs = {
            k: v for k, v in kwargs.items() if k in _ANTHROPIC_API_PARAMS
        }
        self.client = anthropic.Anthropic()
        logger.debug(f"Initialized ClaudeLanguageModel model - {self.model_id}")

    def infer(
        self, batch_prompts: Sequence[str], **kwargs
    ) -> Iterator[Sequence[lx.core.types.ScoredOutput]]:
        if self.use_batch_api:
            yield from self._infer_batch(batch_prompts, **kwargs)
        else:
            yield from self._infer_sequential(batch_prompts, **kwargs)

    @staticmethod
    def _filter_api_params(params: dict) -> dict:
        return {k: v for k, v in params.items() if k in _ANTHROPIC_API_PARAMS}

    def _infer_sequential(
        self, batch_prompts: Sequence[str], **kwargs
    ) -> Iterator[Sequence[lx.core.types.ScoredOutput]]:
        merged = self._filter_api_params(self.merge_kwargs(kwargs))
        max_tokens = merged.pop("max_tokens", self.max_tokens)
        for prompt in batch_prompts:
            try:
                logger.info(f"Calling Claude API for model {self.model_id}")
                response = self.client.messages.create(
                    model=self.model_id,
                    max_tokens=max_tokens,
                    messages=[{"role": "user", "content": str(prompt)}],
                    **merged,
                )
                content = response.content[0].text if response.content else ""
                if content:
                    yield [lx.core.types.ScoredOutput(score=1.0, output=content)]
                else:
                    logger.warning(f"Empty response from Claude for model {self.model_id}")
                    yield [lx.core.types.ScoredOutput(score=0.0, output="")]
            except Exception as e:
                logger.error(f"Claude API error for model {self.model_id}: {e}")
                yield [lx.core.types.ScoredOutput(score=0.0, output=f"Claude API error: {e}")]

    def _infer_batch(
        self, batch_prompts: Sequence[str], **kwargs
    ) -> Iterator[Sequence[lx.core.types.ScoredOutput]]:
        merged = self._filter_api_params(self.merge_kwargs(kwargs))
        max_tokens = merged.pop("max_tokens", self.max_tokens)

        requests = [
            Request(
                custom_id=f"prompt-{i}",
                params=MessageCreateParamsNonStreaming(
                    model=self.model_id,
                    max_tokens=max_tokens,
                    messages=[{"role": "user", "content": str(prompt)}],
                    **merged,
                ),
            )
            for i, prompt in enumerate(batch_prompts)
        ]

        logger.info(f"Creating Claude batch with {len(requests)} requests")
        message_batch = self.client.messages.batches.create(requests=requests)
        batch_id = message_batch.id
        logger.info(f"Batch created: {batch_id}")

        while True:
            status = self.client.messages.batches.retrieve(batch_id)
            if status.processing_status == "ended":
                break
            logger.info(
                f"Batch {batch_id} still processing "
                f"(succeeded: {status.request_counts.succeeded}, "
                f"processing: {status.request_counts.processing})"
            )
            time.sleep(self.batch_poll_interval)

        results: dict[int, lx.core.types.ScoredOutput] = {}
        for result in self.client.messages.batches.results(batch_id):
            idx = int(result.custom_id.removeprefix("prompt-"))
            match result.result.type:
                case "succeeded":
                    msg = result.result.message
                    content = msg.content[0].text if msg.content else ""
                    results[idx] = lx.core.types.ScoredOutput(score=1.0, output=content)
                case "errored":
                    error = result.result.error
                    logger.error(f"Batch request {result.custom_id} errored: {error}")
                    results[idx] = lx.core.types.ScoredOutput(
                        score=0.0, output=f"Batch error: {error}"
                    )
                case "expired" | "canceled":
                    logger.warning(f"Batch request {result.custom_id} {result.result.type}")
                    results[idx] = lx.core.types.ScoredOutput(score=0.0, output="")

        for i in range(len(batch_prompts)):
            yield [results.get(
                i,
                lx.core.types.ScoredOutput(score=0.0, output="Missing batch result"),
            )]
