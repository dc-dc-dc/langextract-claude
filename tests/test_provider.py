from unittest.mock import MagicMock, patch

import langextract as lx

from langextract_claude.provider import ClaudeLanguageModel


def _make_response(text):
    block = MagicMock()
    block.text = text
    response = MagicMock()
    response.content = [block]
    return response


def _make_empty_response():
    response = MagicMock()
    response.content = []
    return response


@patch("langextract_claude.provider.anthropic")
class TestInit:
    def test_strips_claude_prefix(self, mock_anthropic):
        model = ClaudeLanguageModel("claude/claude-sonnet-4-5-20250929")
        assert model.model_id == "claude-sonnet-4-5-20250929"

    def test_no_prefix(self, mock_anthropic):
        model = ClaudeLanguageModel("claude-sonnet-4-5-20250929")
        assert model.model_id == "claude-sonnet-4-5-20250929"

    def test_defaults(self, mock_anthropic):
        model = ClaudeLanguageModel("claude/claude-sonnet-4-5-20250929")
        assert model.use_batch_api is False
        assert model.max_tokens == 4096
        assert model.batch_poll_interval == 60


@patch("langextract_claude.provider.anthropic")
class TestSequential:
    def test_single_prompt(self, mock_anthropic):
        model = ClaudeLanguageModel("claude/claude-sonnet-4-5-20250929")
        model.client.messages.create.return_value = _make_response("hello")

        results = list(model.infer(["prompt1"]))

        assert len(results) == 1
        assert results[0][0].score == 1.0
        assert results[0][0].output == "hello"

    def test_multiple_prompts(self, mock_anthropic):
        model = ClaudeLanguageModel("claude/claude-sonnet-4-5-20250929")
        model.client.messages.create.side_effect = [
            _make_response("a"),
            _make_response("b"),
        ]

        results = list(model.infer(["p1", "p2"]))

        assert len(results) == 2
        assert results[0][0].output == "a"
        assert results[1][0].output == "b"

    def test_empty_response(self, mock_anthropic):
        model = ClaudeLanguageModel("claude/claude-sonnet-4-5-20250929")
        model.client.messages.create.return_value = _make_empty_response()

        results = list(model.infer(["prompt"]))

        assert results[0][0].score == 0.0
        assert results[0][0].output == ""

    def test_api_error(self, mock_anthropic):
        model = ClaudeLanguageModel("claude/claude-sonnet-4-5-20250929")
        model.client.messages.create.side_effect = Exception("rate limit")

        results = list(model.infer(["prompt"]))

        assert results[0][0].score == 0.0
        assert "rate limit" in results[0][0].output

    def test_passes_model_and_max_tokens(self, mock_anthropic):
        model = ClaudeLanguageModel("claude/claude-sonnet-4-5-20250929", max_tokens=1024)
        model.client.messages.create.return_value = _make_response("ok")

        list(model.infer(["prompt"]))

        call_kwargs = model.client.messages.create.call_args
        assert call_kwargs.kwargs["model"] == "claude-sonnet-4-5-20250929"
        assert call_kwargs.kwargs["max_tokens"] == 1024
        assert call_kwargs.kwargs["messages"] == [{"role": "user", "content": "prompt"}]


@patch("langextract_claude.provider.time.sleep")
@patch("langextract_claude.provider.anthropic")
class TestBatch:
    def _make_batch_result(self, custom_id, text):
        msg = MagicMock()
        msg.content = [MagicMock(text=text)]
        result = MagicMock()
        result.custom_id = custom_id
        result.result.type = "succeeded"
        result.result.message = msg
        return result

    def _make_errored_result(self, custom_id):
        result = MagicMock()
        result.custom_id = custom_id
        result.result.type = "errored"
        result.result.error = "something went wrong"
        return result

    def _make_expired_result(self, custom_id):
        result = MagicMock()
        result.custom_id = custom_id
        result.result.type = "expired"
        return result

    def test_batch_success(self, mock_anthropic, mock_sleep):
        model = ClaudeLanguageModel("claude/claude-sonnet-4-5-20250929", use_batch_api=True)

        model.client.messages.batches.create.return_value = MagicMock(id="batch-123")
        model.client.messages.batches.retrieve.return_value = MagicMock(processing_status="ended")
        model.client.messages.batches.results.return_value = [
            self._make_batch_result("prompt-0", "result0"),
            self._make_batch_result("prompt-1", "result1"),
        ]

        results = list(model.infer(["p0", "p1"]))

        assert len(results) == 2
        assert results[0][0].output == "result0"
        assert results[1][0].output == "result1"
        mock_sleep.assert_not_called()

    def test_batch_polls_until_ended(self, mock_anthropic, mock_sleep):
        model = ClaudeLanguageModel("claude/claude-sonnet-4-5-20250929", use_batch_api=True, batch_poll_interval=5)

        model.client.messages.batches.create.return_value = MagicMock(id="batch-123")
        pending = MagicMock(processing_status="in_progress")
        pending.request_counts.succeeded = 0
        pending.request_counts.processing = 1
        ended = MagicMock(processing_status="ended")
        model.client.messages.batches.retrieve.side_effect = [pending, ended]
        model.client.messages.batches.results.return_value = [
            self._make_batch_result("prompt-0", "done"),
        ]

        results = list(model.infer(["p0"]))

        assert results[0][0].output == "done"
        mock_sleep.assert_called_once_with(5)

    def test_batch_errored_result(self, mock_anthropic, mock_sleep):
        model = ClaudeLanguageModel("claude/claude-sonnet-4-5-20250929", use_batch_api=True)

        model.client.messages.batches.create.return_value = MagicMock(id="batch-123")
        model.client.messages.batches.retrieve.return_value = MagicMock(processing_status="ended")
        model.client.messages.batches.results.return_value = [
            self._make_errored_result("prompt-0"),
        ]

        results = list(model.infer(["p0"]))

        assert results[0][0].score == 0.0
        assert "Batch error" in results[0][0].output

    def test_batch_expired_result(self, mock_anthropic, mock_sleep):
        model = ClaudeLanguageModel("claude/claude-sonnet-4-5-20250929", use_batch_api=True)

        model.client.messages.batches.create.return_value = MagicMock(id="batch-123")
        model.client.messages.batches.retrieve.return_value = MagicMock(processing_status="ended")
        model.client.messages.batches.results.return_value = [
            self._make_expired_result("prompt-0"),
        ]

        results = list(model.infer(["p0"]))

        assert results[0][0].score == 0.0
        assert results[0][0].output == ""

    def test_batch_out_of_order_results(self, mock_anthropic, mock_sleep):
        model = ClaudeLanguageModel("claude/claude-sonnet-4-5-20250929", use_batch_api=True)

        model.client.messages.batches.create.return_value = MagicMock(id="batch-123")
        model.client.messages.batches.retrieve.return_value = MagicMock(processing_status="ended")
        model.client.messages.batches.results.return_value = [
            self._make_batch_result("prompt-2", "c"),
            self._make_batch_result("prompt-0", "a"),
            self._make_batch_result("prompt-1", "b"),
        ]

        results = list(model.infer(["p0", "p1", "p2"]))

        assert results[0][0].output == "a"
        assert results[1][0].output == "b"
        assert results[2][0].output == "c"

    def test_batch_missing_result(self, mock_anthropic, mock_sleep):
        model = ClaudeLanguageModel("claude/claude-sonnet-4-5-20250929", use_batch_api=True)

        model.client.messages.batches.create.return_value = MagicMock(id="batch-123")
        model.client.messages.batches.retrieve.return_value = MagicMock(processing_status="ended")
        model.client.messages.batches.results.return_value = [
            self._make_batch_result("prompt-0", "a"),
        ]

        results = list(model.infer(["p0", "p1"]))

        assert results[0][0].output == "a"
        assert results[1][0].output == "Missing batch result"
