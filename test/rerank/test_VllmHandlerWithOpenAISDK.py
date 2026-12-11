import asyncio
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from rank_llm.rerank.vllm_handler_with_openai_sdk import (
    VllmHandlerWithOpenAISDK,
    chat_template_omits_bos,
)


class TestVllmHandlerWithOpenAISDK(unittest.TestCase):
    @patch("rank_llm.rerank.vllm_handler_with_openai_sdk.AsyncOpenAI")
    @patch("rank_llm.rerank.vllm_handler_with_openai_sdk.OpenAI")
    @patch("rank_llm.rerank.vllm_handler_with_openai_sdk.AutoTokenizer")
    def setUp(self, mock_tokenizer_class, mock_openai_class, mock_async_openai_class):
        self.mock_tokenizer_class = mock_tokenizer_class
        self.mock_sync_client = mock_openai_class.return_value
        self.mock_async_client = mock_async_openai_class.return_value
        self.mock_tokenizer = mock_tokenizer_class.from_pretrained.return_value

        mock_model_data = MagicMock()
        mock_model_data.id = "default-model"
        self.mock_sync_client.models.list.return_value.data = [mock_model_data]

        self.handler = VllmHandlerWithOpenAISDK(
            base_url="http://localhost:8000/v1", model="test-model"
        )

    def test_init(self):
        self.assertEqual(self.handler._model, "test-model")
        self.assertEqual(self.handler._tokenizer, self.mock_tokenizer)
        self.mock_tokenizer_class.from_pretrained.assert_called_once_with(
            "test-model", trust_remote_code=True
        )

    def test_get_tokenizer(self):
        self.assertEqual(self.handler.get_tokenizer(), self.mock_tokenizer)

    def test_chat_completion_async_success(self):
        mock_response = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = "test content"
        mock_choice.message.reasoning = "test reasoning"
        mock_response.choices = [mock_choice]
        mock_response.usage.model_dump.return_value = {"prompt_tokens": 10}

        self.mock_async_client.chat.completions.create = AsyncMock(return_value=mock_response)

        messages = [{"role": "user", "content": "hello"}]
        text, reasoning, usage = asyncio.run(
            self.handler.chat_completion_async(messages, temperature=0)
        )

        self.mock_async_client.chat.completions.create.assert_called_once_with(
            model="test-model", messages=messages, temperature=0
        )
        self.assertEqual(text, "test content")
        self.assertEqual(reasoning, "test reasoning")
        self.assertEqual(usage, {"prompt_tokens": 10})

    def test_chat_completion_async_failure(self):
        self.mock_async_client.chat.completions.create = AsyncMock(
            side_effect=Exception("API Error")
        )

        messages = [{"role": "user", "content": "hello"}]
        text, reasoning, usage = asyncio.run(self.handler.chat_completion_async(messages))

        self.assertEqual(text, "API Error")
        self.assertEqual(reasoning, "")
        self.assertEqual(usage, {})

    def test_concurrent_requests_all_succeed(self):
        """All concurrent coroutines complete independently."""
        call_count = 0

        async def mock_create(model, messages, **kwargs):
            nonlocal call_count
            call_count += 1
            mock_resp = MagicMock()
            mock_resp.choices = [MagicMock()]
            mock_resp.choices[0].message.content = messages[0]["content"]
            mock_resp.choices[0].message.reasoning = ""
            mock_resp.usage.model_dump.return_value = {}
            return mock_resp

        self.mock_async_client.chat.completions.create = mock_create

        prompts = [
            [{"role": "user", "content": "p1"}],
            [{"role": "user", "content": "p2"}],
            [{"role": "user", "content": "p3"}],
        ]

        async def run():
            return await asyncio.gather(*[self.handler.chat_completion_async(p) for p in prompts])

        results = asyncio.run(run())

        self.assertEqual(call_count, 3)
        self.assertEqual(results[0][0], "p1")
        self.assertEqual(results[1][0], "p2")
        self.assertEqual(results[2][0], "p3")

    def test_partial_failures_in_batch(self):
        """A failing request returns the error string; others still succeed."""

        async def mock_create(model, messages, **kwargs):
            if "fail" in messages[0]["content"]:
                raise Exception("Specific Error")
            mock_resp = MagicMock()
            mock_resp.choices = [MagicMock()]
            mock_resp.choices[0].message.content = "success"
            mock_resp.choices[0].message.reasoning = ""
            mock_resp.usage.model_dump.return_value = {}
            return mock_resp

        self.mock_async_client.chat.completions.create = mock_create

        prompts = [
            [{"role": "user", "content": "success"}],
            [{"role": "user", "content": "fail"}],
            [{"role": "user", "content": "success"}],
        ]

        async def run():
            return await asyncio.gather(*[self.handler.chat_completion_async(p) for p in prompts])

        results = asyncio.run(run())

        self.assertEqual(len(results), 3)
        self.assertEqual(results[0][0], "success")
        self.assertEqual(results[1][0], "Specific Error")
        self.assertEqual(results[2][0], "success")

    def test_score_from_top_logprobs(self):
        top = [
            {"token": "yes", "logprob": -0.1},
            {"token": "no", "logprob": -2.0},
        ]
        score, _, _ = VllmHandlerWithOpenAISDK.score_from_top_logprobs(top)
        self.assertGreater(score, 0.5)

    def test_score_from_top_logprobs_mixed_case(self):
        top = [
            {"token": "YES", "logprob": -0.2},
            {"token": "No", "logprob": -1.5},
        ]
        score, _, _ = VllmHandlerWithOpenAISDK.score_from_top_logprobs(top)
        self.assertGreater(score, 0.5)

    def test_score_from_top_logprobs_whitespace_in_token_string(self):
        top = [
            {"token": "yes ", "logprob": -0.1},
            {"token": "no", "logprob": -2.0},
        ]
        score, _, _ = VllmHandlerWithOpenAISDK.score_from_top_logprobs(top)
        self.assertGreater(score, 0.5)

    def test_chat_completion_score_async(self):
        mock_lp = MagicMock()
        mock_lp.token = "yes"
        mock_lp.logprob = -0.05
        mock_content_lp = MagicMock()
        mock_content_lp.top_logprobs = [mock_lp]
        mock_choice = MagicMock()
        mock_choice.message.content = "yes"
        mock_choice.logprobs.content = [mock_content_lp]
        mock_resp = MagicMock()
        mock_resp.choices = [mock_choice]
        mock_resp.usage.model_dump.return_value = {
            "prompt_tokens": 3,
            "completion_tokens": 1,
        }
        self.mock_async_client.chat.completions.create = AsyncMock(return_value=mock_resp)

        async def run():
            return await self.handler.chat_completion_score_async(
                [{"role": "user", "content": "hi"}]
            )

        text, out_tok, score, usage = asyncio.run(run())
        self.assertEqual(text, "yes")
        self.assertEqual(out_tok, 1)
        self.assertGreater(score, 0.5)
        self.assertIn("prompt_tokens", usage)


class _ChatTokenizer:
    """A tokenizer with a Zephyr-style chat template, optionally writing BOS."""

    def __init__(
        self,
        bos_token="<s>",
        bos_token_id=1,
        adds_bos=True,
        template_writes_bos=False,
        has_template=True,
    ):
        self.bos_token = bos_token
        self.bos_token_id = bos_token_id
        self.adds_bos = adds_bos
        self.template_writes_bos = template_writes_bos
        self.has_template = has_template

    def encode(self, text, add_special_tokens=True):
        ids = [ord(c) for c in text]
        if add_special_tokens and self.adds_bos:
            return [self.bos_token_id, *ids]
        return ids

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        if not self.has_template:
            raise ValueError("no chat template")
        text = "".join(f"<|{m['role']}|>\n{m['content']}</s>\n" for m in messages)
        if add_generation_prompt:
            text += "<|assistant|>\n"
        return f"{self.bos_token}{text}" if self.template_writes_bos else text


class TestChatTemplateOmitsBos(unittest.TestCase):
    def test_template_without_bos(self):
        self.assertTrue(chat_template_omits_bos(_ChatTokenizer()))

    def test_template_that_writes_bos(self):
        self.assertFalse(chat_template_omits_bos(_ChatTokenizer(template_writes_bos=True)))

    def test_tokenizer_without_bos(self):
        self.assertFalse(chat_template_omits_bos(_ChatTokenizer(bos_token=None, bos_token_id=None)))

    def test_tokenizer_that_does_not_add_bos(self):
        self.assertFalse(chat_template_omits_bos(_ChatTokenizer(adds_bos=False)))

    def test_tokenizer_without_chat_template(self):
        self.assertFalse(chat_template_omits_bos(_ChatTokenizer(has_template=False)))

    def test_mock_tokenizer(self):
        self.assertFalse(chat_template_omits_bos(MagicMock()))


class TestServerBos(unittest.TestCase):
    """Requests ask the server for BOS only when the chat template omits it."""

    def _handler(self, tokenizer):
        with (
            patch("rank_llm.rerank.vllm_handler_with_openai_sdk.AutoTokenizer") as tok_cls,
            patch("rank_llm.rerank.vllm_handler_with_openai_sdk.OpenAI"),
            patch("rank_llm.rerank.vllm_handler_with_openai_sdk.AsyncOpenAI") as async_cls,
        ):
            tok_cls.from_pretrained.return_value = tokenizer
            handler = VllmHandlerWithOpenAISDK(base_url="http://localhost:8000/v1", model="m")
        response = MagicMock()
        response.choices[0].message.content = "[1] > [2]"
        response.choices[0].message.reasoning = ""
        response.usage.model_dump.return_value = {}
        create = AsyncMock(return_value=response)
        async_cls.return_value.chat.completions.create = create
        return handler, create

    def test_adds_bos_when_template_omits_it(self):
        handler, create = self._handler(_ChatTokenizer())
        asyncio.run(
            handler.chat_completion_async(
                [{"role": "user", "content": "hi"}],
                max_tokens=5,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
        )
        create.assert_called_once_with(
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=5,
            extra_body={
                "chat_template_kwargs": {"enable_thinking": False},
                "add_special_tokens": True,
            },
        )

    def test_score_request_adds_bos_too(self):
        handler, create = self._handler(_ChatTokenizer())
        asyncio.run(handler.chat_completion_score_async([{"role": "user", "content": "hi"}]))
        self.assertTrue(create.call_args.kwargs["extra_body"]["add_special_tokens"])

    def test_caller_setting_wins(self):
        handler, create = self._handler(_ChatTokenizer())
        asyncio.run(
            handler.chat_completion_async(
                [{"role": "user", "content": "hi"}],
                extra_body={"add_special_tokens": False},
            )
        )
        self.assertEqual(create.call_args.kwargs["extra_body"], {"add_special_tokens": False})

    def test_request_unchanged_when_template_writes_bos(self):
        handler, create = self._handler(_ChatTokenizer(template_writes_bos=True))
        asyncio.run(
            handler.chat_completion_async([{"role": "user", "content": "hi"}], max_tokens=5)
        )
        create.assert_called_once_with(
            model="m", messages=[{"role": "user", "content": "hi"}], max_tokens=5
        )


if __name__ == "__main__":
    unittest.main()
