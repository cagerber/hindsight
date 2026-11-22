import pytest

from hindsight_api.engine.llm_wrapper import create_llm_provider, sanitize_llm_output


def test_create_llm_provider_preserves_positional_timeout_compatibility():
    """The new Ollama knob must not steal the old positional timeout slot."""
    impl = create_llm_provider(
        "ollama",
        "",
        "",
        "llama3.2",
        "low",
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        False,
        None,
        None,
        7.5,
    )

    assert impl.timeout == 7.5
    assert impl.ollama_num_ctx is None


def test_llm_provider_preserves_positional_timeout_compatibility():
    """The new Ollama knob must not steal the old positional timeout slot."""
    from hindsight_api.engine.llm_wrapper import LLMProvider

    provider = LLMProvider(
        "ollama",
        "",
        "",
        "llama3.2",
        "low",
        None,
        None,
        None,
        None,
        False,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        7.5,
    )

    assert provider.timeout == 7.5
    assert provider.ollama_num_ctx is None


def test_llm_provider_threads_ollama_num_ctx_to_provider_impl():
    """LLMProvider carries the native Ollama context override to the implementation."""
    from hindsight_api.engine.llm_wrapper import LLMProvider

    provider = LLMProvider(
        provider="ollama",
        api_key="",
        base_url="",
        model="llama3.2",
        ollama_num_ctx=65536,
    )

    assert provider.ollama_num_ctx == 65536
    assert provider._provider_impl.ollama_num_ctx == 65536


@pytest.mark.parametrize("bad_value", [0, -1, 1.5, "65536", True])
def test_llm_provider_rejects_invalid_ollama_num_ctx(bad_value):
    """Direct callers should fail before sending invalid Ollama request options."""
    from hindsight_api.engine.llm_wrapper import LLMProvider

    with pytest.raises(ValueError, match="ollama_num_ctx"):
        LLMProvider(
            provider="ollama",
            api_key="",
            base_url="",
            model="llama3.2",
            ollama_num_ctx=bad_value,
        )


@pytest.mark.parametrize("bad_value", [0, -1, 1.5, "65536", True])
def test_openai_compatible_llm_rejects_invalid_ollama_num_ctx(bad_value):
    """The provider implementation also validates direct construction."""
    from hindsight_api.engine.providers.openai_compatible_llm import OpenAICompatibleLLM

    with pytest.raises(ValueError, match="ollama_num_ctx"):
        OpenAICompatibleLLM(
            provider="ollama",
            api_key="",
            base_url="",
            model="llama3.2",
            ollama_num_ctx=bad_value,
        )


def test_llm_provider_from_env_reads_ollama_num_ctx(monkeypatch):
    """Direct env construction uses the same optional positive-int parser."""
    from hindsight_api.config import ENV_LLM_OLLAMA_NUM_CTX, clear_config_cache
    from hindsight_api.engine.llm_wrapper import LLMProvider

    monkeypatch.setenv("HINDSIGHT_API_LLM_PROVIDER", "ollama")
    monkeypatch.setenv(ENV_LLM_OLLAMA_NUM_CTX, "32768")
    clear_config_cache()

    provider = LLMProvider.from_env()

    assert provider.ollama_num_ctx == 32768
    assert provider._provider_impl.ollama_num_ctx == 32768
    clear_config_cache()


@pytest.mark.asyncio
async def test_native_ollama_omits_num_ctx_unless_configured():
    """Native Ollama calls should not override the model context window by default."""
    from pydantic import BaseModel

    from hindsight_api.engine.providers.openai_compatible_llm import OpenAICompatibleLLM
    from tests.ollama_stub import chat_body, ollama_stub

    class Answer(BaseModel):
        ok: bool

    async with ollama_stub(chat_body('{"ok": true}')) as stub:
        default_provider = OpenAICompatibleLLM(
            provider="ollama",
            api_key="",
            base_url=stub.openai_base_url,
            model="llama3.2",
        )
        await default_provider._call_ollama_native(
            messages=[{"role": "user", "content": "ping"}],
            response_format=Answer,
            max_completion_tokens=None,
            temperature=None,
            max_retries=0,
            initial_backoff=1,
            max_backoff=1,
            skip_validation=False,
        )

        configured_provider = OpenAICompatibleLLM(
            provider="ollama",
            api_key="",
            base_url=stub.openai_base_url,
            model="llama3.2",
            ollama_num_ctx=65536,
        )
        await configured_provider._call_ollama_native(
            messages=[{"role": "user", "content": "ping"}],
            response_format=Answer,
            max_completion_tokens=None,
            temperature=None,
            max_retries=0,
            initial_backoff=1,
            max_backoff=1,
            skip_validation=False,
        )
        await default_provider.cleanup()
        await configured_provider.cleanup()

    calls = stub.requests
    assert "num_ctx" not in calls[0].json["options"]
    assert calls[0].json["options"]["num_batch"] == 512
    assert calls[1].json["options"]["num_ctx"] == 65536


@pytest.mark.parametrize(
    "input_text, expected",
    [
        # Null bytes stripped
        ("hello\x00world", "helloworld"),
        ("FIRST\u0000PAGE", "FIRSTPAGE"),
        # Multiple null bytes
        ("\x00\x00text\x00", "text"),
        # Other control characters stripped (non-whitespace)
        ("text\x01\x02\x03end", "textend"),
        ("text\x08end", "textend"),  # backspace
        ("text\x0cend", "textend"),  # form feed
        ("text\x0bend", "textend"),  # vertical tab
        ("text\x1fend", "textend"),  # unit separator
        ("text\x7fend", "textend"),  # DEL
        # Whitespace preserved
        ("hello\tworld", "hello\tworld"),
        ("hello\nworld", "hello\nworld"),
        ("hello\r\nworld", "hello\r\nworld"),
        # Unicode surrogates stripped
        ("text\ud800end", "textend"),
        ("text\udfffend", "textend"),
        # Clean text unchanged
        ("normal text", "normal text"),
        ("unicode: café naïve", "unicode: café naïve"),
        # Edge cases
        ("", ""),
        (None, None),
    ],
)
def test_sanitize_llm_output(input_text, expected):
    assert sanitize_llm_output(input_text) == expected


# --- parse_llm_json: structural repair of malformed LLM JSON (#2547/#2544) ---


def test_parse_llm_json_valid_passthrough():
    from hindsight_api.engine.llm_wrapper import parse_llm_json

    assert parse_llm_json('{"a": 1, "b": "two"}') == {"a": 1, "b": "two"}


def test_parse_llm_json_strips_fences():
    from hindsight_api.engine.llm_wrapper import parse_llm_json

    assert parse_llm_json('```json\n{"a": 1}\n```') == {"a": 1}


@pytest.mark.parametrize(
    "malformed,expected",
    [
        ('{"a": 1,}', {"a": 1}),  # trailing comma
        ('{"a": "unterminated', {"a": "unterminated"}),  # unterminated string
        ("{'a': 'single quotes'}", {"a": "single quotes"}),  # single quotes
        (r'{"path": "C:\Users"}', {"path": "C:\\Users"}),  # invalid \escape (#2504)
        ('```json\n{"a": 1,}\n```', {"a": 1}),  # fenced + trailing comma
    ],
)
def test_parse_llm_json_repairs_structural_malformation(malformed, expected):
    from hindsight_api.engine.llm_wrapper import parse_llm_json

    assert parse_llm_json(malformed) == expected


def test_parse_llm_json_control_char_scrub_still_works():
    from hindsight_api.engine.llm_wrapper import parse_llm_json

    # Raw control char embedded in a string value — scrubbed to a space, no repair.
    assert parse_llm_json('{"a": "line\x01break"}') == {"a": "line break"}


def test_parse_llm_json_preserves_raw_line_breaks_in_strings():
    """A raw newline in a string is content, not noise (#3361).

    A model writing a markdown table into a JSON string often forgets to escape
    its line breaks. Blanking them out delivers the table already welded onto
    one line, and nothing downstream can tell that apart from prose.
    """
    from hindsight_api.engine.llm_wrapper import parse_llm_json

    table = "| a | b |\n| --- | --- |\n| 1 | 2 |"
    assert parse_llm_json('{"text": "%s"}' % table.replace("\n", "\n")) == {"text": table}
    assert parse_llm_json('{"a": "tab\there"}') == {"a": "tab\there"}
    assert parse_llm_json('{"a": "back\\\\slash and \\" quote"}') == {"a": 'back\\slash and " quote'}


def test_parse_llm_json_stray_quote_keeps_later_objects():
    """One unescaped quote in a value must not wreck the objects after it (#6729).

    The quote used to throw off the newline-escaping pass, so the repair saw the
    rest of the reply as one string and returned the first fact plus fragments.
    """
    from hindsight_api.engine.llm_wrapper import parse_llm_json

    raw = (
        "```json\n"
        '{\n  "facts": [\n'
        '    {\n      "what": "Tools disabled: `a` and `b".",\n      "fact_type": "world"\n    },\n'
        '    {\n      "what": "User kept compaction off.",\n      "fact_type": "world"\n    }\n'
        "  ]\n}\n```"
    )
    facts = parse_llm_json(raw)["facts"]
    assert [type(f) for f in facts] == [dict, dict]
    assert facts[1] == {"what": "User kept compaction off.", "fact_type": "world"}


def test_parse_llm_json_repair_keeps_raw_line_breaks():
    """A reply that needs repair still keeps the line breaks inside its strings."""
    from hindsight_api.engine.llm_wrapper import parse_llm_json

    assert parse_llm_json('{"a": "row 1\nrow 2",}') == {"a": "row 1\nrow 2"}


@pytest.mark.parametrize("garbage", ["", "   ", "not json at all !!!", "```json\n```"])
def test_parse_llm_json_unrecoverable_raises(garbage):
    """Repair that yields an empty result must not masquerade as success — the
    contract is to raise so retry ladders / the #1833 fail-loud path can act."""
    import json

    from hindsight_api.engine.llm_wrapper import parse_llm_json

    with pytest.raises(json.JSONDecodeError):
        parse_llm_json(garbage)


def test_llm_provider_constructor_ignores_global_config(monkeypatch):
    """The constructor uses only its arguments — it never reads global config.

    Resolving the server-level default for an omitted field is the caller's job
    (MemoryEngine's per-op builds, _member_to_llm, and from_env). Keeping the
    constructor config-free makes a provider's effective settings a pure function
    of its arguments, which is what lets each member of a multi-LLM chain be
    configured independently.
    """
    import json

    from hindsight_api.config import (
        ENV_LLM_DEFAULT_HEADERS,
        ENV_LLM_PROMPT_CACHE_ENABLED,
        clear_config_cache,
    )
    from hindsight_api.engine.llm_wrapper import LLMProvider

    # Global config sets a non-default header map and enables prompt caching...
    monkeypatch.setenv(ENV_LLM_DEFAULT_HEADERS, json.dumps({"x-from": "global"}))
    monkeypatch.setenv(ENV_LLM_PROMPT_CACHE_ENABLED, "true")  # also the global default
    clear_config_cache()

    # ...but a directly-constructed provider that omits them does NOT inherit them.
    provider = LLMProvider(provider="mock", api_key="", base_url="", model="m")
    assert provider.default_headers is None
    assert provider.prompt_cache_enabled is False  # constructor default, not the global True

    clear_config_cache()


def test_llm_provider_constructor_ignores_global_safety_settings(monkeypatch):
    """A Gemini provider built directly does not pull safety settings from config."""
    import json
    from unittest.mock import MagicMock, patch

    from hindsight_api.config import ENV_LLM_GEMINI_SAFETY_SETTINGS, clear_config_cache
    from hindsight_api.engine.llm_wrapper import LLMProvider

    monkeypatch.setenv(
        ENV_LLM_GEMINI_SAFETY_SETTINGS,
        json.dumps([{"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"}]),
    )
    clear_config_cache()

    with patch("google.genai.Client", return_value=MagicMock()):
        provider = LLMProvider(provider="gemini", api_key="k", base_url="", model="gemini-2.5-flash")

    assert provider.gemini_safety_settings is None  # not inherited from global config

    clear_config_cache()


def test_reask_messages_appends_the_reply_as_text_and_the_correction():
    """The re-ask keeps the request as a prefix and replays any reply shape as a string (#4965)."""
    from pydantic import BaseModel

    from hindsight_api.engine.llm_wrapper import reask_messages

    class _Reply(BaseModel):
        facts: list[str]

    request = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    for reply, text in [
        ({"a": "é"}, '{"a": "é"}'),
        ([{"a": 1}, {"a": 2}], '[{"a": 1}, {"a": 2}]'),
        (_Reply(facts=["x"]), '{"facts":["x"]}'),
        ("raw text", "raw text"),
        (None, ""),
    ]:
        out = reask_messages(request, reply, "fix it")
        assert out[:2] == request
        assert out[2:] == [{"role": "assistant", "content": text}, {"role": "user", "content": "fix it"}]
    assert len(request) == 2  # the caller's list is not mutated


def test_llm_provider_batch_base_url_is_appended_positionally():
    """The new parameter is appended, so the old positional call shape is unchanged."""
    from hindsight_api.engine.llm_wrapper import LLMProvider

    provider = LLMProvider(
        "ollama",
        "",
        "",
        "llama3.2",
        "low",
        None,
        None,
        None,
        None,
        False,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        7.5,
    )

    assert provider.timeout == 7.5
    assert provider.batch_base_url is None


def test_llm_provider_threads_batch_base_url_to_provider_impl():
    """The separate Batch API host reaches OpenAICompatibleLLM, normalized."""
    from hindsight_api.engine.llm_wrapper import LLMProvider

    provider = LLMProvider(
        provider="openai",
        api_key="sk-test",
        base_url="https://chat.example/v1",
        model="gpt-4o-mini",
        batch_base_url="https://batch.example/v1/",
    )

    assert provider.batch_base_url == "https://batch.example/v1/"
    assert provider._provider_impl._batch_base_url == "https://batch.example/v1"


@pytest.mark.asyncio
async def test_openai_compatible_batch_over_http_on_batch_host_sends_name():
    """With a batch host the Batch API is plain HTTP there, carries the vendor's ``name``, and chat is untouched."""
    import json as _json

    from aiohttp import web
    from aiohttp.test_utils import TestServer

    from hindsight_api.engine.llm_interface import BatchRequest
    from hindsight_api.engine.providers.openai_compatible_llm import OpenAICompatibleLLM

    seen: list[tuple[str, str, object]] = []

    async def upload(request):
        seen.append(("POST", "/v1/files", request.headers.get("Authorization")))
        await request.post()
        return web.json_response({"id": "file-1"})

    async def create(request):
        body = await request.json()
        seen.append(("POST", "/v1/batches", body))
        return web.json_response({"id": "batch-1", "status": "validating"})

    async def retrieve(request):
        return web.json_response(
            {
                "id": "batch-1",
                "status": "completed",
                "output_file_id": "out-1",
                "request_counts": {"total": 1, "completed": 1},
            }
        )

    async def content(request):
        line = {"custom_id": "c1", "response": {"body": {"choices": [{"message": {"content": "hi"}}]}}}
        return web.Response(text=_json.dumps(line) + "\n")

    app = web.Application()
    app.router.add_post("/v1/files", upload)
    app.router.add_post("/v1/batches", create)
    app.router.add_get("/v1/batches/batch-1", retrieve)
    app.router.add_get("/v1/files/out-1/content", content)
    server = TestServer(app)
    await server.start_server()
    try:
        llm = OpenAICompatibleLLM(
            provider="openai",
            api_key="sk-test",
            base_url="https://chat.invalid/v1",
            model="m",
            batch_base_url=f"http://127.0.0.1:{server.port}/v1/",
        )
        submission = await llm.submit_batch([BatchRequest(custom_id="c1", body={"model": "m", "messages": []})])
        assert submission.batch_id == "batch-1"
        assert seen[0] == ("POST", "/v1/files", "Bearer sk-test")
        assert seen[1][2]["name"] == "hindsight-openai-batch"
        assert seen[1][2]["input_file_id"] == "file-1"

        status = await llm.get_batch_status("batch-1")
        assert status.status == "completed" and status.request_counts.completed == 1
        results = await llm.retrieve_batch_results("batch-1")
        assert [r.custom_id for r in results] == ["c1"]
        await llm.cleanup()
    finally:
        await server.close()


def test_openai_compatible_batch_without_batch_host_keeps_sdk_path():
    """No batch_base_url: no HTTP-driven batch path is configured (the SDK client serves batch)."""
    from hindsight_api.engine.providers.openai_compatible_llm import OpenAICompatibleLLM

    llm = OpenAICompatibleLLM(provider="openai", api_key="sk-test", base_url="https://chat.example/v1", model="m")

    assert llm._batch_base_url is None


def test_config_reads_batch_base_url_env(monkeypatch):
    """Both the global and retain-role batch hosts round-trip from the environment."""
    from hindsight_api.config import (
        ENV_LLM_BATCH_BASE_URL,
        ENV_RETAIN_LLM_BATCH_BASE_URL,
        HindsightConfig,
        clear_config_cache,
    )

    monkeypatch.setenv("HINDSIGHT_API_LLM_PROVIDER", "openai")
    monkeypatch.setenv("HINDSIGHT_API_LLM_API_KEY", "sk-test")
    monkeypatch.setenv("HINDSIGHT_API_SKIP_LLM_VERIFICATION", "true")
    monkeypatch.setenv(ENV_LLM_BATCH_BASE_URL, "https://batch.example/v1")
    monkeypatch.setenv(ENV_RETAIN_LLM_BATCH_BASE_URL, "https://retain-batch.example/v1")
    clear_config_cache()

    try:
        config = HindsightConfig.from_env()
        assert config.llm_batch_base_url == "https://batch.example/v1"
        assert config.retain_llm_batch_base_url == "https://retain-batch.example/v1"
    finally:
        monkeypatch.delenv(ENV_LLM_BATCH_BASE_URL, raising=False)
        monkeypatch.delenv(ENV_RETAIN_LLM_BATCH_BASE_URL, raising=False)
        clear_config_cache()

    assert HindsightConfig.from_env().llm_batch_base_url is None
    assert HindsightConfig.from_env().retain_llm_batch_base_url is None
    clear_config_cache()
