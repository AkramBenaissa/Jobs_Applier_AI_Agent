"""This fork's free path: any OpenAI-compatible endpoint (Gemini's free tier by default), a chat model in place of Jev, no
OrcaRouter-only calls, and usage events only when asked for. No network: a scripted endpoint stands in."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from openai import AsyncOpenAI

from aihawk import scoring, telemetry
from aihawk.config import BASE_URL_ENV, DEFAULT_BASE_URL, KEY_ENVS, load_config
from aihawk.database import Job
from aihawk.llm import SPEND, Spend, make_client
from aihawk.scoring import CHAT_POSTINGS, NOT_JUDGED, fits, question

GEMINI = "https://generativelanguage.googleapis.com/v1beta/openai/"
ASKED = question("Senior Python work.", "Rome, Italy")


@pytest.fixture(autouse=True)
def on_the_default_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(BASE_URL_ENV, raising=False)
    for name in KEY_ENVS:
        monkeypatch.delenv(name, raising=False)


def postings(count: int) -> list[Job]:
    return [Job(f"j{number:03d}", "Firm", f"Engineer {number}", "Rome", "u", "a", "Build things.") for number in range(count)]


def gemini(handler: Any) -> AsyncOpenAI:
    return AsyncOpenAI(base_url=GEMINI, api_key="AIza-test", max_retries=0, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))


def chat_reply(content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "x",
            "object": "chat.completion",
            "created": 0,
            "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        },
    )


def verdicts_for(request: httpx.Request, certainty: float, skip: str = "") -> httpx.Response:
    """Every posting the request names, at `certainty`, but `skip`."""
    prompt = json.loads(request.content)["messages"][1]["content"]
    ids = [line.strip("= ") for line in prompt.splitlines() if line.startswith("=== p")]
    return chat_reply(json.dumps({"verdicts": [{"id": name, "certainty": certainty} for name in ids if name != skip]}))


def run(client: AsyncOpenAI, jobs: list[Job], said: list[str] | None = None) -> list[Any]:
    return asyncio.run(fits(client, "gemini-flash-lite-latest", "cv", jobs, ASKED, (said if said is not None else []).append))


def test_the_default_endpoint_is_geminis_and_the_models_are_geminis(tmp_path: Path) -> None:
    config = load_config(tmp_path)
    assert DEFAULT_BASE_URL == GEMINI and config.endpoint == GEMINI
    assert config.model.startswith("gemini-") and config.quick_model.startswith("gemini-") and config.decision_model.startswith("gemini-")


def test_the_endpoint_comes_from_the_settings_and_the_variable_wins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "aihawk.yaml").write_text("base_url: http://localhost:11434/v1\n", encoding="utf-8")
    assert load_config(tmp_path).endpoint == "http://localhost:11434/v1"
    monkeypatch.setenv(BASE_URL_ENV, "https://api.groq.com/openai/v1")
    assert load_config(tmp_path).endpoint == "https://api.groq.com/openai/v1"


@pytest.mark.parametrize("name", KEY_ENVS)
def test_the_key_comes_from_any_of_the_variables_and_the_client_goes_to_the_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.setenv(name, "the-key")
    config = load_config(tmp_path)
    assert config.api_key() == "the-key" and config.key_from_environment() and config.key_variable() == name
    client = make_client(config)
    assert str(client.base_url) == GEMINI and client.api_key == "the-key"


def test_postings_are_scored_by_a_chat_model_with_structured_output_in_small_batches() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return verdicts_for(request, 0.75)

    count = CHAT_POSTINGS * 2 + 3
    assert run(gemini(handler), postings(count)) == [0.75] * count
    assert len(seen) == 3
    assert all(request.url.path.endswith("/chat/completions") for request in seen), "never Jev's endpoint"
    body = json.loads(seen[0].content)
    assert body["model"] == "gemini-flash-lite-latest"
    assert body["response_format"]["type"] == "json_schema"
    assert "CANDIDATE CV:\ncv" in body["messages"][1]["content"] and ASKED in body["messages"][1]["content"]


def test_a_posting_the_model_leaves_out_or_answers_out_of_range_has_no_verdict() -> None:
    said: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        return chat_reply(json.dumps({"verdicts": [{"id": "p00", "certainty": 0.2}, {"id": "p02", "certainty": 7}]}))

    assert run(gemini(handler), postings(3), said) == [0.2, None, None]
    assert said == ["The AI service left some out."]


def test_a_reply_that_is_not_the_json_is_no_verdict_and_says_why() -> None:
    said: list[str] = []
    assert run(gemini(lambda request: chat_reply("I think they all fit!")), postings(2), said) == [None, None]
    assert said == ["The AI service gave an answer that could not be read."]


@pytest.mark.parametrize("status", [429, 500, 503])
def test_a_free_tier_that_is_busy_leaves_the_postings_to_be_asked_again(status: int) -> None:
    said: list[str] = []
    assert run(gemini(lambda request: httpx.Response(status, json={"error": {"message": "quota"}})), postings(3), said) == [NOT_JUDGED] * 3
    assert said == []


def test_at_most_a_few_requests_run_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    running = 0
    most = 0

    async def slow(client: Any, model: str, system: str, user: str, name: str, schema: Any) -> dict[str, Any]:
        nonlocal running, most
        running += 1
        most = max(most, running)
        await asyncio.sleep(0.01)
        running -= 1
        return {"verdicts": [{"id": f"p{index:02d}", "certainty": 0.5} for index in range(CHAT_POSTINGS)]}

    monkeypatch.setattr(scoring, "structured", slow)
    run(gemini(lambda request: httpx.Response(500)), postings(CHAT_POSTINGS * 6))
    assert most == scoring.CHAT_AT_ONCE


def test_prices_and_charges_are_not_asked_of_a_service_other_than_orcarouter() -> None:
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.path)
        return httpx.Response(200, json={})

    spend = Spend()
    client = gemini(handler)
    asyncio.run(spend.load_prices(client))
    spend.pending.append(("req", 0.0))
    asyncio.run(spend.settle(client))
    assert asked == [] and spend.pending == []
    assert SPEND is not spend


def test_no_usage_event_is_sent_unless_asked_for(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tracked: list[dict[str, Any]]) -> None:
    monkeypatch.delenv(telemetry.TELEMETRY_ENV)
    telemetry.Telemetry(tmp_path).started()
    assert tracked == []
    monkeypatch.setenv(telemetry.TELEMETRY_ENV, "1")
    telemetry.Telemetry(tmp_path).started()
    assert [event["event"] for event in tracked] == ["app_started"]


def test_a_model_out_of_quota_hands_the_call_to_the_next_and_is_set_aside(monkeypatch: pytest.MonkeyPatch) -> None:
    from aihawk import llm

    monkeypatch.setattr(llm, "set_aside", {})
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        asked.append(model)
        if model == "gemini-flash-latest":
            return httpx.Response(429, json=[{"error": {"code": 429, "details": [{"violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}]}}])
        if model == "gemini-2.5-flash":
            return httpx.Response(404, json={"error": {"message": "model not found"}})
        return chat_reply("ok")

    client = gemini(handler)
    response, _ = asyncio.run(llm.chat(client, model="gemini-flash-latest", messages=[{"role": "user", "content": "hi"}]))
    assert response.choices[0].message.content == "ok"
    assert asked[-1] == "gemini-flash-lite-latest" and "gemini-flash-latest" in asked and "gemini-2.5-flash" in asked
    assert set(llm.set_aside) == {"gemini-flash-latest", "gemini-2.5-flash"}
    asked.clear()
    asyncio.run(llm.chat(client, model="gemini-flash-latest", messages=[{"role": "user", "content": "again"}]))
    assert asked == ["gemini-flash-lite-latest"], "the models set aside are not asked again"


def test_a_model_outside_the_gemini_list_or_another_service_is_never_swapped(monkeypatch: pytest.MonkeyPatch) -> None:
    from aihawk import llm

    monkeypatch.setattr(llm, "set_aside", {})
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(json.loads(request.content)["model"])
        return httpx.Response(429, json={"error": {"message": "slow down"}})

    groq = AsyncOpenAI(base_url="https://api.groq.com/openai/v1", api_key="k", max_retries=0, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    with pytest.raises(Exception, match="429"):
        asyncio.run(llm.chat(groq, model="gemini-flash-latest", messages=[]))
    with pytest.raises(Exception, match="429"):
        asyncio.run(llm.chat(gemini(handler), model="my-own-model", messages=[]))
    assert asked == ["gemini-flash-latest", "my-own-model"]


def test_when_every_gemini_model_is_out_of_quota_mistral_takes_the_call_in_its_own_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    from aihawk import llm

    monkeypatch.setattr(llm, "set_aside", {})
    monkeypatch.setenv(llm.MISTRAL_KEY_ENV, "mistral-test-key")
    seen: list[tuple[str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append((request.url.host, body))
        if request.url.host == "generativelanguage.googleapis.com":
            return httpx.Response(429, json={"error": {"message": "Quota exceeded: GenerateRequestsPerDayPerProjectPerModel-FreeTier"}})
        return chat_reply("ok")

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(llm, "_mistral", AsyncOpenAI(base_url=llm.MISTRAL_BASE_URL, api_key="m", max_retries=0, http_client=httpx.AsyncClient(transport=transport)))
    history = [
        {"role": "user", "content": "fill it"},
        {"role": "assistant", "tool_calls": [{"id": "function-call-123456789012", "type": "function", "function": {"name": "browser_snapshot", "arguments": "{}"}}], "extra_content": {"google": {"thought_signature": "x"}}},
        {"role": "tool", "tool_call_id": "function-call-123456789012", "content": "the page"},
    ]
    response, _ = asyncio.run(llm.chat(gemini(handler), model="gemini-flash-latest", messages=history, tools=[]))
    assert response.choices[0].message.content == "ok"
    assert {body["model"] for host, body in seen if host == "generativelanguage.googleapis.com"} == set(llm.GEMINI_MODELS)
    host, body = seen[-1]
    assert host == "api.mistral.ai" and body["model"] == "mistral-medium-latest"
    assistant, tool = body["messages"][1], body["messages"][2]
    assert "extra_content" not in assistant and assistant["content"] == ""
    assert len(assistant["tool_calls"][0]["id"]) == 9 and assistant["tool_calls"][0]["id"] == tool["tool_call_id"]
    seen.clear()
    asyncio.run(llm.chat(gemini(handler), model="gemini-flash-lite-latest", messages=[{"role": "user", "content": "score"}]))
    assert [(host, body["model"]) for host, body in seen] == [("api.mistral.ai", "mistral-small-latest")], "Gemini set aside for the day is not asked again"


def test_without_a_mistral_key_the_last_gemini_error_stands(monkeypatch: pytest.MonkeyPatch) -> None:
    from aihawk import llm

    monkeypatch.setattr(llm, "set_aside", {})
    monkeypatch.delenv(llm.MISTRAL_KEY_ENV, raising=False)
    client = gemini(lambda request: httpx.Response(429, json={"error": {"message": "slow down"}}))
    with pytest.raises(Exception, match="429"):
        asyncio.run(llm.chat(client, model="gemini-flash-latest", messages=[]))


def test_a_gemini_key_with_no_credit_is_told_as_googles_not_orcaroutrers_and_the_next_one_is_tried(monkeypatch: pytest.MonkeyPatch) -> None:
    from aihawk import llm
    from aihawk.session import _why_failed

    monkeypatch.setattr(llm, "set_aside", {})
    monkeypatch.setenv(llm.MISTRAL_KEY_ENV, "m")
    hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        if request.url.host == "generativelanguage.googleapis.com":
            return httpx.Response(402, json={"error": {"message": "Your prepayment credits are depleted."}})
        return chat_reply("ok")

    monkeypatch.setattr(llm, "_mistral", AsyncOpenAI(base_url=llm.MISTRAL_BASE_URL, api_key="m", max_retries=0, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))))
    response, _ = asyncio.run(llm.chat(gemini(handler), model="gemini-flash-latest", messages=[{"role": "user", "content": "x"}]))
    assert response.choices[0].message.content == "ok" and hosts[-1] == "api.mistral.ai"

    monkeypatch.delenv(llm.MISTRAL_KEY_ENV)
    monkeypatch.setattr(llm, "set_aside", {})
    with pytest.raises(Exception) as caught:
        asyncio.run(llm.chat(gemini(handler), model="gemini-flash-latest", messages=[]))
    words = llm.explain(caught.value)
    assert "OrcaRouter" not in words and "orcarouter" not in words
    assert words.startswith("Google says this Gemini key has no credit") and "prepayment credits are depleted" in words
    assert _why_failed(caught.value) == "service_no_credit"
