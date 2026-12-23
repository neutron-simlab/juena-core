"""A model that refuses with 429 is left alone until its block ends."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import openai
import pytest
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from juena_core.agents import rate_limit
from juena_core.agents.specialist_runtime import resilience_middleware

QUESTION = {"messages": [("user", "hi")]}


@pytest.fixture
def provider(monkeypatch):  # noqa: ANN001, ANN201
    """A local model server: ``failing`` maps a model to its status and headers."""

    asked: list[str] = []
    failing: dict[str, tuple[int, dict[str, str]]] = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None: ...

        def do_POST(self) -> None:
            model = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["model"]
            asked.append(model)
            status, headers = failing.get(model, (200, {}))
            reply = {
                "id": "1", "object": "chat.completion", "created": 1, "model": model,
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": model}}],
            }
            body = json.dumps(reply).encode() if status == 200 else b""
            self.send_response(status)
            for name, value in {"Content-Type": "application/json", **headers}.items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(rate_limit, "monotonic", lambda: clock.now)
    monkeypatch.setattr(rate_limit, "_BLOCKED", {})
    monkeypatch.setattr("time.sleep", lambda seconds: None)

    def agent(*models: str, api_key: object = "key"):  # noqa: ANN202
        first, *backups = (
            ChatOpenAI(
                model=model, api_key=api_key, max_retries=0,
                base_url=f"http://127.0.0.1:{server.server_port}/v1",
            )
            for model in models
        )
        return create_agent(
            first,
            [],
            middleware=resilience_middleware(backups, model_call_limit=None, tool_call_limit=9),
        )

    yield SimpleNamespace(agent=agent, asked=asked, failing=failing, clock=clock)
    server.shutdown()
    server.server_close()


@pytest.mark.asyncio
async def test_a_refused_model_is_skipped_until_its_block_ends(provider) -> None:  # noqa: ANN001
    provider.failing["main"] = (429, {"Retry-After": "120"})
    agent = provider.agent("main", "backup")

    assert (await agent.ainvoke(QUESTION))["messages"][-1].content == "backup"
    assert provider.asked == ["main", "backup"]

    provider.failing.clear()
    provider.clock.now += 119
    await agent.ainvoke(QUESTION)
    # Another agent of this process uses the same key, so it is blocked as well.
    await provider.agent("main", "backup").ainvoke(QUESTION)
    assert provider.asked[2:] == ["backup", "backup"]

    provider.clock.now += 1
    assert (await agent.ainvoke(QUESTION))["messages"][-1].content == "main"


def test_a_block_without_a_stated_length_lasts_a_minute(provider) -> None:  # noqa: ANN001
    provider.failing["main"] = (429, {})
    agent = provider.agent("main", "backup")
    agent.invoke(QUESTION)
    provider.clock.now += 59
    agent.invoke(QUESTION)
    provider.clock.now += 1
    agent.invoke(QUESTION)

    assert provider.asked == ["main", "backup", "backup", "main", "backup"]


def test_a_personal_key_blocks_only_its_user(provider) -> None:  # noqa: ANN001
    provider.failing["main"] = (429, {"Retry-After": "60"})
    agent = provider.agent("main", "backup", api_key=lambda: "key of the current user")

    for user in ("ada", "ada", "grace"):
        agent.invoke(QUESTION, context={"user_id": user})

    assert provider.asked == ["main", "backup", "backup", "main", "backup"]


def test_without_a_backup_the_refusal_reaches_the_application(provider) -> None:  # noqa: ANN001
    provider.failing["main"] = (429, {"Retry-After": "60"})
    agent = provider.agent("main")

    for _ in range(2):
        with pytest.raises(openai.RateLimitError) as refused:
            agent.invoke(QUESTION)
        assert refused.value.status_code == 429
    assert provider.asked == ["main"]


@pytest.mark.parametrize("failure", [(503, {}), (429, {"Retry-After": "1"})])
def test_a_failure_that_may_pass_soon_is_still_retried(provider, failure) -> None:  # noqa: ANN001
    provider.failing["main"] = failure
    provider.agent("main", "backup").invoke(QUESTION)

    assert provider.asked == ["main"] * 4 + ["backup"]
