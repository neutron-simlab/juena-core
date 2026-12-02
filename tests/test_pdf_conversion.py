"""PDF conversions are admitted, queued, stopped and timed out without overlapping."""

import asyncio
import threading

import pytest

from juena_core.server.chat import pdf_conversion
from juena_core.server.chat.pdf_conversion import BUSY_MESSAGE, WAITING_LABEL, PdfConversion


class Converter:
    """A converter each call of which blocks until the test releases it."""

    def __init__(self):
        self.calls: list[str] = []
        self.started = {name: threading.Event() for name in "abcd"}
        self.release = {name: threading.Event() for name in "abcd"}
        self.exited = {name: threading.Event() for name in "abcd"}

    def __call__(self, content: bytes, filename: str) -> str:
        self.calls.append(filename)
        self.started[filename].set()
        try:
            self.release[filename].wait(10)
            return f"# {filename}\n\n{content.decode()}"
        finally:
            self.exited[filename].set()

    def release_all(self):
        for event in self.release.values():
            event.set()


async def until(condition, seconds=3.0):
    async with asyncio.timeout(seconds):
        while not condition():
            await asyncio.sleep(0.005)


async def convert(conversion, name, statuses=None):
    async with conversion.admit(statuses.append if statuses is not None else None) as slot:
        return await slot.run(b"text", name)


@pytest.fixture
def converter():
    result = Converter()
    yield result
    result.release_all()


@pytest.mark.asyncio
@pytest.mark.parametrize(("max_waiting", "refused"), [(2, "d"), (1, "c")])
async def test_requests_beyond_running_and_waiting_capacity_are_refused_at_once(converter, max_waiting, refused):
    conversion = PdfConversion(converter, timeout_seconds=5, max_waiting=max_waiting)
    names = "abcd"[: "abcd".index(refused)]
    tasks = [asyncio.create_task(convert(conversion, name)) for name in names]
    await until(lambda: conversion._admitted == len(names))
    await asyncio.to_thread(converter.started["a"].wait, 3)
    with pytest.raises(ValueError, match=BUSY_MESSAGE.split(";")[0]):
        await convert(conversion, refused)
    converter.release_all()
    assert [r.decode() for r in await asyncio.gather(*tasks)] == [f"# {n}\n\ntext" for n in names]
    assert refused not in converter.calls


@pytest.mark.asyncio
async def test_stopped_waiter_never_converts_and_says_it_waited(converter):
    conversion = PdfConversion(converter, timeout_seconds=5)
    first = asyncio.create_task(convert(conversion, "a"))
    await asyncio.to_thread(converter.started["a"].wait, 3)
    statuses = []
    waiting = asyncio.create_task(convert(conversion, "b", statuses))
    await until(lambda: conversion._admitted == 2)
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    assert statuses == [WAITING_LABEL]
    converter.release["a"].set()
    await first
    # The freed slot goes to a later request, not to the stopped one.
    converter.release["c"].set()
    await convert(conversion, "c")
    assert converter.calls == ["a", "c"]


@pytest.mark.asyncio
async def test_timed_out_worker_keeps_its_slot_and_waiters_expire_without_converting(converter):
    conversion = PdfConversion(converter, timeout_seconds=0.2, grace_seconds=0.1, queue_wait_seconds=0.3)
    first = asyncio.create_task(convert(conversion, "a"))
    await asyncio.to_thread(converter.started["a"].wait, 3)
    second = asyncio.create_task(convert(conversion, "b"))
    with pytest.raises(ValueError, match="took too long"):
        await first
    # A's request is gone but its worker still runs, so B waits and expires.
    with pytest.raises(ValueError, match=BUSY_MESSAGE.split(";")[0]):
        await second
    assert converter.calls == ["a"] and not converter.exited["a"].is_set()
    converter.release["a"].set()
    await asyncio.to_thread(converter.exited["a"].wait, 3)
    await until(lambda: not conversion._semaphore.locked())
    converter.release["c"].set()
    assert await convert(conversion, "c") == b"# c\n\ntext"
    assert converter.calls == ["a", "c"]


@pytest.mark.asyncio
async def test_stopped_conversion_holds_its_slot_until_the_worker_exits(converter):
    conversion = PdfConversion(converter, timeout_seconds=5)
    first = asyncio.create_task(convert(conversion, "a"))
    await asyncio.to_thread(converter.started["a"].wait, 3)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    second = asyncio.create_task(convert(conversion, "b"))
    await asyncio.sleep(0.1)
    assert not converter.started["b"].is_set()
    # Ordinary work on the event loop is not held up meanwhile.
    assert await asyncio.wait_for(asyncio.sleep(0, result="free"), 1) == "free"
    converter.release["a"].set()
    await asyncio.to_thread(converter.started["b"].wait, 3)
    assert converter.exited["a"].is_set()
    converter.release["b"].set()
    assert await second == b"# b\n\ntext"


@pytest.mark.asyncio
async def test_markdown_is_cleaned_and_bounded_for_the_reader(monkeypatch):
    async def run(markdown):
        conversion = PdfConversion(lambda content, name: markdown, timeout_seconds=5)
        async with conversion.admit() as slot:
            return await slot.run(b"", "paper.pdf")

    assert await run("# Title\x00\n\nbody") == b"# Title\n\nbody"
    with pytest.raises(ValueError, match="no extractable text"):
        await run(" \x00\n")
    monkeypatch.setattr(pdf_conversion, "MAX_TEXT_READ_BYTES", 8)
    assert await run("12345678") == b"12345678"
    with pytest.raises(ValueError, match="more than the agent can read"):
        await run("123456789")


@pytest.mark.asyncio
async def test_converter_refusal_reaches_the_caller_and_frees_the_slot():
    def refuse(content, name):
        raise ValueError(f"'{name}' has no extractable text")

    conversion = PdfConversion(refuse, timeout_seconds=5)
    for _ in range(2):
        with pytest.raises(ValueError, match="no extractable text"):
            async with conversion.admit() as slot:
                await slot.run(b"", "scan.pdf")
    assert not conversion._semaphore.locked() and conversion._admitted == 0


@pytest.mark.parametrize("kwargs", [
    {"concurrency": 0}, {"max_waiting": -1}, {"timeout_seconds": 0}, {"queue_wait_seconds": 0},
])
def test_limits_must_be_in_range(kwargs):
    with pytest.raises(ValueError):
        PdfConversion(lambda c, n: "", **({"timeout_seconds": 5} | kwargs))
