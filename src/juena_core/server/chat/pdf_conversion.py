"""Admitting, queueing and running PDF-to-Markdown conversions.

A conversion is slow, CPU-bound and memory-hungry, so a process runs only a
few at a time. Requests beyond that wait in a short, bounded queue; the rest
are refused at once. Waiting happens before the upload is read, so a queued
request holds none of its file's bytes, and a stopped one never converts.

A conversion runs in a thread, and a thread cannot be killed. A request that
is stopped or times out returns at once, but its slot stays taken until the
thread really exits, so two conversions never run side by side.

Which converter runs is the application's choice; Docling's is in
``juena_core.pdf``, behind the ``pdf`` extra.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager

from juena_core.filesystem.service import MAX_TEXT_READ_BYTES
from juena_core.log import get_logger

__all__ = ["PdfConversion", "ConversionSlot", "BUSY_MESSAGE", "WAITING_LABEL"]

logger = get_logger(__name__)

BUSY_MESSAGE = "PDF conversion is busy; try again shortly."
WAITING_LABEL = "Waiting for another PDF conversion…"


class ConversionSlot:
    """One admitted request's right to convert, held until its last worker exits."""

    def __init__(self, owner: PdfConversion) -> None:
        self._owner = owner
        self._loop = asyncio.get_running_loop()
        # The request itself holds the slot, and so does every worker it started.
        self._holds = 1

    def _drop(self) -> None:
        self._holds -= 1
        if self._holds == 0:
            self._owner._semaphore.release()

    def _worker_exited(self, _: Future) -> None:
        try:
            self._loop.call_soon_threadsafe(self._drop)
        except RuntimeError:  # pragma: no cover - the loop is gone at shutdown
            pass

    async def run(self, content: bytes, filename: str) -> bytes:
        """Convert one PDF and return its Markdown as UTF-8 bytes.

        Args:
            content: The PDF's bytes.
            filename: The name the user uploaded, for messages.

        Returns:
            The Markdown, without NUL characters, encoded as UTF-8.

        Raises:
            ValueError: The converter refused the file, it took longer than the
                time limit, or its Markdown is empty or too large to read.
        """

        owner = self._owner
        future = owner._executor.submit(owner._convert, content, filename)
        self._holds += 1
        future.add_done_callback(self._worker_exited)
        result = asyncio.wrap_future(future)
        # Nobody awaits the result after a timeout or stop; retrieve it anyway.
        result.add_done_callback(lambda done: done.cancelled() or done.exception())
        try:
            markdown = await asyncio.wait_for(
                asyncio.shield(result), owner.timeout_seconds + owner.grace_seconds,
            )
        except TimeoutError:
            logger.warning("PDF conversion of %s passed its time limit; the worker keeps its slot", filename)
            raise ValueError(f"Converting '{filename}' took too long.") from None
        # The specialist's reader refuses NUL characters and files over its limit,
        # so a conversion that would produce either is cleaned or refused here.
        encoded = str(markdown).replace("\x00", "").encode("utf-8")
        if not encoded.strip():
            raise ValueError(f"'{filename}' has no extractable text.")
        if len(encoded) > MAX_TEXT_READ_BYTES:
            raise ValueError(
                f"'{filename}' converts to more than {MAX_TEXT_READ_BYTES // 1024**2} MiB of Markdown, "
                "more than the agent can read."
            )
        return encoded


class PdfConversion:
    """Run an application's PDF converter with bounded admission and waiting.

    Attributes:
        timeout_seconds: The longest one PDF's conversion is waited for; the
            converter should use it as its own limit too.
        grace_seconds: Extra time past ``timeout_seconds`` before giving up,
            for a converter that overruns its own limit while finishing.
        queue_wait_seconds: The longest a request waits for a free slot.
    """

    def __init__(
        self,
        convert: Callable[[bytes, str], str],
        *,
        timeout_seconds: float,
        concurrency: int = 1,
        max_waiting: int = 2,
        queue_wait_seconds: float | None = None,
        grace_seconds: float = 15.0,
    ) -> None:
        """Initialize the queue.

        Args:
            convert: Turns a PDF's bytes and file name into Markdown. Raises
                ``ValueError`` with a message for the user when it cannot.
            timeout_seconds: The time limit for one PDF.
            concurrency: How many conversions may run at once.
            max_waiting: How many more requests may wait; beyond that a
                request is refused at once.
            queue_wait_seconds: The longest a request waits for a free slot;
                defaults to ``timeout_seconds + grace_seconds``.
            grace_seconds: See the attribute.

        Raises:
            ValueError: A count or a time is out of range.
        """

        if concurrency < 1 or max_waiting < 0:
            raise ValueError("PDF conversion needs concurrency >= 1 and max_waiting >= 0")
        if timeout_seconds <= 0 or grace_seconds < 0 or (queue_wait_seconds is not None and queue_wait_seconds <= 0):
            raise ValueError("PDF conversion times must be positive")
        self._convert = convert
        self.timeout_seconds = timeout_seconds
        self.grace_seconds = grace_seconds
        self.queue_wait_seconds = timeout_seconds + grace_seconds if queue_wait_seconds is None else queue_wait_seconds
        self._capacity = concurrency + max_waiting
        self._admitted = 0
        self._semaphore = asyncio.Semaphore(concurrency)
        self._executor = ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="pdf-conversion")

    @asynccontextmanager
    async def admit(self, on_status: Callable[[str], None] | None = None) -> AsyncIterator[ConversionSlot]:
        """Wait for a slot, or refuse when too many requests already wait.

        Args:
            on_status: Told when the request has to wait.

        Yields:
            The request's slot, held until the block ends and every worker
            the slot started has exited.

        Raises:
            ValueError: Too many requests are admitted, or no slot freed up
                within ``queue_wait_seconds``.
        """

        if self._admitted >= self._capacity:
            raise ValueError(BUSY_MESSAGE)
        self._admitted += 1
        slot: ConversionSlot | None = None
        try:
            if self._semaphore.locked() and on_status is not None:
                on_status(WAITING_LABEL)
            try:
                await asyncio.wait_for(self._semaphore.acquire(), self.queue_wait_seconds)
            except TimeoutError:
                raise ValueError(BUSY_MESSAGE) from None
            slot = ConversionSlot(self)
            yield slot
        finally:
            self._admitted -= 1
            if slot is not None:
                slot._drop()
