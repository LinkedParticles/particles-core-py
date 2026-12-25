# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""Document-to-text conversion whose cost is bounded by the document's size.

Every extractor that turns a source's HTML into text calls
:func:`html_to_markdown`, and every parse that can run long on hostile bytes
runs through :func:`off_loop` (security review RC11). html2text writes a line's
whole quote and list prefix again on every line, so without a cap a small page
of nested quotes converts to text many times its size, each part of which is
then a paid extraction call.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from typing import Any, TypeVar

T = TypeVar("T")

#: Quote and list levels written with their own prefix. A deeper level is read
#: at this depth: its text is kept and only the extra marks are dropped.
MAX_NESTING = 8

#: The most characters of text one byte of HTML may become. A backstop: with
#: the nesting cap no known markup reaches it.
MAX_EXPANSION = 10


def html_to_markdown(html: str) -> str:
    """``html`` as Markdown text, links and images dropped.

    The output is at most :data:`MAX_EXPANSION` times the input's length.
    """
    # Deferred import: lazy-init of a parser most sources never need.
    from html2text import HTML2Text

    class _Bounded(HTML2Text):
        """html2text that writes at most ``MAX_NESTING`` levels of prefix."""

        def __init__(self) -> None:
            super().__init__()
            self.extra_quotes = 0
            self.extra_lists = 0

        def handle_tag(self, tag: str, attrs: dict[str, str | None], start: bool) -> None:
            if tag == "blockquote":
                if start and self.blockquote + len(self.list) >= MAX_NESTING:
                    self.extra_quotes += 1
                    self.p()
                    return
                if not start and self.extra_quotes:
                    self.extra_quotes -= 1
                    self.p()
                    return
                if not start and self.blockquote == 0:
                    # A stray close: html2text would count below zero.
                    return
            elif tag in ("ol", "ul"):
                if start and self.blockquote + len(self.list) >= MAX_NESTING:
                    self.extra_lists += 1
                    return
                if not start and self.extra_lists:
                    self.extra_lists -= 1
                    return
            super().handle_tag(tag, attrs, start)

    converter = _Bounded()
    converter.ignore_links = True
    converter.ignore_images = True
    converter.body_width = 0
    return converter.handle(html)[: MAX_EXPANSION * len(html)]


async def off_loop(fn: Callable[..., T], *args: Any, seconds: float | None = None) -> T:
    """Run ``fn(*args)`` on a thread of its own, so the event loop keeps serving.

    Raises :class:`TimeoutError` when ``seconds`` pass first. A thread cannot be
    stopped, so the work then runs on unread; the thread is a daemon, so it
    never holds the process open.
    """
    loop = asyncio.get_running_loop()
    done: asyncio.Future[T] = loop.create_future()

    def settle(result: T | None, error: BaseException | None) -> None:
        if done.done():
            return
        if error is not None:
            done.set_exception(error)
        else:
            done.set_result(result)  # type: ignore[arg-type]

    def run() -> None:
        result: T | None = None
        error: BaseException | None = None
        try:
            result = fn(*args)
        except BaseException as exc:  # noqa: BLE001 (handed to the awaiting caller)
            error = exc
        try:
            loop.call_soon_threadsafe(settle, result, error)
        except RuntimeError:
            return  # the loop closed while abandoned work ran on

    threading.Thread(target=run, name="particles-convert", daemon=True).start()
    async with asyncio.timeout(seconds):
        return await done
