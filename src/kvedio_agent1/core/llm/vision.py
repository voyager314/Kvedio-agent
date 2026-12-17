"""Turning timestamped pictures into words with a vision-capable chat endpoint.

The image travels inline as a data URI: a local file has no URL the provider could
fetch, and uploading it separately would need a second endpoint and a second key.
"""

from __future__ import annotations

import base64
import time
from collections.abc import Callable
from pathlib import Path

import httpx

from ..domain import Usage, UsageKind, format_moment
from . import retry
from .reply import Reply, parse_reply


class Vision:
    """One vision endpoint, addressed by the complete URL the user configured."""

    def __init__(
        self,
        *,
        url: str,
        api_key: str,
        model: str,
        timeout: float,
        attempts: int = 3,
        sleep: Callable[[float], None] = time.sleep,
        transport: httpx.BaseTransport | None = None,
        usage: Callable[[Usage], None] | None = None,
    ) -> None:
        self._url = url
        self._api_key = api_key
        self._model = model
        self._timeout = timeout
        self._attempts = max(1, attempts)
        self._sleep = sleep
        self._transport = transport
        self._usage = usage

    def __repr__(self) -> str:
        return f"Vision(url={self._url!r}, model={self._model!r})"

    @property
    def model(self) -> str:
        """The model name, part of every key a scene description is stored under."""
        return self._model

    def describe(self, frames: list[tuple[int, Path]], prompt: str) -> str:
        """Describe a scene in one request with each time beside its image.

        frames is a nonempty chronological list of nonnegative playback
        milliseconds and JPEG paths. prompt supplies the observation rules.
        Neither input is changed. Return normalized text or raise on failure.
        """
        if not frames:
            raise ValueError("A scene needs at least one frame")
        content: list[dict[str, object]] = [{"type": "text", "text": prompt}]
        for stamp, path in frames:
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            label = f"[{format_moment(stamp)}.{stamp % 1000:03d}]"
            content.append({"type": "text", "text": label})
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
                }
            )
        response = retry.send(
            lambda: self._post(content),
            attempts=self._attempts,
            sleep=self._sleep,
        )
        reply: Reply = parse_reply(response)
        if self._usage is not None:
            self._usage(
                Usage(
                    kind=UsageKind.VISION,
                    model=reply.model or self._model,
                    prompt_tokens=reply.prompt_tokens,
                    completion_tokens=reply.completion_tokens,
                )
            )
        return " ".join(reply.text.split())

    def _post(self, content: list[dict[str, object]]) -> httpx.Response:
        with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
            return client.post(
                self._url,
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={
                    "model": self._model,
                    "temperature": 0.2,
                    "messages": [{"role": "user", "content": content}],
                },
            )
