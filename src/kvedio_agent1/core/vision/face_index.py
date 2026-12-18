"""Maintain encrypted, resumable face observations independent of known names."""

import hashlib
import sys
from collections.abc import Callable, Iterator
from fractions import Fraction
from math import floor

import av
import cv2
import numpy as np

from ..config.schema import FaceConfig
from ..domain import VideoRecord
from ..media import identify
from ..media.probe import TIMELINE_VERSION, playback_origin
from ..storage import Storage
from .faces import FaceEncoder, FaceMatcher

if sys.platform == "win32":
    import pywintypes
    import win32crypt

# Relative millisecond timestamps remain exact in float32 over each block.
BLOCK_MS = 60000
FEATURE_SIZE = 128


class FaceIndex:
    """Index anonymous samples under the Windows user's key and verify hits locally."""

    def __init__(self, store: Storage, config: FaceConfig):
        """Bind the store and read-only opt-in settings. Never accept plaintext fallback."""
        if not config.persist_index or sys.platform != "win32":
            raise ValueError("请在 Windows 上启用 faces.persist_index")
        self.store = store
        self.config = config

    def signature(self) -> str:
        """Hash model contents and extraction settings independently of the reference set."""
        digest = hashlib.sha256(
            f"sface-v1:{TIMELINE_VERSION}:{self.config.sample_ms}:{cv2.__version__}".encode()
        )
        for path in (self.config.detector, self.config.recognizer):
            with path.open("rb") as handle:
                digest.update(hashlib.file_digest(handle, "sha256").digest())
        return digest.hexdigest()

    def _samples(
        self, video: VideoRecord, start: int, end: int, check: Callable[[], None]
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Read playback frames within [start,end) ms without materializing the video.

        Check interrupts decoding. Yield actual timestamps and BGR arrays, one
        per sampling interval at most, skipping empty intervals on sparse tracks.
        """
        with av.open(str(video.path)) as container:
            stream = container.streams.video[0]
            origin = playback_origin(container)
            unit = Fraction(stream.time_base)
            if start:
                container.seek(floor((origin + Fraction(start, 1000)) / unit), stream=stream)
            target = start
            for frame in container.decode(stream):
                check()
                if frame.pts is None:
                    continue
                stamp = floor((frame.pts * unit - origin) * 1000)
                if stamp >= end:
                    break
                if stamp >= target:
                    yield stamp, frame.to_ndarray(format="bgr24")
                    target = (
                        start
                        + ((stamp - start) // self.config.sample_ms + 1) * self.config.sample_ms
                    )

    def build(
        self, video: VideoRecord, report: Callable[[float, str], None], check: Callable[[], None]
    ) -> int:
        """Commit missing minutes of one immutable recording and return blocks added.

        Report receives progress in [0,1] and a description. Check raises on cancellation.
        A canceled or failed block remains absent until its next successful run.
        """
        check()
        if not video.media or not video.media.video_codec:
            return 0
        if identify(video.path).fingerprint != video.fingerprint:
            raise ValueError("源文件已变更，请重新引用")
        key = self.signature() + video.fingerprint
        done = self.store.face_offsets(video.id, key)
        duration = video.media.duration_ms
        encoder = None
        added = 0
        for start in range(0, duration, BLOCK_MS):
            check()
            end = min(start + BLOCK_MS, duration)
            if start in done:
                payload = self.store.face_block(video.id, key, start)
                if payload:
                    try:
                        self._decode(payload, key, start)
                    except ValueError:
                        pass
                    else:
                        continue
            encoder = encoder or FaceEncoder(self.config)
            rows = []
            for stamp, image in self._samples(video, start, end, check):
                for vector in encoder.features(image):
                    if vector.size != FEATURE_SIZE:
                        raise ValueError("人脸模型特征维度不兼容")
                    rows.append(np.r_[stamp - start, vector])
                if (stamp - start) % 10000 < self.config.sample_ms:
                    report(stamp / duration, "本地提取人脸特征")
            check()
            if identify(video.path).fingerprint != video.fingerprint:
                raise ValueError("源文件已变更，请重新引用")
            raw = np.asarray(rows, dtype="<f4").tobytes()
            entropy = f"{key}:{start}".encode()
            payload = win32crypt.CryptProtectData(b"F" + raw, None, entropy, None, None, 1)
            self.store.save_face_block(video.id, key, start, payload)
            added += 1
            report(end / duration, "人脸索引已保存")
        report(1.0, "人脸索引完成")
        return added

    @staticmethod
    def _decode(payload: bytes, key: str, start: int) -> np.ndarray:
        """Authenticate ciphertext using the extraction key and block offset in ms.

        Return a read-only matrix of relative times and features. Invalid or foreign
        blocks raise ValueError so explicit backfill can repair them.
        """
        try:
            raw = win32crypt.CryptUnprotectData(payload, f"{key}:{start}".encode(), None, None, 1)[
                1
            ]
        except pywintypes.error:
            raise ValueError("无法解密人脸索引") from None
        if not raw.startswith(b"F"):
            raise ValueError("索引格式错误")
        return np.frombuffer(raw[1:], dtype="<f4").reshape(-1, FEATURE_SIZE + 1)

    def matches(
        self, video: VideoRecord, signature: str, matcher: FaceMatcher, check: Callable[[], None]
    ) -> tuple[list[tuple[int, float]], bool]:
        """Return rechecked timestamps in ms and cosine scores plus coverage completeness.

        Read video, model signature and portrait matcher. Check cancels between
        blocks and frames. A missing block reduces coverage without hiding usable hits.
        """
        if not video.media or not video.media.video_codec:
            return [], False
        key = signature + video.fingerprint
        stat = video.path.stat()
        if stat.st_size != video.size_bytes or stat.st_mtime_ns != video.mtime_ns:
            raise ValueError("源文件已变更")
        complete = True
        hits = []
        for start in range(0, video.media.duration_ms, BLOCK_MS):
            check()
            payload = self.store.face_block(video.id, key, start)
            if payload is None:
                complete = False
                continue
            rows = self._decode(payload, key, start)
            scores = (rows[:, 1:] @ matcher.references.T).max(axis=1)
            stamps = sorted({start + int(t) for t in rows[scores >= self.config.threshold, 0]})
            if stamps:
                if not hits and identify(video.path).fingerprint != video.fingerprint:
                    raise ValueError("源文件已变更")
                pending = set(stamps)
                for actual, image in self._samples(video, start, stamps[-1] + 1, check):
                    if actual not in pending:
                        continue
                    score = max(
                        (float((matcher.references @ f).max()) for f in matcher.features(image)),
                        default=-1,
                    )
                    if score >= self.config.threshold:
                        hits.append((actual, score))
                        pending.remove(actual)
                if pending:
                    complete = False
        if hits and identify(video.path).fingerprint != video.fingerprint:
            raise ValueError("源文件已变更")
        return hits, complete
