"""Extract normalized local face features and compare trusted portraits."""

from pathlib import Path

import cv2
import numpy as np

from ..config.schema import FaceConfig


class FaceEncoder:
    """Keep mutable detector state isolated to one job."""

    def __init__(self, config: FaceConfig):
        """Load local weights for the supplied immutable configuration.

        Unusable models raise ValueError.
        """
        try:
            self.detector = cv2.FaceDetectorYN.create(str(config.detector), "", (320, 320), 0.9)
            self.recognizer = cv2.FaceRecognizerSF.create(str(config.recognizer), "")
        except cv2.error:
            raise ValueError("无法加载人脸模型或参考照") from None

    def features(self, image: np.ndarray, *, portrait: bool = False) -> list[np.ndarray]:
        """Read aligned features from a BGR image, excluding low-resolution faces.

        Portrait mode rejects group pictures before filtering. Empty means
        no usable face. Input files remain untouched.
        """
        if image is None:
            raise ValueError("无法解码人脸图片")
        height, width = image.shape[:2]
        if max(height, width) > 1600:
            scale = 1600 / max(height, width)
            image = cv2.resize(image, None, fx=scale, fy=scale)
        self.detector.setInputSize((image.shape[1], image.shape[0]))
        _, faces = self.detector.detect(image)
        if faces is None or (portrait and len(faces) != 1):
            return []
        result = []
        for face in faces:
            if min(face[2:4]) < 48:
                continue
            vector = self.recognizer.feature(self.recognizer.alignCrop(image, face)).flatten()
            norm = np.linalg.norm(vector)
            if norm > 0 and np.isfinite(norm):
                result.append(vector / norm)
        return result


class FaceMatcher(FaceEncoder):
    """Compare against trusted portraits of exactly one configured person."""

    def __init__(self, config: FaceConfig, person: str):
        """Read the exact name in config and reject ambiguous or empty portrait sets."""
        super().__init__(config)
        paths = config.references[person]
        references = []
        try:
            for path in [paths] if isinstance(paths, Path) else paths:
                features = self.features(
                    cv2.imdecode(
                        np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR
                    ),
                    portrait=True,
                )
                if len(features) != 1:
                    raise ValueError("参考照需包含一张清晰人脸")
                references.append(features[0])
            self.references = np.stack(references)
        except cv2.error:
            raise ValueError("参考照解析失败") from None

    def score(self, path: Path) -> float | None:
        """Return the best cosine similarity or None without a usable face."""
        try:
            image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            return max(
                (float((self.references @ feature).max()) for feature in self.features(image)),
                default=None,
            )
        except cv2.error:
            raise ValueError("人脸比对失败") from None
