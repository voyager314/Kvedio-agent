"""Compare local portraits to sampled faces without persisting biometric features."""

from pathlib import Path

import cv2
import numpy as np

from ..config.schema import FaceConfig


class FaceMatcher:
    """Own one request's detector and reference feature, isolated from other jobs."""

    def __init__(self, config: FaceConfig, person: str):
        """Load local weights and require one clear face in the named portrait.

        Read config and the exact person key without modification. Unusable models
        or ambiguous portraits raise ValueError.
        """
        try:
            self.detector = cv2.FaceDetectorYN.create(str(config.detector), "", (320, 320), 0.9)
            self.recognizer = cv2.FaceRecognizerSF.create(str(config.recognizer), "")
            features = self._features(config.references[person], portrait=True)
            if len(features) != 1:
                raise ValueError("参考照需包含一张清晰人脸")
            self.reference = features[0]
        except cv2.error:
            raise ValueError("无法加载人脸模型或参考照") from None

    def _features(self, path: Path, *, portrait: bool) -> list[np.ndarray]:
        """Read aligned features from path, excluding low-resolution faces.

        Portrait mode rejects group pictures before filtering. Empty means
        no usable face. Input files remain untouched.
        """
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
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
        return [
            self.recognizer.feature(self.recognizer.alignCrop(image, face)).copy()
            for face in faces
            if min(face[2:4]) >= 48
        ]

    def score(self, path: Path) -> float | None:
        """Return the highest cosine similarity or None when no usable face was seen."""
        try:
            return max(
                (
                    self.recognizer.match(self.reference, feature, cv2.FaceRecognizerSF_FR_COSINE)
                    for feature in self._features(path, portrait=False)
                ),
                default=None,
            )
        except cv2.error:
            raise ValueError("人脸比对失败") from None
