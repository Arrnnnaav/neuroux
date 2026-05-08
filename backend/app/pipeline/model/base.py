from abc import ABC, abstractmethod
import numpy as np

# fsaverage5 has 20,484 vertices (10,242 left + 10,242 right hemisphere)
CORTICAL_VERTICES = 20484


class ModelBackend(ABC):
    """
    Abstract base for all brain encoding backends.

    Each backend accepts a file path for a single modality and returns a
    mean cortical activation map of shape (CORTICAL_VERTICES,) = (20484,).
    These vertex-level activations are then mapped to brain regions by the
    cognitive mapper.
    """

    @abstractmethod
    def load(self, weights_path: str) -> None:
        """Load model weights / initialise the backend."""

    @abstractmethod
    def predict_video(self, file_path: str) -> np.ndarray:
        """
        Predict cortical responses to a video file.

        Args:
            file_path: path to .mp4 / .avi / .mkv / .mov / .webm
        Returns:
            float32 array of shape (CORTICAL_VERTICES,) — mean across segments
        """

    @abstractmethod
    def predict_audio(self, file_path: str) -> np.ndarray:
        """
        Predict cortical responses to an audio file.

        Args:
            file_path: path to .wav / .mp3 / .flac / .ogg
        Returns:
            float32 array of shape (CORTICAL_VERTICES,)
        """

    @abstractmethod
    def predict_text(self, file_path: str) -> np.ndarray:
        """
        Predict cortical responses to a text file.

        Args:
            file_path: path to .txt file (UTF-8)
        Returns:
            float32 array of shape (CORTICAL_VERTICES,)
        """

    @property
    def is_stub(self) -> bool:
        """True if this backend is running in stub mode (synthetic predictions)."""
        return False
