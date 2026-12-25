"""Random model for baseline anomaly detection."""

from aberrant._utils.backend import Backend
from aberrant._utils.rng import Rng
from aberrant.base.model import BaseModel


class RandomModel(BaseModel):
    """
    Random model that generates random anomaly scores.

    This model never learns from data and returns uniformly distributed
    random scores between 0 and 1. It serves as a random baseline for
    comparing other anomaly detection models.

    Args:
        seed: Random seed for reproducibility.
        backend: Use NumPy, require Rust or select automatically. Both
            streams use the same seed, draw order and portable state.

    Examples:
        ```python
        from aberrant.model import RandomModel

        model = RandomModel(seed=42)
        score = model.score_one({"feature1": 1.0, "feature2": 2.0})
        model.learn_one({"feature1": 1.0, "feature2": 2.0})
        assert 0.0 <= score < 1.0
        ```
    """

    def __init__(self, *, seed: int = 1, backend: Backend = "auto") -> None:
        """Initialize the random model with a specified seed."""
        super().__init__()
        self.seed = seed
        self.rng = Rng(seed, backend=backend)

    @property
    def backend(self) -> Backend:
        """The requested RNG implementation."""
        return self.rng.backend

    @property
    def active_backend(self) -> str:
        """The implementation consuming the draws."""
        return self.rng.active_backend

    def learn_one(self, x: dict[str, float]) -> None:
        """
        Update the model with a single data point.

        This method does nothing as the random model never learns.

        Args:
            x: Feature dictionary with string keys and float values.
        """
        pass

    def score_one(self, x: dict[str, float]) -> float:
        """
        Compute a random anomaly score for a single data point.

        Args:
            x: Feature dictionary with string keys and float values.

        Returns:
            Random float between 0.0 and 1.0.
        """
        return self.rng.random()
