from collections import deque

import numpy as np

from aberrant._utils.backend import Backend, reduction_block
from aberrant._utils.rng import Rng
from aberrant._utils.validation import (
    FeatureSchema,
    PreparedFeatures,
    coerce_integer_count,
)
from aberrant.base._backend import BackendSupport
from aberrant.base.model import BaseModel
from aberrant.base.readiness import Readiness


class AdaptiveOneClassSVM(BackendSupport, BaseModel):
    """
    Experimental incremental one-class kernel model with adaptive gamma.

    This is a custom budgeted support-vector heuristic, not an implementation
    of a published incremental One-Class SVM optimizer. Support vectors and the
    recent-data buffer are stored in raw feature coordinates. Kernel values are
    computed after applying the current running standardization to both
    operands, so all comparisons use one consistent coordinate system.

    Args:
        nu: Heuristic support-vector weight scale in ``(0, 1]``. It controls
            the initial weight and caps weights added for negative margins; it
            does not carry a solver-backed One-Class SVM ``nu`` guarantee.
        initial_gamma: Initial positive RBF-kernel coefficient.
        gamma_bounds: Positive inclusive lower and upper bounds for adaptive
            gamma. The interval must contain ``initial_gamma``.
        adaptation_rate: Interpolation fraction in ``(0, 1]`` toward the
            median-distance gamma estimate at each adaptation step.
        buffer_size: Maximum recent raw samples used to estimate gamma.
        sv_budget: Maximum retained support vectors.
        tolerance: Non-negative margin tolerance used for support-vector
            insertion.
        seed: Seed for the model-local subsampling generator used by gamma
            estimation.
        backend: Select Python, require Rust, or use Rust when installed (auto).
    """

    def __init__(
        self,
        *,
        nu: float = 0.1,
        initial_gamma: float = 1.0,
        gamma_bounds: tuple[float, float] = (0.001, 100.0),
        adaptation_rate: float = 0.1,
        buffer_size: int = 200,
        sv_budget: int = 100,
        tolerance: float = 1e-6,
        seed: int | None = None,
        backend: Backend = "auto",
    ) -> None:
        if not (0.0 < nu <= 1.0):
            raise ValueError("nu must be in (0, 1]")
        if initial_gamma <= 0.0:
            raise ValueError("initial_gamma must be positive")
        if (
            gamma_bounds[0] <= 0.0
            or gamma_bounds[0] > gamma_bounds[1]
            or not gamma_bounds[0] <= initial_gamma <= gamma_bounds[1]
        ):
            raise ValueError(
                "gamma_bounds must be positive, ordered, and contain initial_gamma"
            )
        if not (0.0 < adaptation_rate <= 1.0):
            raise ValueError("adaptation_rate must be in (0, 1]")
        buffer_size = coerce_integer_count(buffer_size, label="buffer_size")
        sv_budget = coerce_integer_count(sv_budget, label="sv_budget")
        if tolerance < 0.0:
            raise ValueError("tolerance must be non-negative")

        self.nu = nu
        self.initial_gamma = initial_gamma
        self.gamma_bounds = gamma_bounds
        self.seed = seed
        self._init_backend(backend)
        self.gamma = float(initial_gamma)
        self.gamma_min, self.gamma_max = gamma_bounds
        self.adaptation_rate = adaptation_rate
        self.buffer_size = buffer_size
        self.sv_budget = sv_budget
        self.tolerance = tolerance

        # Support vectors deliberately remain in raw coordinates.
        self.support_vectors: list[np.ndarray] = []
        self.alpha: list[float] = []
        self.birth_sample: list[int] = []
        self.rho: float = 0.0
        self.K_sv: np.ndarray | None = None
        # The support vectors as rows, restacked only when they change.
        self._support_matrix = np.empty((0, 0), dtype=np.float64)

        self.data_buffer: deque[np.ndarray] = deque(maxlen=self.buffer_size)
        self.n_samples: int = 0

        self._schema = FeatureSchema()
        self.feature_stats: dict[str, tuple[float, float]] = {}
        self._feature_mean: np.ndarray | None = None
        self._feature_m2: np.ndarray | None = None
        self._stats_count = 0

        self.rng = Rng(seed, backend=backend)

    def _prepare_raw_features(self, x: dict[str, float]) -> PreparedFeatures:
        """Validate and vectorize a raw feature dictionary without committing it."""
        prepared = self._schema.preview(x)
        if not self._schema.is_established:
            n_features = len(prepared.names)
            self._feature_mean = np.zeros(n_features, dtype=np.float64)
            self._feature_m2 = np.zeros(n_features, dtype=np.float64)
            self.feature_stats = dict.fromkeys(prepared.names, (0.0, 1.0))
        return prepared

    def _update_feature_stats(
        self,
        x: np.ndarray,
        names: tuple[str, ...],
    ) -> np.ndarray:
        """Update population mean/variance and return the new standard deviations."""
        if self._feature_mean is None or self._feature_m2 is None:
            raise RuntimeError("Feature statistics are not initialized")

        self._stats_count += 1
        count = self._stats_count
        if self._rust is not None:
            std = np.empty_like(self._feature_m2)
            self._rust.svm_update(x, self._feature_mean, self._feature_m2, count, std)
        else:
            delta = x - self._feature_mean
            self._feature_mean += delta / count
            delta2 = x - self._feature_mean
            self._feature_m2 += delta * delta2

            std = self._feature_std()
        self.feature_stats = {
            feature: (float(self._feature_mean[index]), float(std[index]))
            for index, feature in enumerate(names)
        }
        return std

    def _feature_std(self) -> np.ndarray:
        """Return population standard deviations with stable zero-variance scale."""
        if self._feature_m2 is None:
            raise RuntimeError("Feature statistics are not initialized")
        if self._rust is not None:
            result = np.empty_like(self._feature_m2)
            self._rust.svm_scales(self._feature_m2, self._stats_count, result)
            return result
        if self._stats_count <= 1:
            return np.ones_like(self._feature_m2)

        variance = np.maximum(self._feature_m2 / self._stats_count, 0.0)
        std = np.sqrt(variance)
        return np.where(std > 0.0, std, 1.0)

    def _standardize(self, x: np.ndarray, std: np.ndarray) -> np.ndarray:
        """Standardize raw vectors, one per row, with the current statistics."""
        if self._feature_mean is None:
            raise RuntimeError("Feature statistics are not initialized")
        return np.asarray((x - self._feature_mean) / std, dtype=np.float64)

    def _compute_kernel_row(self, x: np.ndarray, std: np.ndarray) -> np.ndarray:
        """Compute kernel values between a raw query and all raw support vectors."""
        if self._rust is not None:
            differences = np.empty_like(self._support_matrix)
            self._rust.svm_differences(
                self._support_matrix, x, self._feature_mean, std, differences
            )
        else:
            differences = self._standardize(x, std) - self._standardize(
                self._support_matrix, std
            )
        # vecdot takes the same dot product of every row as np.dot of each.
        distances: np.ndarray = np.vecdot(differences, differences)
        kernel_values: np.ndarray = np.exp(-self.gamma * distances)
        return kernel_values

    def _update_kernel_matrix(self, std: np.ndarray) -> None:
        """Recompute the support-vector kernel matrix in current coordinates."""
        n_sv = len(self.support_vectors)
        if n_sv == 0:
            self.K_sv = None
            return

        if self._rust is not None:
            standardized = np.empty_like(self._support_matrix)
            squared_norms = np.empty(n_sv, dtype=np.float64)
            self._rust.svm_support(
                self._support_matrix,
                self._feature_mean,
                std,
                standardized,
                squared_norms,
                reduction_block(),
            )
            # Preserve NumPy's matrix product and exponential, including
            # rounding before the product. A changed margin can change the budget.
            products = 2.0 * standardized @ standardized.T
            self._rust.svm_exponents(products, squared_norms, self.gamma)
            self.K_sv = np.exp(products)
            return

        standardized = self._standardize(self._support_matrix, std)
        squared_norms = np.sum(standardized * standardized, axis=1)
        distances = (
            squared_norms[:, None]
            + squared_norms[None, :]
            - 2.0 * standardized @ standardized.T
        )
        np.maximum(distances, 0.0, out=distances)
        self.K_sv = np.exp(-self.gamma * distances)

    def _update_rho(self) -> None:
        """Recalculate rho as the median support-vector decision value."""
        if not self.support_vectors or self.K_sv is None:
            self.rho = 0.0
            return

        decision_values = self.K_sv @ np.asarray(self.alpha, dtype=np.float64)
        self.rho = (
            float(np.median(decision_values))
            if self._rust is None
            else self._rust.svm_rho(decision_values)
        )

    def _estimate_optimal_gamma(self, std: np.ndarray) -> float:
        """Estimate gamma from pairwise distances in the recent raw-data buffer."""
        buffer_len = len(self.data_buffer)
        if buffer_len < 10:
            return self.gamma

        n_samples = min(50, buffer_len)
        indices = self.rng.choice(buffer_len, size=n_samples, replace=False)
        if self._rust is not None:
            # At least ten samples. The last nine rows contribute 8 + ... + 0 pairs.
            raw = np.array([self.data_buffer[int(i)] for i in indices])
            differences = np.empty((9 * n_samples - 45, raw.shape[1]), dtype=np.float64)
            self._rust.svm_pairs(raw, self._feature_mean, std, differences)
        else:
            sampled_data = self._standardize(
                np.array([self.data_buffer[int(i)] for i in indices]), std
            )

            # Each sample pairs with the next nine, in row-major order. The norm of
            # each difference is the square root of its dot product with itself,
            # as np.linalg.norm computes it for a vector.
            first, second = np.triu_indices(n_samples, k=1)
            near = second - first < 10
            differences = sampled_data[first[near]] - sampled_data[second[near]]
        distances = np.sqrt(np.vecdot(differences, differences))
        distances = distances[distances > 1e-10]

        if distances.size == 0:
            return self.gamma

        median_distance = float(np.median(distances))
        optimal_gamma = 1.0 / (2.0 * median_distance**2)
        return float(np.clip(optimal_gamma, self.gamma_min, self.gamma_max))

    def _adapt_gamma(self, std: np.ndarray) -> bool:
        """Adapt gamma every 20 learned samples; the caller refreshes the kernel."""
        if self.n_samples % 20 != 0:
            return False

        target_gamma = self._estimate_optimal_gamma(std)
        gamma_diff = target_gamma - self.gamma
        if abs(gamma_diff) <= 0.01 * self.gamma:
            return False

        self.gamma += self.adaptation_rate * gamma_diff
        self.gamma = float(np.clip(self.gamma, self.gamma_min, self.gamma_max))
        return True

    def _manage_support_vectors(
        self,
        x: np.ndarray,
        alpha_new: float,
        std: np.ndarray,
        *,
        refresh: bool = True,
    ) -> None:
        """Add a raw support vector and enforce the configured budget."""
        self.support_vectors.append(x.copy())
        self.alpha.append(float(alpha_new))
        self.birth_sample.append(self.n_samples)

        if len(self.support_vectors) > self.sv_budget:
            if self._rust is not None:
                ages = [self.n_samples - birth for birth in self.birth_sample]
                remove_index = self._rust.svm_eviction(self.alpha, ages)
            else:
                max_alpha = max(self.alpha)
                max_age = self.n_samples - min(self.birth_sample)
                scores = []
                for alpha_value, birth in zip(
                    self.alpha, self.birth_sample, strict=True
                ):
                    age = self.n_samples - birth
                    normalized_alpha = alpha_value / (max_alpha + 1e-8)
                    normalized_age = age / (max_age + 1e-8)
                    scores.append(0.4 * (1.0 - normalized_alpha) + 0.6 * normalized_age)

                remove_index = int(np.argmax(scores))
            del self.support_vectors[remove_index]
            del self.alpha[remove_index]
            del self.birth_sample[remove_index]

        self._support_matrix = np.array(self.support_vectors)
        if refresh:
            self._update_kernel_matrix(std)
            self._update_rho()

    def _decision_function(self, x: np.ndarray, std: np.ndarray) -> float:
        """Compute the decision value for a raw feature vector."""
        if not self.support_vectors:
            return -self.rho

        kernel_values = self._compute_kernel_row(x, std)
        return float(np.dot(self.alpha, kernel_values) - self.rho)

    @property
    def readiness(self) -> Readiness:
        """Ready once the first event is a support vector."""
        return Readiness(bool(self.support_vectors), self.n_samples, 1)

    def learn_one(self, x: dict[str, float]) -> None:
        """Incrementally learn from one sample."""
        prepared = self._prepare_raw_features(x)
        raw_vector = prepared.values
        std = self._update_feature_stats(raw_vector, prepared.names)
        self.n_samples += 1
        self.data_buffer.append(raw_vector.copy())

        # Running normalization changed, so existing kernel values and rho must
        # be expressed in the new common coordinate system before comparison.
        if self.support_vectors:
            self._update_kernel_matrix(std)
            self._update_rho()

        if not self.support_vectors:
            self._manage_support_vectors(raw_vector, 1.0 / (self.nu * 10.0), std)
            self._schema.commit(prepared)
            return

        needs_refresh = False
        decision_value = self._decision_function(raw_vector, std)
        if decision_value < -self.tolerance:
            alpha_new = min(-decision_value, 1.0 / self.nu)
            self._manage_support_vectors(raw_vector, alpha_new, std, refresh=False)
            needs_refresh = True

        if self._adapt_gamma(std):
            needs_refresh = True

        if needs_refresh:
            self._update_kernel_matrix(std)
            self._update_rho()
        self._schema.commit(prepared)

    def score_one(self, x: dict[str, float]) -> float:
        """Compute anomaly score (higher means more anomalous)."""
        prepared = self._schema.preview(x)
        if not self.support_vectors:
            return 0.0

        return -self._decision_function(prepared.values, self._feature_std())
