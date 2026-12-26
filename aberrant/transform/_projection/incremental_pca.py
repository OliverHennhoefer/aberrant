"""Incremental Principal Component Analysis transformer."""

from collections.abc import Iterator
from contextlib import contextmanager
from copy import copy
from typing import cast

import numpy as np

from aberrant._utils.backend import Backend
from aberrant._utils.validation import coerce_feature_values, coerce_integer_count
from aberrant.base._backend import BackendSupport
from aberrant.base.readiness import Readiness
from aberrant.base.transformer import BaseTransformer
from aberrant.transform._projection._schema import ProjectionSchema


class IncrementalPCA(BackendSupport, BaseTransformer):
    """
    Incremental Principal Component Analysis for online dimensionality reduction.

    Implements an uncentered online PCA algorithm that can process data points one
    at a time, maintaining principal components without storing all historical data.
    Inputs are projected around the origin; center or standardize them upstream when
    conventional mean-centered PCA semantics are required.

    Args:
        backend: Select Python, require Rust, or use Rust when installed (auto).
        n_components: Number of principal components to keep.
        warm_up: Initial number of samples for warm-up phase. Must be at least
            ``n_components`` to establish every output component.
        features: Feature names. If None, inferred from first sample.
        tol: Finite, non-negative tolerance for considering residual significance.
        forgetting_factor: Weight for new values (0 < f < 1). If None, uses 1/t.

    Examples:
        ```python
        from aberrant.transform import IncrementalPCA

        pca = IncrementalPCA(n_components=2)
        pca.learn_one({"x": 1.0, "y": 2.0, "z": 3.0})
        transformed = pca.transform_one({"x": 1.5, "y": 2.5, "z": 3.5})
        ```
    """

    def __init__(
        self,
        *,
        n_components: int,
        warm_up: int = 50,
        features: list[str] | None = None,
        tol: float = 1e-7,
        forgetting_factor: float | None = None,
        backend: Backend = "auto",
    ) -> None:
        """
        Initialize the IncrementalPCA transformer.

        Args:
            n_components (int): Number of principal components to keep.
            warm_up (int): Initial number of samples for warm-up phase before switching to online mode. Default is 50.
            features (Optional[list[str]]): List of feature names. If None, they will be inferred from the first sample. Default is None.
            tol (float): Tolerance for considering whether a new data point contributes significantly to the subspace. Default is 1e-7.
            forgetting_factor (Optional[float]): If None (default) it is a stationary process. Larger f will give new values more weight. Must be in the interval ]0, 1[.

        Implements an online PCA algorithm based on the incremental SVD approach from:
        - Brand, M. (2002). "Incremental Singular Value Decomposition of Uncertain Data with Missing Values"
        - Arora, R., Cotter, A., Livescu, K., & Srebro, N. (2012). "Stochastic optimization for PCA and PLS"

        The implementation follows the 'incRpca' function from the R package 'onlinePCA: Online Principal Component Analysis'
        and uses the mathematical framework described in:
        - Cardot, H. & Degras, D. (2015). "Online Principal Component Analysis in High Dimension: Which Algorithm to Choose?"

        Algorithm Steps:
        1. Initialization phase: Collect warm_up samples and perform uncentered PCA
        2. Online phase: For each new sample x_t at time t:
           - Apply forgetting factor: λ ← (1-f)λ where f = 1/t
           - Scale new sample: x ← √f * x_t
           - Project onto current subspace: x̂ = U^T x
           - Compute residual: r = x - U x̂
           - If ||r|| > tol, expand subspace with normalized residual
           - Update eigendecomposition of diag(λ) + x̂x̂^T
           - Keep top n_components eigenvalues/vectors
        """
        super().__init__()

        n_components = coerce_integer_count(n_components, label="n_components")
        warm_up = coerce_integer_count(warm_up, label="warm_up")
        if warm_up < n_components:
            raise ValueError("warm_up must be at least n_components")
        if not np.isfinite(tol) or tol < 0:
            raise ValueError("tol must be non-negative and finite")
        if forgetting_factor is not None and not (0 < forgetting_factor < 1):
            raise ValueError("forgetting_factor must be 0 < forgetting_factor < 1")

        self.n_components: int = n_components
        self.warm_up: int = warm_up
        self.features = None if features is None else list(features)
        self._schema = ProjectionSchema(n_components, features)
        self.tol: float = tol
        self.forgetting_factor = forgetting_factor
        self._init_backend(backend)

        # State variables
        self.window: list[np.ndarray] = []  # Store data points during initialization
        self.n0_reached: bool = False  # Flag for switching to online mode
        self.n_samples_seen: int = 0  # Total number of samples processed

        # PCA components (eigenvalues and eigenvectors)
        self.values: np.ndarray = np.array([])  # Eigenvalues (variances)
        self.vectors: np.ndarray = np.array([])  # Eigenvectors (loadings)

    @property
    def readiness(self) -> Readiness:
        return Readiness(self.n0_reached, self.n_samples_seen, self.warm_up)

    @property
    def feature_names(self) -> list[str] | None:
        """Established feature names in projection order."""
        return self._schema.feature_names

    @property
    def n_features(self) -> int:
        """Number of established input features."""
        return 0 if self._schema.names is None else len(self._schema.names)

    @contextmanager
    def learning_transaction(self, x: dict[str, float]) -> Iterator[None]:
        """Restore PCA state if a pipeline update fails; arrays are replaced, not edited."""
        previous = (
            copy(self._schema),
            self.window,
            self.n0_reached,
            self.n_samples_seen,
            self.values,
            self.vectors,
        )
        try:
            yield
        except BaseException:
            (
                self._schema,
                self.window,
                self.n0_reached,
                self.n_samples_seen,
                self.values,
                self.vectors,
            ) = previous
            raise

    def _update_online_pca(self, data_vector: np.ndarray) -> None:
        """
        Update PCA components using online algorithm.

        Args:
            data_vector: New data point as numpy array.
        """
        # Compute forgetting factor
        f = (
            1.0 / self.n_samples_seen
            if self.forgetting_factor is None
            else self.forgetting_factor
        )

        # Scale new data point and projection onto current subspace
        x_scaled = np.sqrt(f) * data_vector
        xhat = self.vectors.T @ x_scaled

        # Compute residual and check if subspace expansion is needed
        residual = x_scaled - self.vectors @ xhat
        norm_residual = float(np.linalg.norm(residual))

        vectors = self.vectors
        expand = norm_residual > 0.0 and norm_residual >= self.tol
        if expand:
            vectors = np.column_stack((vectors, residual / norm_residual))

        if self._rust is not None:
            width = self.n_components + int(expand)
            matrix_to_decompose = np.empty((width, width), dtype=np.float64)
            self._rust.pca_matrix(
                self.values,
                xhat,
                1 - f,
                norm_residual if expand else None,
                matrix_to_decompose,
            )
        else:
            lambda_updated = (1 - f) * self.values
            if expand:
                lambda_updated = np.append(lambda_updated, 0.0)
                xhat = np.append(xhat, norm_residual)
            matrix_to_decompose = np.diag(lambda_updated) + np.outer(xhat, xhat)
        # This update is real symmetric. The Hermitian solver preserves a real,
        # orthogonal basis even for repeated or nearly repeated eigenvalues.
        eigenvalues, eigenvectors = np.linalg.eigh(matrix_to_decompose)

        # eigh returns eigenvalues in ascending order; slice top n_components descending.
        eigenvalues = eigenvalues[::-1][: self.n_components]
        eigenvectors = eigenvectors[:, ::-1][:, : self.n_components]

        # Publish both arrays only after the entire decomposition succeeds.
        self.values, self.vectors = eigenvalues, vectors @ eigenvectors

    def _initialize_pca(self, data_vector: np.ndarray) -> None:
        """
        Handle initialization phase by collecting data until warm_up samples.

        Args:
            data_vector: New data point to add to initialization window.
        """
        window = [*self.window, data_vector]
        if len(window) >= self.warm_up:
            # Perform initial full PCA and switch to online mode
            initial_data = np.array(window)
            _, s, vt = np.linalg.svd(initial_data, full_matrices=False)
            s = s / np.sqrt(max(1, initial_data.shape[0] - 1))

            # Store vectors as (n_features, n_components) to match online phase
            rotation = vt.T  # Transpose to get (n_features, n_components)
            self.values = s[: self.n_components] ** 2
            self.vectors = rotation[:, : self.n_components]
            self.n0_reached = True
            self.window = []
        else:
            self.window = window

    def learn_one(self, x: dict[str, float]) -> None:
        """
        Update PCA components incrementally using a single sample.

        Args:
            x (Dict[str, float]): A dictionary with feature names as keys and values as the data point dimensions.

        Raises:
            ValueError: If `n_components` is greater than the number of features in `x`.
        """
        prepared = self._schema.prepare(x, self._rust)
        data_vector = prepared.values

        if self.n0_reached:
            self._update_online_pca(data_vector)
        else:
            self._initialize_pca(data_vector)

        self.n_samples_seen += 1
        self._schema.commit(prepared)

    def transform_one(self, x: dict[str, float]) -> dict[str, float]:
        """
        Transform a single data point using the learned PCA components.

        Args:
            x (Dict[str, float]): A dictionary with feature names as keys and values as the data point dimensions.

        Returns:
            Transformed data point as dictionary with component names as keys.
        """

        data_vector = None
        if self._schema.is_established:
            data_vector = self._schema.prepare(x, self._rust).values
        else:
            coerce_feature_values(x)
        if self.n0_reached:
            if data_vector is None:
                raise RuntimeError(
                    "Cannot transform before learning. Call learn_one() first or pass features."
                )

            transformed_x = self.vectors.T @ data_vector
            if self._rust is not None:
                return cast(
                    dict[str, float], self._rust.projection_result(transformed_x)
                )
            return {f"component_{i}": float(val) for i, val in enumerate(transformed_x)}
        else:
            # Return zeros during initialization phase
            return {f"component_{i}": 0.0 for i in range(self.n_components)}
