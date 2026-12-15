import numpy as np
from typing import Tuple, Optional


class CoverageMonitor:
    """
    Tracks distribution of detected points.
    Uses an integer grid to track how many frames in the current buffer contribute to a specific region.
    """

    def __init__(self, image_size: Tuple[int, int], grid_cells: int = 20, gamma: float = 1.0):
        """
        Args:
            image_size: Fixed (width, height) of the images being monitored.
            grid_cells: Number of cells along the larger dimension.
            gamma: Weighting factor for radial distribution.
        """
        self._nb_grid_cells = grid_cells
        self._cells_gamma = gamma
        self._img_size = image_size

        self._grid_shape: Optional[np.ndarray] = None
        self._grid_counts: Optional[np.ndarray] = None
        self._grid_weights: Optional[np.ndarray] = None
        self._reset_grid(self._img_size)

    def __repr__(self) -> str:
        shape = f"{self._grid_shape[0]}x{self._grid_shape[1]}"
        return f"<{self.__class__.__name__} (grid={shape}, coverage={self.coverage_percentage:.1f}%)>"

    def _get_active_cells(self, points2d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Maps (N, 2) points to unique grid cell indices (rows, cols).
        """
        if len(points2d) == 0:
            return np.array([], dtype=int), np.array([], dtype=int)

        # Flatten if batch dim is present
        if points2d.ndim == 3 and points2d.shape[0] == 1:
            points2d = points2d[0]

        valid_mask = ~np.isnan(points2d).any(axis=1)
        detected_points = points2d[valid_mask]

        if len(detected_points) == 0:
            return np.array([], dtype=int), np.array([], dtype=int)

        w, h = self._img_size

        # Grid shape is (h_cells, w_cells)
        grid_h, grid_w = self._grid_shape[0], self._grid_shape[1]

        scale_x = grid_w / w
        scale_y = grid_h / h

        # Convert to integer cell coordinates
        col_indices = (detected_points[:, 0] * scale_x).astype(np.int32).clip(0, grid_w - 1)
        row_indices = (detected_points[:, 1] * scale_y).astype(np.int32).clip(0, grid_h - 1)

        flat_indices = np.ravel_multi_index((row_indices, col_indices), self._grid_shape)
        unique_flat = np.unique(flat_indices)

        rows, cols = np.unravel_index(unique_flat, self._grid_shape)

        return rows, cols

    def cells(self, points: np.ndarray) -> np.ndarray:
        """Flat indices of the grid cells these points fall in."""
        return np.ravel_multi_index(self._get_active_cells(points), self._grid_shape)

    def predict_gain(self, points: np.ndarray) -> float:
        """
        Calculates percentage of weighted area that is currently empty
        (but would be filled by these points).
        """
        rows, cols = self._get_active_cells(points)
        if len(rows) == 0:
            return 0.0

        # Cells that currently have 0 count
        empty_mask = (self._grid_counts[rows, cols] == 0)

        # Sum weights of those cells
        novel_weight = self._grid_weights[rows[empty_mask], cols[empty_mask]].sum()
        total_weight = self._grid_weights.sum()

        return float(novel_weight / total_weight) * 100.0

    def covers_alone(self, points: np.ndarray) -> bool:
        """True if these (already counted) points are the only ones in some cell."""
        rows, cols = self._get_active_cells(points)
        return bool(len(rows) and np.any(self._grid_counts[rows, cols] <= 1))

    def update(self, points: np.ndarray, remove: bool = False):
        """
        Increments or decrements the grid counts based on the points.
        """
        rows, cols = self._get_active_cells(points)
        if len(rows) == 0:
            return

        if not remove:
            self._grid_counts[rows, cols] += 1
        else:
            # Prevent going below zero
            current = self._grid_counts[rows, cols]
            self._grid_counts[rows, cols] = np.maximum(0, current - 1)

    @property
    def coverage_percentage(self) -> float:
        if self._grid_counts is None:
            return 0.0

        # Covered if count > 0
        covered_mask = self._grid_counts > 0
        current_weight = self._grid_weights[covered_mask].sum()
        total_weight = self._grid_weights.sum()

        return float(current_weight / total_weight) * 100.0

    @property
    def grid(self):
        return self._grid_counts

    def _reset_grid(self, image_size):

        w, h = image_size

        self._grid_shape = np.array(
            [self._nb_grid_cells, int(np.round((w / h) * self._nb_grid_cells))],
            dtype=np.int32
        )
        self._grid_counts = np.zeros(self._grid_shape, dtype=np.int32)

        # Precompute radial weights (center is less valuable than corners)
        grid_h, grid_w = self._grid_shape
        ys, xs = np.meshgrid(
            (np.arange(grid_h) + 0.5) / grid_h,
            (np.arange(grid_w) + 0.5) / grid_w,
            indexing='ij'
        )

        # Distance from center
        dist = np.sqrt((xs - 0.5) ** 2 + (ys - 0.5) ** 2)
        max_dist = np.sqrt(0.5 ** 2 + 0.5 ** 2)
        norm_dist = dist / max_dist

        # Simple weighting
        min_weight = 0.5
        self._grid_weights = min_weight + (1 - min_weight) * (norm_dist ** self._cells_gamma)

    def reset(self):
        if self._grid_counts is not None:
            self._grid_counts.fill(0)
