"""Unit tests for the ``initial_guess`` path of ``BoundIVIMModel``."""

from __future__ import annotations

import numpy as np


class TestInitialGuessThreading:
    """Without ``initial_guess``, the fit keeps the data-driven guess."""

    def test_no_override_preserves_data_driven_guess(self) -> None:
        from osipy.ivim.models import IVIMBiexponentialModel
        from osipy.ivim.models.binding import BoundIVIMModel

        b = np.array([0, 10, 50, 100, 200, 400, 800], dtype=float)
        obs = np.ones((len(b), 3)) * 0.5

        model = IVIMBiexponentialModel()
        g0 = BoundIVIMModel(model, b, b_threshold=200.0).get_initial_guess_batch(
            obs, np
        )
        g1 = BoundIVIMModel(
            model, b, b_threshold=200.0, initial_guess={"D": 2.5e-3}
        ).get_initial_guess_batch(obs, np)
        free = BoundIVIMModel(model, b, b_threshold=200.0).parameters
        # Only D changed; S0 and f keep the data-driven values.
        assert np.allclose(g0[free.index("S0"), :], g1[free.index("S0"), :])
        assert np.allclose(g0[free.index("f"), :], g1[free.index("f"), :])
