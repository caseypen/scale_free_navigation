"""Scope probe for a fixed cluster. No simulator, controller or model updates."""
import numpy as np
from scale_free_nav.scale_free_mppi import _solve_rc_propess_weights as solve

cost = np.arange(8, dtype=float)
w, temperature = solve(cost, 0.4, 1e-4, 50.)
for scale, offset in [(1e-12, 0.), (1., 10.), (1e12, 0.), (1., 1e14)]:
    other, new_temperature = solve(cost * scale + offset, 0.4, 1e-4, 50.)
    diff = np.max(np.abs(w - other))
    print("scale", scale, "offset", offset, "max weight difference", diff,
          "temperature ratio", new_temperature / temperature)
    if offset < 1e14:
        assert diff < 1e-10 and np.isclose(new_temperature / temperature, scale, atol=0.)
    else:
        # Shifted integer costs are still distinct, but the implementation's
        # relative range check treats all costs in this cluster as tied.
        assert np.unique(cost + offset).size == cost.size
        assert np.allclose(other, 1. / len(cost)) and diff > .1
