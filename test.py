from hydrodynamics import blake_stokeslet
import numpy as np

source = np.array([250.0, 250.0, 0.1])

for x in [240.0, 245.0, 250.0, 255.0, 260.0]:
    point = np.array([x, 250.0, 0.0])
    u = blake_stokeslet(point, source)

    print(f"x={x}: u={u}, norm={np.linalg.norm(u):.3e}")

    assert np.allclose(u, 0.0, atol=1e-8)