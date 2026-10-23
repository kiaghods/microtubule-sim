import numpy as np
import numpy.typing as npt
from scipy.stats import norm
from math import sqrt

# inspired by SciPy Cookbook : https://scipy-cookbook.readthedocs.io/items/BrownianMotion.html
def brownian(
    x0: float | npt.NDArray[np.float64],
    n: int,
    dt: float, 
    delta: float,
    out: npt.NDArray[np.float64] | None,
    bounds: tuple[float, float] | None = None,
) -> npt.NDArray[np.float64]:

    """
    Generate an instance of Brownian motion (i.e. the Wiener process):

        X(t) = X(0) + N(0, delta**2 * t; 0, t)

    where N(a,b; t0, t1) is a normally distributed random variable with mean a and
    variance b.  The parameters t0 and t1 make explicit the statistical
    independence of N on different time intervals; that is, if [t0, t1) and
    [t2, t3) are disjoint intervals, then N(a, b; t0, t1) and N(a, b; t2, t3)
    are independent.
    
    Written as an iteration scheme,

        X(t + dt) = X(t) + N(0, delta**2 * dt; t, t+dt)

    If `x0` is an array (or array-like), each value in `x0` is treated as
    an initial condition, and the value returned is a numpy array with one
    more dimension than `x0`.

    Arguments
    ---------
    x0 : The initial condition(s) (i.e. position(s)) of the Brownian motion.
    n : The number of steps to take.
    dt : The time step.
    delta -- determines the "speed" of the Brownian motion.  The random variable
        of the position at time t, X(t), has a normal distribution whose mean is
        the position at time t=0 and whose variance is delta**2*t.
    out : If `out` is not None, it specifies the array in which to put the
        result.  If `out` is None, a new numpy array is created and returned.

    Returns
    -------
    Trajectory of shape `x0.shape + (n,)`. If `out` has the same shape as `x0`
    and `n == 1`, the new position is written into `out` with no extra time axis.

    If `bounds=(lo, hi)` is given, each coordinate is reflected into [lo, hi]
    after every step (motors bounce off the box walls instead of leaving).

    Note that the initial value `x0` is not included in the returned array.
    """
    
    x0 = np.asarray(x0, dtype=float)

    # generate n numbers from normal distribution for each element of x0
    r = norm.rvs(size=x0.shape + (n,), scale=delta*sqrt(dt))

    if bounds is None:
        path = np.cumsum(r, axis=-1) + x0[..., np.newaxis]
    else:
        pos = np.array(x0, dtype=float, copy=True)
        path = np.empty(r.shape)
        for i in range(n):
            # Take Brownian step
            pos += r[..., i]

            # Reflect at boundaries
            for j in range(pos.size):
                lo, hi = bounds[j]
                if pos[j] < lo:
                    pos[j] = 2 * lo - pos[j]

                if pos[j] > hi:
                    pos[j] = 2 * hi - pos[j]

            path[..., i] = pos

    if out is None:
        return path

    # Allow in-place update of a position vector when taking a single step:
    # x0 and out both shape (3,), n=1.
    if out.shape == x0.shape:
        if n != 1:
            raise ValueError("in-place position update requires n=1")
        out[...] = path[..., -1]
        return out

    if out.shape != path.shape:
        raise ValueError(
            f"out shape {out.shape} does not match trajectory shape {path.shape} "
            f"(x0.shape + (n,) = {x0.shape} + ({n},))"
        )

    out[...] = path
    return out
