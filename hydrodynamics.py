import numpy as np
import numpy.typing as npt

from objects import Motor

# force is 6 picoNewton
def stokeslet_green(R, mu=1e-3, Fm = 6):
    # G = 1/(8 pi mu) * [I/r + R/r^3] where r = |R|
    G = (1/(8*np.pi*mu)) * (np.eye(3)/np.linalg.norm(R) + np.outer(R,R)/(np.linalg.norm(R)**3))
    F = [Fm, 0, 0]
    return np.matmul(G, F)

#     Horizontal Stokeslet near a no-slip wall at z=0
def blake_stokeslet(position, source, Fm=6.0, mu=1e-3):

    position = np.asarray(position, dtype=float) * 1e-6
    source = np.asarray(source, dtype=float) * 1e-6

    F = Fm * 1e-12
    h = source[2]

    if h <= 0:
        raise ValueError("Stokeslet source must be above the wall (z > 0).")

    mirror = source.copy()
    mirror[2] = -h

    r = position - source
    R = position - mirror

    rnorm = np.linalg.norm(r)
    Rnorm = np.linalg.norm(R)

    if rnorm == 0:
        raise ValueError("Velocity is singular at the Stokeslet source.")

    I = np.eye(3)
    ex = np.array([1.0, 0.0, 0.0])
    ez = np.array([0.0, 0.0, 1.0])

    # Original and reflected Stokeslets
    S_r = I / rnorm + np.outer(r, r) / rnorm**3
    S_R = I / Rnorm + np.outer(R, R) / Rnorm**3

    # Derivative of R_i / R^3 with respect to R_x
    source_doublet = ex / Rnorm**3 - 3 * R * R[0] / Rnorm**5

    # Derivative of:
    # h R_i/R^3 - delta_i3/R - R_i R_3/R^3
    # with respect to R_x
    stokes_doublet = (
        h * source_doublet
        + ez * R[0] / Rnorm**3
        - ex * R[2] / Rnorm**3
        + 3 * R * R[2] * R[0] / Rnorm**5
    )

    u = (F / (8 * np.pi * mu)) * (
        (S_r - S_R) @ ex
        + 2 * h * stokes_doublet
    )

    # m/s -> micrometers/minute
    return u * 1e6 * 60


def stresslet(position, motors, epsilon=1e-1, Fm = 6):
    q = (epsilon/2)*np.array([1,0,0])
    F = np.array([Fm, 0, 0])

    velocities = np.zeros(3)

    for i in range(len(motors)):
        if motors[i].is_bound():
         
            x0 = motors[i].xyz()

            x0 = np.asarray(motors[i].xyz(), dtype=float)

            # Temporary modeling assumption: force center above wall
            x0[2] = max(x0[2], 0.1)

            x_plus = x0 + q
            x_minus = x0 - q
            velocity = (blake_stokeslet(position, x_plus, Fm=Fm)
                         - blake_stokeslet(position, x_minus, Fm=Fm))
            velocities += velocity

    return velocities

# velocity at a given position
def fluid_velocity(position: npt.NDArray[np.float64], motors: list[Motor]):
    return stresslet(position, motors)
