import numpy as np
import numpy.typing as npt

from objects import Motor

# force is 6 picoNewton
def stokeslet_green(R, mu=10**-3, Fm = 10):
    # G = 1/(8 pi mu) * [I/r + R/r^3] where r = |R|
    G = (1/(8*np.pi*mu)) * (np.eye(3)/np.linalg.norm(R) + np.outer(R,R)/(np.linalg.norm(R)**3))
    F = [Fm, 0, 0]
    return np.matmul(G, F)


# velocity at a given position
def fluid_velocity(position: npt.NDArray[np.float64], motors: list[Motor]):
    velocities = np.zeros(3)
    for i in range(len(motors)):
        if motors[i].is_bound():
            x0 = motors[i].xyz()
            R = position - x0
            velocities += stokeslet_green(R)

    return velocities 

def stresslet(position, motors, epsilon=10**-1):
    q = (epsilon/2)*np.array([1,0,0])
    velocities = np.zeros(3)

    for i in range(len(motors)):
        if motors[i].is_bound():
            x0 = motors[i].xyz()
            R1 = position - x0 - q
            R2 = position - x0 + q
            velocity = stokeslet_green(R1) - stokeslet_green(R2)
            velocities += velocity

    return velocities


