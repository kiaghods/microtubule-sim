import numpy as np
import numpy.typing as npt
import matplotlib.pyplot as plt
from math import sqrt
import scipy
from scipy.stats import norm


class Microtubule:

    def __init__(
        self, 
        origin: npt.NDArray[np.float64], 
        direction: npt.NDArray[np.float64], 
        length: float,
        ) -> None:

        self.origin = np.asarray(origin, dtype=float)

        direction = np.array(direction, dtype=float)
        self.direction = direction / np.linalg.norm(direction)

        self.length = length

    # here s is a scalar that moves along the "direction" basis
    def position(self, s: float) -> npt.NDArray[np.float64]:
        return self.origin + s * self.direction

    def plus_end(self) -> npt.NDArray[np.float64]:
        return self.position(self.length)

    def minus_end(self) -> npt.NDArray[np.float64]:
        return self.position(0.0)

    

class Motor: 

    def __init__(
        self, 
        microtubule: Microtubule | None, 
        s: float | None, 
        speed: float, # distribution, gaussian?
        position: npt.NDArray[np.float64] | None,
        ) -> None:

        self.microtubule = microtubule
        self.s = s
        self.speed = speed
        self.position = position

    def is_bound(self) -> bool:
        return self.microtubule is not None

    def bind(self, microtubule: Microtubule, s: float) -> None:
        # ensure that not already attached to a microtubule
        self.microtubule = microtubule
        self.s = s

    def unbind(self) -> None:
        self.microtubule = None
        self.s = None

    def current_position(self) -> npt.NDArray[np.float64]:
        if not self.is_bound():
            raise ValueError("Unbound motor has no position on a microtubule!")

        return self.microtubule.position(self.s)

    def microtubule_step(self, dt: float) -> None:
        if not self.is_bound():
            raise ValueError("An unbound motor cannot take a step on a microtubule!")
        self.s += + self.speed * dt
        if (self.current_position() > self.microtubule.plus_end()) or (self.current_position() < self.microtubule.minus_end()):
            self.unbind()

    def brownian_step(self, dt: float) -> None:
        if self.is_bound():
            raise ValueError("Cannot be bound to a microtubule and take a brownian step!")

        brownian(self.position, n=1, dt=dt, delta=1, out=self.position)
        

# inspired by SciPy Cookbook : https://scipy-cookbook.readthedocs.io/items/BrownianMotion.html
def brownian(
    x0: float | np.NDArray[np.float64],
    n: int,
    dt: float, 
    delta: float,
    out: np.NDArray[np.float64] | None,
) -> np.NDArray[np.float64]:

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
    A numpy array of floats with shape `x0.shape + (n,)`.
    
    Note that the initial value `x0` is not included in the returned array.
    """
    
    x0 = np.asarray(x0)

    # generate n numbers from normal distribution for each element of x0
    r = norm.rvs(size=x0.shape + (n,), scale=delta*sqrt(dt))

    if out is None: 
        out = np.empty(r.shape)

    np.cumsum(r, axis=-1, out=out)

    out += np.expand_dims(x0, axis=-1)
    return out

# number of microtubules
M = 30

microtubules = [
    Microtubule(
        origin = np.random.rand(1,2),
        direction = np.array([1.0, 0.0]),
        length = np.random.uniform(50, 150, 00) # what is reasonable physical constraint on the length
    )
    for _ in range(M)
]

# Parameters
N = 100            # number of motors
speed = 18.0       # um/min
k_on = 0.5         # 1/min
k_off = 0.1        # 1/min
dt = 5 / 60        # 5 seconds = 1/12 min
total_time = 1000.0  # minutes

# Create motors, initially unbound
motors = [
    Motor(
        None,
        s=0.0,
        speed=speed,
        position=np.random.rand(1,3),
    )
    for _ in range(N)
]

# Give each motor its first binding time
for motor in motors:
    motor.next_event_time = np.random.exponential(1 / k_on)

# Run simulation
time = 0.0

while time < total_time:

    for motor in motors:

        if motor.is_bound():

            # Unbinding event
            if time >= motor.next_event_time:
                motor.unbind()

                motor.next_event_time = (
                    time + np.random.exponential(1 / k_on)
                )
            else: 
                # Walk if bound
                motor.step(dt)

        else: # we are not bound
            
            

            # Binding event
            if time >= motor.next_event_time:
                mt = np.random.choice(microtubules)
                s = np.random.uniform(0, mt.length)

                motor.bind(mt, s)

                motor.next_event_time = (
                    time + np.random.exponential(1 / k_off)
                )
            
            else: 
                motor.brownian_step(dt=dt)


    # Count bound motors
    n_bound = sum(motor.is_bound() for motor in motors)

    print(f"t = {time:.2f} min: {n_bound} bound")

    time += dt