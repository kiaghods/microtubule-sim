import numpy as np
import numpy.typing as npt
import matplotlib 
import scipy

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
        return self.position(0)

    

class Motor: 

    def __init__(self, microtubule: Microtubule, s: float, velocity: float) -> None:
        self.microtubule = microtubule
        self.s = s
        self.velocity = velocity

    def position(self) -> npt.NDArray[np.float64]:
        return self.microtubule.position(self.s)

    def step(self, dt: float) -> None:
        self.s += self.velocity * dt