import numpy as np
import numpy.typing as npt
from stochastic import brownian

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

    def closest_point(self, point: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        point = np.asarray(point, dtype=float)

        # projection distance along mt
        s = np.dot(point - self.origin, self.direction)
        s = np.clip(s, 0.0, self.length)

        return self.position(s)

    def distance_to_point(self, point: npt.NDArray[np.float64]) -> float:
        closest = self.closest_point(point)
        return float(np.linalg.norm(point - closest))

    

class Motor: 

    def __init__(
        self, 
        microtubule: Microtubule | None, 
        s: float | None, 
        speed: float, # distribution, gaussian?
        diffusion: float,
        position: npt.NDArray[np.float64] | None,
        ) -> None:

        self.microtubule = microtubule
        self.s = s
        self.speed = speed
        self.position = position
        self.diffusion = diffusion

    def is_bound(self) -> bool:
        return self.microtubule is not None

    def bind(self, microtubule: Microtubule, s: float) -> None:
        # ensure that not already attached to a microtubule
        self.microtubule = microtubule
        self.s = s

    def unbind(self) -> None:
        self.microtubule = None
        self.s = None

    def xyz(self) -> npt.NDArray[np.float64]:
        if self.is_bound():
            return self.microtubule.position(self.s)
        return self.position

    def current_position(self) -> npt.NDArray[np.float64]:
        if not self.is_bound():
            raise ValueError("Unbound motor has no position on a microtubule!")

        return self.microtubule.position(self.s)

    def microtubule_step(self, dt: float) -> None:
        if not self.is_bound():
            raise ValueError("An unbound motor cannot take a step on a microtubule!")
        self.s += + self.speed * dt
        if self.s > self.microtubule.length or self.s < 0.0:
            self.unbind()

    def brownian_step(self, dt: float, bounds: list[tuple[float, float]] | None = None) -> None:
        if self.is_bound():
            raise ValueError("Cannot be bound to a microtubule and take a brownian step!")

        brownian(
            self.position,
            n=1,
            dt=dt,
            delta=np.sqrt(2*self.diffusion),
            out=self.position,
            bounds=bounds,
        )
