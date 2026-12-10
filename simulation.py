import numpy as np

from objects import Microtubule, Motor
from hydrodynamics import stresslet
from visualize import Viewer

'''
We assume we are in a 500x500x10 micrometer box
'''

# fix seed for random number generation so we can reproduce results
rng = np.random.default_rng(seed=42)

# Parameters
BOX = 500.0              # um, square side length
ZLIM = 10.0              # um, max height achievable
M = 100                   # number of microtubules
N = 100                   # number of motors
speed = 15               # um/min, 600nm/sec
k_on = 100               # 1/min
k_off = 0.1              # 1/min 
dt = (1 / 60)/100              # 1 seconds = 1/60 min
total_time = 1000.0      # minutes
binding_distance = 2.5   # um
diffusion_coefficient = 1.0


microtubules = [
    Microtubule(
        origin = np.r_[
            rng.uniform(5, 300),
            rng.uniform(5, 495),
            0],  # fixed to z = 0
        direction = np.array([1.0, 0.0, 0.0]),
        length = np.random.uniform(100, 300) # what is reasonable physical constraint on the length?
    )
    for _ in range(M)
]


# Create motors, initially unbound
motors = [
    Motor(
        None,
        s=0.0,
        diffusion = diffusion_coefficient,
        speed=speed,
        position=np.r_[
            rng.uniform(5,495,size=2),
            rng.uniform(1,8) 
            ], 
    )
    for _ in range(N)
]

# Give each motor its first binding time
for motor in motors:
    motor.next_event_time = np.random.exponential(1 / k_on)

# Run simulation
time = 0.0
viewer = Viewer(box=BOX, zlim=ZLIM, plot_every=12)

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
                motor.microtubule_step(dt)

        else: # we are not bound
            
            # a motor binds within some distance of microtubule, 
            # then binds randomly according to dist
            u = stresslet(motor.position, motors)
            motor.position += u*dt

            closest_mt = min(
                microtubules,
                key = lambda mt: mt.distance_to_point(motor.position)
            )
            closest_distance = closest_mt.distance_to_point(motor.position)

            # Binding event
            if closest_distance <= binding_distance and time >= motor.next_event_time:
                    mt = closest_mt
                    s = np.random.uniform(0, mt.length)

                    motor.bind(mt, s)

                    motor.next_event_time = (
                        time + np.random.exponential(1 / k_off)
                    )
            
            else: 
                motor.brownian_step(dt=dt, bounds=[(0, BOX), (0, BOX), (0, ZLIM)])


    n_bound = sum(motor.is_bound() for motor in motors)
    print(f"t = {time:.2f} min: {n_bound} bound")
    viewer.update(microtubules, motors, time, n_bound)

    time += dt

viewer.show_occupancy()