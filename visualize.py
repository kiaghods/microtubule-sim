import numpy as np
import matplotlib.pyplot as plt
from hydrodynamics import fluid_velocity

class Viewer:
    def __init__(self, box=100.0, zlim = 10.0, plot_every=12):
        self.plot_every = plot_every
        self.step = 0
        self.times = []
        self.n_bound_hist = []

        plt.ion()
        self.fig = plt.figure(figsize=(8, 7))
        self.ax = self.fig.add_subplot(111, projection="3d")
        self.box = box
        self.zlim = zlim

    def update(self, microtubules, motors, time, n_bound):
        self.times.append(time)
        self.n_bound_hist.append(n_bound)
        self.step += 1
        n_unbound = len(motors) - n_bound

        if self.step % self.plot_every != 1:
            return

        ax = self.ax
        ax.cla()

        for mt in microtubules:
            a = mt.minus_end()
            b = mt.plus_end()
            ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], color="0.3", lw=1.5)

        xyz = np.array([motor.xyz() for motor in motors])
        bound = np.array([motor.is_bound() for motor in motors], dtype=bool)

        if np.any(~bound):
            free = xyz[~bound]
            ax.scatter(free[:, 0], free[:, 1], free[:, 2], c="C0", s=12, label="free")
        if np.any(bound):
            attached = xyz[bound]
            ax.scatter(
                attached[:, 0], attached[:, 1], attached[:, 2],
                c="C3", s=22, label="bound",
            )

        # Plot fluid velocity field on an x-y slice
        z_slice = 1.0
        n_grid = 12

        xs = np.linspace(0, self.box, n_grid)
        ys = np.linspace(0, self.box, n_grid)
        X, Y = np.meshgrid(xs, ys)

        U = np.zeros_like(X)
        V = np.zeros_like(Y)
        W = np.zeros_like(X)

        for i in range(n_grid):
            for j in range(n_grid):
                point = np.array([X[i, j], Y[i, j], z_slice])

                u = fluid_velocity(point, motors)

                U[i, j] = u[0]
                V[i, j] = u[1]
                W[i, j] = u[2]

        Z = np.full_like(X, z_slice)

        ax.quiver(
            X, Y, Z,
            U, V, W,
            normalize=True,
            length=15,
        )

        ax.set_xlim(0, self.box)
        ax.set_ylim(0, self.box)
        ax.set_zlim(0, self.zlim)
        ax.set_xlabel("x (um)")
        ax.set_ylabel("y (um)")
        ax.set_zlabel("z (um)")
        ax.set_title(
            f"t = {time:.1f} min\n"
            f"Bound: {n_bound}      Unbound: {n_unbound}")
        ax.legend(loc="upper right")
        plt.pause(0.001)

    def show_occupancy(self):
        plt.ioff()
        fig_occ, ax_occ = plt.subplots()
        ax_occ.plot(self.times, self.n_bound_hist)
        ax_occ.set_xlabel("time (min)")
        ax_occ.set_ylabel("bound motors")
        ax_occ.set_title("occupancy")
        plt.show()
