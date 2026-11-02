import numpy as np
import matplotlib.pyplot as plt

from hydrodynamics import stresslet


class Viewer:
    def __init__(self, box=500.0, zlim=10.0, plot_every=12):
        self.plot_every = plot_every
        self.step = 0
        self.times = []
        self.n_bound_hist = []

        self.box = box
        self.zlim = zlim

        plt.ion()

        # Window 1: Original 3D simulation
        self.fig = plt.figure(figsize=(8, 7))
        self.ax = self.fig.add_subplot(111, projection="3d")

        # Window 2: Fluid flow from one bound motor
        self.fig_flow, self.ax_flow = plt.subplots(figsize=(8, 7))

    def update(self, microtubules, motors, time, n_bound):
        self.times.append(time)
        self.n_bound_hist.append(n_bound)
        self.step += 1

        if self.step % self.plot_every != 1:
            return

        n_unbound = len(motors) - n_bound

        # ----------------------------------------
        # Window 1: 3D simulation
        # ----------------------------------------
        ax = self.ax
        ax.cla()

        for mt in microtubules:
            a = mt.minus_end()
            b = mt.plus_end()

            ax.plot(
                [a[0], b[0]],
                [a[1], b[1]],
                [a[2], b[2]],
                color="0.3",
                lw=1.5
            )

        xyz = np.array([motor.xyz() for motor in motors])
        bound = np.array(
            [motor.is_bound() for motor in motors],
            dtype=bool
        )

        if np.any(~bound):
            free = xyz[~bound]
            ax.scatter(
                free[:, 0], free[:, 1], free[:, 2],
                c="C0", s=12, label="free"
            )

        if np.any(bound):
            attached = xyz[bound]
            ax.scatter(
                attached[:, 0], attached[:, 1], attached[:, 2],
                c="C3", s=22, label="bound"
            )

        ax.set_xlim(0, self.box)
        ax.set_ylim(0, self.box)
        ax.set_zlim(0, self.zlim)

        ax.set_xlabel("x (µm)")
        ax.set_ylabel("y (µm)")
        ax.set_zlabel("z (µm)")

        ax.set_title(
            f"t = {time:.1f} min\n"
            f"Bound: {n_bound}    Unbound: {n_unbound}"
        )

        ax.legend(loc="upper right")

        # ----------------------------------------
        # Window 2: Total fluid flow at fixed z
        # ----------------------------------------
        ax_flow = self.ax_flow
        ax_flow.cla()

        z_slice = 1.0
        n_grid = 30

        xs = np.linspace(0, self.box, n_grid)
        ys = np.linspace(0, self.box, n_grid)
        X, Y = np.meshgrid(xs, ys)

        U = np.zeros_like(X)
        V = np.zeros_like(Y)

        for i in range(n_grid):
            for j in range(n_grid):
                point = np.array([X[i, j], Y[i, j], z_slice])

                # Sum contributions from ALL bound motors
                u = stresslet(point, motors)

                U[i, j] = u[0]
                V[i, j] = u[1]

        speed = np.sqrt(U**2 + V**2)

        # Velocity magnitude heatmap
        ax_flow.pcolormesh(
            X, Y, speed,
            shading="auto",
            cmap="viridis"
        )

        # Flow direction arrows
        magnitude = np.maximum(speed, 1e-30)
        U_dir = U / magnitude
        V_dir = V / magnitude

        ax_flow.quiver(
            X[::2, ::2],
            Y[::2, ::2],
            U_dir[::2, ::2],
            V_dir[::2, ::2],
            color="white",
            alpha=0.8,
            scale=25
        )
        # heatmap = ax_flow.pcolormesh(X, Y, speed, shading="auto", cmap="viridis")
        # self.fig_flow.colorbar(heatmap, ax=ax_flow)
        ax_flow.set_xlim(0, self.box)
        ax_flow.set_ylim(0, self.box)
        ax_flow.set_aspect("equal")

        ax_flow.set_xlabel("x (µm)")
        ax_flow.set_ylabel("y (µm)")
        ax_flow.set_title(
            f"Total stresslet flow at z = {z_slice} µm"
        )

        plt.pause(0.001)

    def show_occupancy(self):
        plt.ioff()

        fig_occ, ax_occ = plt.subplots()
        ax_occ.plot(self.times, self.n_bound_hist)

        ax_occ.set_xlabel("time (min)")
        ax_occ.set_ylabel("bound motors")
        ax_occ.set_title("occupancy")

        plt.show()