import numpy as np
import matplotlib.pyplot as plt

from hydrodynamics import blake_stokeslet

source = np.array([0., 0., 50])
epsilon = 0.1

q = np.array([epsilon / 2, 0., 0.])


def single_stresslet(position):
    return (
        blake_stokeslet(position, source + q)
        - blake_stokeslet(position, source - q)
    )


zs = np.linspace(0, 100, 500)

points = [
    (0.5, 0.5),
    (1.0, 1.0),
    (2.0, 2.0),
    (5.0, 5.0)
]

profiles = {}
profiles_abs = {}

for x, y in points:
    profiles[(x, y)] = np.array([
        single_stresslet([x, y, z])
        for z in zs
            ])
    profiles_abs[(x,y)] = np.array([
        np.abs(single_stresslet([x, y, z]))
        for z in zs
    ])

# Common normalization across all positions
# and all velocity components
scale = max(
    np.max(np.abs(u))
    for u in profiles.values()
)

fig, axes = plt.subplots(
    1, 3, figsize=(13, 4), sharey=True
)

# for i, ax in enumerate(axes):

#     for (x, y), u in profiles.items():
#         ax.plot(
#             zs,
#             u[:, i] / scale,
#             label=f"({x}, {y})"
#         )
    
#     ax.axhline(0, color="black", lw=0.6)
#     ax.set_xlabel(r"$z$ ($\mu$m)")
#     ax.set_title(
#         [r"$u_x$", r"$u_y$", r"$u_z$"][i]
#     )
#     ax.set_ylim(-1.05, 1.05)
#     ax.grid(alpha=0.2)

for i, ax in enumerate(axes):

    for (x, y), u in profiles_abs.items():
        ax.plot(
            zs,
            u[:, i] / scale,
            label=f"({x}, {y})"
        )
    
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlabel(r"$z$ ($\mu$m)")
    ax.set_title(
        [r"$u_x$", r"$u_y$", r"$u_z$"][i]
    )
    ax.set_ylim(-1.05, 1.05)
    ax.grid(alpha=0.2)
    ax.set_xscale('log')
    ax.set_yscale('log')


axes[0].set_ylabel("Normalized velocity")
axes[-1].legend(title=r"$(x,y)$ ($\mu$m)")

fig.tight_layout()
fig.savefig("velocity_profiles.pdf")
plt.show()