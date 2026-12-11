
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

# Эпизод, собранный опорной RL-политикой
episode_path = Path("dataset/demo/episode_0000.npz")

with np.load(episode_path) as data:
    obs = data["obs"]
    actions = data["actions"]
    dones = data["dones"]
    success = int(data["success"].item())

print("Форма obs:", obs.shape)
print("Тип obs:", obs.dtype)
print("Форма actions:", actions.shape)
print("Форма dones:", dones.shape)
print("Success:", success)

assert obs.ndim == 4
assert obs.shape[1:] == (84, 84, 3)
assert obs.dtype == np.uint8
assert actions.shape == (len(obs), 8)
assert success == 1

# Выбираем несколько кадров эпизода
steps = [s for s in (0, 10, 20, 30) if s < len(obs)]

fig, axes = plt.subplots(
    1, len(steps),
    figsize=(4.5 * len(steps), 5),
)

axes = np.atleast_1d(axes)

for ax, step in zip(axes, steps):
    ax.imshow(obs[step])
    ax.set_title(f"Шаг {step}")
    ax.axis("off")

    action = actions[step]

    # Все 8 компонентов вектора действия
    first = ", ".join(f"{v:+.2f}" for v in action[:4])
    second = ", ".join(f"{v:+.2f}" for v in action[4:])

    ax.set_xlabel(
        f"Action:\n[{first},\n {second}]",
        fontsize=8,
    )

output_path = Path("dataset/demo/episode_frames.png")
fig.tight_layout()
fig.savefig(output_path, dpi=150, bbox_inches="tight")
plt.close(fig)

print("Изображение сохранено:", output_path)
