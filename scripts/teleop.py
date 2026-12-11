"""Ручное телеуправление Franka Panda с записью эпизодов.

Управление — в мире XYZ (как в методичке), суставы считает IK.

Запуск (macOS):
    .venv/bin/python .venv/bin/mjpython teleop.py --save_dir dataset/manual
    .venv/bin/python .venv/bin/mjpython teleop.py --demo
"""
import argparse
import os
import signal
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np

from env import PandaPickCubeEnv, NUM_ARM_JOINTS

signal.signal(signal.SIGINT, lambda *_: sys.exit(0))

# GLFW key codes
KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT = 265, 264, 263, 262
KEY_PAGE_UP, KEY_PAGE_DOWN = 266, 267
KEY_SPACE, KEY_ENTER, KEY_ESC = 32, 257, 256
KEY_STOP = ord("0")  # остановить движение кисти
# Mac-friendly aliases
KEY_W, KEY_A, KEY_S, KEY_D = ord("w"), ord("a"), ord("s"), ord("d")
KEY_Q, KEY_E = ord("q"), ord("e")

# Скорость грасп-точки в м/шаг (~0.05 с)
CART_STEP = 0.02
PULSE_FRAMES = 8  # одно нажатие = короткий импульс (удобно для remote)
GRASP_OFFSET = 0.103  # вдоль локальной +z кисти, как у ScriptedExpert
ARM = 7
CMD_FILE = "/tmp/p3_teleop_cmd"  # внешнее управление: up/down/left/right/rise/downz/grip/save/stop


def parse_args():
    parser = argparse.ArgumentParser(description="Телеуправление PandaPickCube")
    parser.add_argument(
        "--save_dir", type=str, default="dataset/manual",
        help="Папка для сохранения эпизодов",
    )
    parser.add_argument(
        "--format", choices=["npz", "lerobot"], default="npz",
        help="Формат сохраняемого датасета",
    )
    parser.add_argument(
        "--demo", action="store_true",
        help="Демо-режим: случайные действия, без сохранения",
    )
    parser.add_argument(
        "--assist", action="store_true",
        help="Assisted: ScriptedExpert играет в окне teleop и сохраняет успешный эпизод",
    )
    return parser.parse_args()


class TeleopController:
    """Клавиатура / cmd-файл → короткий импульс скорости грасп-точки + гриппер."""

    def __init__(self):
        self.cart_vel = np.zeros(3, dtype=np.float64)
        self._pulse_left = 0
        self.gripper_open = True
        self.save_requested = False
        self.cancel_requested = False

    def _pulse(self, vx, vy, vz):
        self.cart_vel[:] = [vx, vy, vz]
        self._pulse_left = PULSE_FRAMES

    def apply_command(self, cmd: str):
        cmd = cmd.strip().lower()
        if cmd in ("up", "forward", "w"):
            self._pulse(CART_STEP, 0.0, 0.0)
        elif cmd in ("down", "back", "s"):
            self._pulse(-CART_STEP, 0.0, 0.0)
        elif cmd in ("left", "a"):
            self._pulse(0.0, CART_STEP, 0.0)
        elif cmd in ("right", "d"):
            self._pulse(0.0, -CART_STEP, 0.0)
        elif cmd in ("rise", "pageup", "q", "upz"):
            self._pulse(0.0, 0.0, CART_STEP)
        elif cmd in ("downz", "pagedown", "e"):
            self._pulse(0.0, 0.0, -CART_STEP)
        elif cmd in ("stop", "0", "."):
            self.cart_vel[:] = 0.0
            self._pulse_left = 0
        elif cmd in ("grip", "space"):
            self.gripper_open = not self.gripper_open
        elif cmd in ("save", "enter"):
            self.save_requested = True
        elif cmd in ("cancel", "esc"):
            self.cancel_requested = True

    def poll_cmd_file(self):
        try:
            if not os.path.exists(CMD_FILE):
                return
            with open(CMD_FILE, "r", encoding="utf-8") as f:
                lines = [ln.strip() for ln in f.readlines() if ln.strip()]
            if not lines:
                return
            open(CMD_FILE, "w").close()
            for ln in lines:
                self.apply_command(ln)
        except OSError:
            pass

    def tick(self):
        """Вызывать каждый кадр: дочитать cmd-файл и погасить импульс."""
        self.poll_cmd_file()
        if self._pulse_left > 0:
            self._pulse_left -= 1
            if self._pulse_left <= 0:
                self.cart_vel[:] = 0.0
        return self.cart_vel.copy()

    def key_callback(self, key):
        # lowercase letter keys may arrive as uppercase depending on shift
        if 65 <= key <= 90:
            key = key + 32
        if key == KEY_UP or key == KEY_W:
            self.apply_command("up")
        elif key == KEY_DOWN or key == KEY_S:
            self.apply_command("down")
        elif key == KEY_LEFT or key == KEY_A:
            self.apply_command("left")
        elif key == KEY_RIGHT or key == KEY_D:
            self.apply_command("right")
        elif key == KEY_PAGE_UP or key == KEY_Q:
            self.apply_command("rise")
        elif key == KEY_PAGE_DOWN or key == KEY_E:
            self.apply_command("downz")
        elif key == KEY_STOP or key == ord("."):
            self.apply_command("stop")
        elif key == KEY_SPACE:
            self.apply_command("grip")
        elif key == KEY_ENTER:
            self.apply_command("save")
        elif key == KEY_ESC:
            self.apply_command("cancel")


class CartesianIK:
    """DLS IK: ведёт грасп-точку к цели, удерживает ориентацию home."""

    def __init__(self, env):
        self.env = env
        self.m = env.model
        self.d = env.data
        self.hand_id = env._hand_body_id
        self._R_target = None

    def capture_orientation(self):
        self._R_target = self.d.xmat[self.hand_id].reshape(3, 3).copy()

    def grasp_point(self):
        R = self.d.xmat[self.hand_id].reshape(3, 3)
        return self.d.xpos[self.hand_id] + R @ np.array([0.0, 0.0, GRASP_OFFSET])

    def action_toward(self, gp_target, gripper_open: bool, gain=4.0, damp=0.12):
        if self._R_target is None:
            self.capture_orientation()

        R = self.d.xmat[self.hand_id].reshape(3, 3)
        point = self.d.xpos[self.hand_id] + R @ np.array([0.0, 0.0, GRASP_OFFSET])
        jacp = np.zeros((3, self.m.nv))
        jacr = np.zeros((3, self.m.nv))
        mujoco.mj_jac(self.m, self.d, jacp, jacr, point, self.hand_id)
        J = np.vstack([jacp[:, :ARM], jacr[:, :ARM]])

        pos_err = gp_target - point
        Rerr = self._R_target @ R.T
        rot_err = 0.5 * np.array([
            Rerr[2, 1] - Rerr[1, 2],
            Rerr[0, 2] - Rerr[2, 0],
            Rerr[1, 0] - Rerr[0, 1],
        ])
        err = np.concatenate([gain * pos_err, 0.5 * rot_err])
        dq = J.T @ np.linalg.solve(J @ J.T + (damp ** 2) * np.eye(6), err)
        q_des = self.d.qpos[:ARM] + dq
        delta = (q_des - self.d.ctrl[:ARM]) / 0.05

        a = np.zeros(8, dtype=np.float32)
        a[:7] = np.clip(delta, -1.0, 1.0)
        a[7] = 1.0 if gripper_open else -1.0
        return a


def save_npz_episode(save_dir, obs_list, action_list, success):
    """Сохранить ручной эпизод в исходном учебном формате NPZ."""
    os.makedirs(save_dir, exist_ok=True)
    index = len([name for name in os.listdir(save_dir) if name.endswith(".npz")])
    filename = os.path.join(save_dir, f"episode_{index:04d}.npz")

    obs_arr = np.stack(obs_list).astype(np.uint8)
    act_arr = np.stack(action_list).astype(np.float32)
    dones = np.zeros(len(act_arr), dtype=np.float32)
    dones[-1] = 1.0
    np.savez(
        filename,
        obs=obs_arr,
        actions=act_arr,
        dones=dones,
        success=int(success),
    )
    print(f"Эпизод сохранён: {filename} ({len(act_arr)} шагов)")


def save_lerobot_episode(writer, obs_list, state_list, action_list):
    obs_arr = np.stack(obs_list).astype(np.uint8)
    state_arr = np.stack(state_list).astype(np.float32)
    act_arr = np.stack(action_list).astype(np.float32)
    writer.add_episode(obs_arr, state_arr, act_arr)
    print(f"Эпизод сохранён в LeRobotDataset ({len(action_list)} шагов)")


def run_demo(env):
    """Демо-режим: случайные действия в MuJoCo viewer."""
    print("Демо-режим: робот выполняет случайные движения.")
    print("Закройте окно для выхода.")

    mj_data = mujoco.MjData(env.model)
    mj_data.qpos[:] = env.data.qpos[:]
    mj_data.qvel[:] = env.data.qvel[:]
    mujoco.mj_forward(env.model, mj_data)

    with mujoco.viewer.launch_passive(env.model, mj_data) as viewer:
        env.reset(seed=42)
        mj_data.qpos[:] = env.data.qpos[:]
        mj_data.qvel[:] = env.data.qvel[:]

        while viewer.is_running():
            action = np.random.uniform(-0.3, 0.3, size=8).astype(np.float32)
            action[7] = 1.0

            _, _, done = env.step(action)

            mj_data.qpos[:] = env.data.qpos[:]
            mj_data.qvel[:] = env.data.qvel[:]
            mujoco.mj_forward(env.model, mj_data)
            viewer.sync()
            time.sleep(0.05)

            if done:
                env.reset()
                mj_data.qpos[:] = env.data.qpos[:]
                mj_data.qvel[:] = env.data.qvel[:]


def run_teleop(env, save_dir, output_format):
    """Интерактивный режим: Cartesian XYZ с клавиатуры."""
    controller = TeleopController()
    ik = CartesianIK(env)
    writer = None
    if output_format == "lerobot":
        from collect_data import LeRobotWriter
        writer = LeRobotWriter(save_dir)

    print("Телеуправление Franka Panda (Cartesian XYZ, импульсы)")
    print("  ↑/W  ↓/S            — вперёд / назад (+X / -X)")
    print("  ←/A  →/D            — влево / вправо (+Y / -Y)")
    print("  Q / E (или PgUp/Dn) — вверх / вниз (+Z / -Z)")
    print("  0 или .             — стоп")
    print("  Пробел              — открыть/закрыть гриппер")
    print("  Enter               — сохранить эпизод как успешный")
    print("  Esc                 — отменить текущую попытку")
    print(f"  Внешнее управление   — echo up >> {CMD_FILE}")
    print("  Важно: кликни по окну MuJoCo; если Pause — нажми Run")
    print(f"  Формат записи        — {output_format}")
    print()
    open(CMD_FILE, "w").close()

    mj_data = mujoco.MjData(env.model)

    try:
        viewer_context = mujoco.viewer.launch_passive(
            env.model, mj_data, key_callback=controller.key_callback
        )
        with viewer_context as viewer:
            while viewer.is_running():
                obs = env.reset()
                mj_data.qpos[:] = env.data.qpos[:]
                mj_data.qvel[:] = env.data.qvel[:]
                mujoco.mj_forward(env.model, mj_data)
                viewer.sync()

                ik.capture_orientation()
                controller.cart_vel[:] = 0.0
                controller._pulse_left = 0
                controller.gripper_open = True
                controller.save_requested = False
                controller.cancel_requested = False

                obs_list = [obs]
                state_list = [env.get_privileged_state()[:8].copy()]
                action_list = []

                print("Новый эпизод. Управляйте роботом...")

                while viewer.is_running():
                    vel = controller.tick()
                    gp = ik.grasp_point()
                    gp_target = gp + vel
                    action = ik.action_toward(gp_target, controller.gripper_open)
                    action_list.append(action)

                    obs, success, done = env.step(action)
                    obs_list.append(obs)
                    state_list.append(env.get_privileged_state()[:8].copy())

                    # статус для внешнего драйвера
                    try:
                        cube = env.data.xpos[env._cube_body_id]
                        hand = ik.grasp_point()
                        target = env.model.body_pos[env._target_body_id]
                        with open("/tmp/p3_teleop_state.txt", "w", encoding="utf-8") as sf:
                            sf.write(
                                f"hand {hand[0]:.4f} {hand[1]:.4f} {hand[2]:.4f}\n"
                                f"cube {cube[0]:.4f} {cube[1]:.4f} {cube[2]:.4f}\n"
                                f"target {target[0]:.4f} {target[1]:.4f} {target[2]:.4f}\n"
                                f"grip_open {int(controller.gripper_open)}\n"
                                f"success {int(success)} done {int(done)}\n"
                            )
                    except OSError:
                        pass

                    mj_data.qpos[:] = env.data.qpos[:]
                    mj_data.qvel[:] = env.data.qvel[:]
                    mujoco.mj_forward(env.model, mj_data)
                    viewer.sync()
                    time.sleep(0.05)

                    if controller.save_requested:
                        if writer is None:
                            save_npz_episode(
                                save_dir, obs_list[:-1], action_list, success=True
                            )
                        else:
                            save_lerobot_episode(
                                writer, obs_list[:-1], state_list[:-1], action_list
                            )
                        break

                    if controller.cancel_requested:
                        print("Попытка отменена.")
                        break

                    if done:
                        if success:
                            if writer is None:
                                save_npz_episode(
                                    save_dir, obs_list[:-1], action_list, success=True
                                )
                            else:
                                save_lerobot_episode(
                                    writer, obs_list[:-1], state_list[:-1], action_list
                                )
                        else:
                            print("Таймаут. Попробуйте снова.")
                        break
    finally:
        if writer is not None:
            writer.finalize()


def run_assist(env, save_dir, output_format, seed: int = 0):
    """Показать в MuJoCo viewer, как эксперт сам делает pick-and-place, и сохранить NPZ."""
    from expert_scripted import ScriptedExpert

    expert = ScriptedExpert(env)
    writer = None
    if output_format == "lerobot":
        from collect_data import LeRobotWriter
        writer = LeRobotWriter(save_dir)

    print("Assisted teleop: играет ScriptedExpert. Закройте окно после сохранения.")
    mj_data = mujoco.MjData(env.model)

    try:
        with mujoco.viewer.launch_passive(env.model, mj_data) as viewer:
            while viewer.is_running():
                obs = env.reset(seed=seed)
                expert.reset()
                mj_data.qpos[:] = env.data.qpos[:]
                mj_data.qvel[:] = env.data.qvel[:]
                mujoco.mj_forward(env.model, mj_data)
                viewer.sync()

                obs_list = [obs]
                state_list = [env.get_privileged_state()[:8].copy()]
                action_list = []
                success = False

                while viewer.is_running():
                    action = expert.act().astype(np.float32)
                    action_list.append(action)
                    obs, success, done = env.step(action)
                    obs_list.append(obs)
                    state_list.append(env.get_privileged_state()[:8].copy())

                    mj_data.qpos[:] = env.data.qpos[:]
                    mj_data.qvel[:] = env.data.qvel[:]
                    mujoco.mj_forward(env.model, mj_data)
                    viewer.sync()
                    time.sleep(0.05)

                    if done:
                        break

                if success:
                    if writer is None:
                        save_npz_episode(
                            save_dir, obs_list[:-1], action_list, success=True
                        )
                    else:
                        save_lerobot_episode(
                            writer, obs_list[:-1], state_list[:-1], action_list
                        )
                    print("Успех. Можно закрыть окно.")
                    # держим окно открытым, пока пользователь не закроет
                    while viewer.is_running():
                        viewer.sync()
                        time.sleep(0.1)
                    break

                print("Неудача, пробую другой seed...")
                seed += 1
    finally:
        if writer is not None:
            writer.finalize()


def main():
    args = parse_args()
    env = PandaPickCubeEnv()
    env.reset(seed=0)

    try:
        if args.demo:
            run_demo(env)
        elif args.assist:
            run_assist(env, args.save_dir, args.format)
        else:
            run_teleop(env, args.save_dir, args.format)
    finally:
        env.close()


if __name__ == "__main__":
    main()
