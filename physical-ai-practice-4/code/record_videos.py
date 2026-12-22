
import argparse
from pathlib import Path

import mujoco
import numpy as np
import torch
import imageio.v2 as imageio

from env import PandaPickCubeEnv
from inference import load_bc_policy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    logs_dir = Path(args.logs_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    models = [
        "bc_image",
        "bc_proprio",
        "bc_both_mlp",
        "bc_both_identity"
    ]

    rng = np.random.RandomState(999)
    seeds = [int(rng.randint(0, 2**31)) for _ in range(50)]

    env = PandaPickCubeEnv()

    renderer = mujoco.Renderer(
        env.model,
        height=480,
        width=640
    )

    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [0.4, 0.0, 0.5]
    camera.distance = 1.5
    camera.azimuth = 135
    camera.elevation = -25

    def get_frame():
        renderer.update_scene(env.data, camera=camera)
        return renderer.render().copy()

    try:
        for name in models:

            checkpoint = (
                logs_dir / name / "checkpoints" / "best.pt"
            )

            policy = load_bc_policy(str(checkpoint), device)

            for episode in [3, 25]:

                obs = env.reset(seed=seeds[episode - 1])

                temp_path = output_dir / (
                    f"{name}_ep{episode:02d}_temp.mp4"
                )

                success = False

                print(
                    f"Recording {name}, episode {episode}",
                    flush=True
                )

                with imageio.get_writer(
                    str(temp_path),
                    fps=20,
                    codec="libx264",
                    quality=8,
                    pixelformat="yuv420p"
                ) as writer:

                    writer.append_data(get_frame())

                    for step in range(env.episode_length):

                        obs_tensor = None
                        proprio_tensor = None

                        if policy.use_image:
                            obs_tensor = (
                                torch.from_numpy(obs)
                                .permute(2, 0, 1)
                                .unsqueeze(0)
                                .to(device=device, dtype=torch.float32)
                                .div(255.0)
                            )

                        if policy.use_proprio:
                            proprio_tensor = (
                                torch.from_numpy(env.get_proprio())
                                .unsqueeze(0)
                                .to(device=device, dtype=torch.float32)
                            )

                        with torch.no_grad():
                            action = policy(
                                obs=obs_tensor,
                                proprio=proprio_tensor
                            ).squeeze(0).cpu().numpy()

                        obs, success, done = env.step(action)

                        writer.append_data(get_frame())

                        if done:
                            break

                    # Задержка финального кадра на 1 секунду
                    final_frame = get_frame()

                    for _ in range(20):
                        writer.append_data(final_frame)

                status = "success" if success else "fail"

                final_path = output_dir / (
                    f"{name}_ep{episode:02d}_{status}.mp4"
                )

                temp_path.replace(final_path)

                print(
                    f"Saved: {final_path.name} | "
                    f"{step + 1} steps | {status}",
                    flush=True
                )

            del policy

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    finally:
        renderer.close()
        env.close()


if __name__ == "__main__":
    main()
