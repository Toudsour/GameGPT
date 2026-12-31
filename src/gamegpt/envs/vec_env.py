"""Multiprocess vectorized emulator pool. The learner owns all tensor operations."""

import multiprocessing as mp
import traceback
from multiprocessing.connection import wait

import numpy as np

from . import make_env, make_pixel_env


def _worker_loop(pipe, config, pixels_only):
    env = None
    try:
        env = make_pixel_env(config) if pixels_only else make_env(config)
        pipe.send((env.observation_space.shape, int(env.action_space.n)))
        while True:
            command, arg = pipe.recv()
            if command == "close":
                return
            if command == "reset":
                result = env.reset(**arg)
            elif pixels_only:
                if command != "frame":
                    raise ValueError("Pixel workers only support reset and frame")
                result = env.step_frame(arg)
            elif command == "step":
                obs, reward, terminal, timeout, info = env.step(arg)
                done = terminal or timeout
                if done:
                    if "stage" in config:
                        # The console may already be showing the next level.
                        info["stage"] = config["stage"]
                    obs, _ = env.reset()
                result = (obs, reward, done, info if done else None)
            elif command == "trial":
                result = None if arg is None else env.step(arg)
            elif command == "frame_pair":
                result = None if arg is None else env.frame_pair(arg)
            elif command == "frame_branches":
                result = None if arg is None else env.frame_branches(*arg)
            elif command == "campaign":
                if not config.get("continuous"):
                    raise ValueError("A campaign requires a continuous console")
                if env.started:
                    env.close()
                    env = make_env(config)
                result = env.reset(options=arg)
            elif command == "next":
                result = env.continue_stage()
            elif command == "begin":
                result = None if arg is None else env.reset(options=arg)
                if (
                    result is not None
                    and "stage" in config
                    and result[1]["stage"] != config["stage"]
                ):
                    raise RuntimeError("Unexpected stage at evaluation start")
            elif command == "snapshot":
                result = env.snapshot()
            elif command == "restore":
                result = env.restore(arg)
            else:
                raise ValueError(command)
            pipe.send(result)
    except EOFError:
        pass
    except Exception:
        pipe.send(RuntimeError(traceback.format_exc()))
    finally:
        if env is not None:
            env.close()
        pipe.close()


def _recv(pipe):
    value = pipe.recv()
    if isinstance(value, Exception):
        raise value
    return value


class VecEnv:
    """Spawn one emulator subprocess per lane and run synchronized or async batches."""

    def __init__(self, config, count, *, pixels_only=False, stages=None):
        if count < 1 or (stages is not None and (pixels_only or len(stages) != count)):
            raise ValueError("Expected a positive worker count and one stage per scored worker")
        self.count = count
        self.workers = []
        ctx = mp.get_context("spawn")
        try:
            for i in range(count):
                settings = config if stages is None else {**config, "stage": stages[i]}
                parent, child = ctx.Pipe()
                process = ctx.Process(
                    target=_worker_loop, args=(child, settings, pixels_only), daemon=True
                )
                process.start()
                child.close()
                self.workers.append((parent, process))
            interfaces = [_recv(pipe) for pipe, _ in self.workers]
            if len(set(interfaces)) != 1:
                raise ValueError("Workers must agree on observation and action shapes")
            self.shape, self.actions = interfaces[0]
        except BaseException:
            self.close()
            raise

    def call(self, command, args):
        for (pipe, _), arg in zip(self.workers, args, strict=True):
            pipe.send((command, arg))
        return [_recv(pipe) for pipe, _ in self.workers]

    def send(self, lane, command, arg):
        self.workers[lane][0].send((command, arg))

    def poll_ready(self, lanes, timeout=None):
        """Read completed lanes without blocking everyone on a long cutscene."""
        pipes = {self.workers[i][0]: i for i in lanes}
        return [(pipes[p], _recv(p)) for p in wait(pipes, timeout)]

    def reset(self, seed):
        return np.stack(
            [
                item[0]
                for item in self.call("reset", [dict(seed=seed + i) for i in range(self.count)])
            ]
        )

    def step(self, actions):
        obs, rewards, dones, infos = zip(*self.call("step", actions), strict=True)
        return np.stack(obs), np.asarray(rewards, np.float32), np.asarray(dones), infos

    def step_frames(self, actions):
        return np.stack(self.call("frame", actions))

    def close(self):
        for pipe, _ in self.workers:
            try:
                pipe.send(("close", None))
            except OSError:
                pass
            pipe.close()
        for _, process in self.workers:
            process.join(timeout=2)
            if process.is_alive():
                process.terminate()
                process.join()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
