"""Recipe-driven Euler sampling with the Lite image anchor's rounding."""

import numpy as np

from .config import ModelError


class EulerScheduler:
    def __init__(self, timesteps, num_train_timesteps=1000):
        # Divide in Python, round sigma to FP32, form model time in FP32.
        # The supplied post-shift grid is never shifted again.
        self.sigmas = np.asarray([t / num_train_timesteps for t in timesteps] + [0], np.float32)
        if not np.all(np.isfinite(self.sigmas)) or not np.all(np.diff(self.sigmas) < 0):
            raise ModelError("timestep grid must remain strictly descending after FP32 rounding")
        self.timesteps = self.sigmas[:-1] * np.float32(num_train_timesteps)
        self.index = 0

    def step(self, flow, sample):
        import mlx.core as mx

        dt = mx.array(self.sigmas[self.index + 1] - self.sigmas[self.index], mx.float32)
        output = (sample.astype(mx.float32) + flow.astype(mx.float32) * dt).astype(mx.bfloat16)
        self.index += 1
        return output


def reference_anchor(reference, noise, tau):
    import mlx.core as mx

    amount = mx.array([tau], mx.float32).reshape(1, 1, 1, 1, 1)
    return ((1 - amount) * reference.astype(mx.float32) + amount * noise.astype(mx.float32)).astype(mx.bfloat16)
