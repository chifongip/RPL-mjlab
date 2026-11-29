"""Read the simulator's POSIX depth buffer without taking ownership of it."""

from mmap import ACCESS_READ, mmap
from os import fstat
from pathlib import Path

import numpy as np
from holosoma_inference.sensors.depth_shm import DepthShmSensor
from loguru import logger


class SimDepthShmSensor(DepthShmSensor):
    """On Python 3.10, mmap lets a separate reader exit without unlinking the producer's buffer."""

    def _open_block(self):
        name = self._name.removeprefix("/")
        if not name or name in (".", "..") or "/" in name:
            raise ValueError(f"Invalid POSIX shared-memory name: {self._name!r}")
        path = Path("/dev/shm") / name
        try:
            with path.open("rb") as stream:
                size = fstat(stream.fileno()).st_size
                expected = self._zeros.nbytes
                if size != expected:
                    raise ValueError(
                        f"Depth shared memory '{self._name}' is {size} bytes but needs {expected} for {self._shape}"
                    )
                return mmap(stream.fileno(), expected, access=ACCESS_READ)
        except FileNotFoundError:
            if self._required:
                raise FileNotFoundError(
                    f"Depth shared memory '{self._name}' not found. Start the simulator before the policy."
                ) from None
            logger.warning(f"[DepthShmSensor] '{self._name}' not found — serving zero depth frames")
            return None

    def _adopt(self, shm) -> None:
        self._shm = shm
        self._array = np.ndarray(self._shape, dtype=np.float32, buffer=shm)
        logger.info(f"[DepthShmSensor] attached to '{self._name}' shape={self._shape}")
