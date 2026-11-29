"""Execute released student ONNX files, optionally via the RPL inference Python."""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
import os
import struct
import subprocess
import sys

import numpy as np

LOWER = "actor_obs_lower_body"
UPPER = "actor_obs_upper_body"
WIDTHS = (5761, 575)


class StudentOnnx:
    def __init__(self, path, onnx_python=None):
        self.process = None
        if onnx_python is not None:
            exe = Path(os.path.abspath(onnx_python))
            lib = exe.parent.parent / "lib"
            child_env = os.environ.copy()
            child_env.pop("PYTHONPATH", None)
            child_env["PYTHONNOUSERSITE"] = "1"
            old_library_path = child_env.get("LD_LIBRARY_PATH")
            child_env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(lib), old_library_path)))
            self.process = subprocess.Popen(
                [str(exe), "-B", str(Path(__file__).resolve()), str(path)],
                env=child_env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            )
            if self.process.stdout.read(1) != b"R":
                self.close()
                raise RuntimeError(f"ONNX worker failed to load {path}")
            return
        if find_spec("onnxruntime") is not None:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            self.model = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
            batch_dim = self.model.get_inputs()[0].shape[0]
        else:
            import onnx
            from onnx.reference import ReferenceEvaluator

            graph = onnx.load(path)
            self.model = ReferenceEvaluator(graph)
            batch_dim = graph.graph.input[0].type.tensor_type.shape.dim[0].dim_value
        self.fixed_batch = batch_dim == 1

    def __call__(self, lower, upper):
        lower = np.ascontiguousarray(lower, dtype=np.float32)
        upper = np.ascontiguousarray(upper, dtype=np.float32)
        count = lower.shape[0]
        if lower.shape != (count, WIDTHS[0]) or upper.shape != (count, WIDTHS[1]):
            raise ValueError(f"Student ONNX: invalid shapes {lower.shape}, {upper.shape}")
        if self.process is not None:
            self.process.stdin.write(struct.pack("<I", count))
            self.process.stdin.write(lower.tobytes())
            self.process.stdin.write(upper.tobytes())
            self.process.stdin.flush()
            raw = self.process.stdout.read(4 * count * 29)
            if len(raw) != 4 * count * 29:
                raise RuntimeError("ONNX worker exited mid-inference")
            return np.frombuffer(raw, dtype=np.float32).reshape(count, 29).copy()
        if self.fixed_batch and count != 1:
            return np.concatenate([
                self.model.run(None, {LOWER: a[None], UPPER: b[None]})[0]
                for a, b in zip(lower, upper)
            ])
        return self.model.run(None, {LOWER: lower, UPPER: upper})[0]

    def close(self):
        if self.process is not None:
            self.process.stdin.close()
            self.process.wait(timeout=10)
            self.process.stdout.close()
            self.process = None

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()


def _worker(path):
    with StudentOnnx(path) as model:
        in_stream, out_stream = sys.stdin.buffer, sys.stdout.buffer
        out_stream.write(b"R")
        out_stream.flush()
        while True:
            header = in_stream.read(4)
            if not header:
                break
            count, = struct.unpack("<I", header)
            inputs = [
                np.frombuffer(in_stream.read(4 * count * width), dtype=np.float32).reshape(count, width)
                for width in WIDTHS
            ]
            out_stream.write(model(*inputs).tobytes())
            out_stream.flush()


if __name__ == "__main__":
    _worker(Path(sys.argv[1]))
