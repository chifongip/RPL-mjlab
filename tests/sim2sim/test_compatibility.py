"""Parity checks for the implementations used with UV-installed wheels."""

import subprocess
import sys
from multiprocessing import shared_memory

import numpy as np
import pytest


def test_g1_low_state_checksum_matches_unitree_sdk():
    sdk = pytest.importorskip("unitree_sdk2py.idl.default")
    from rpl_mjlab.sim2sim.unitree_crc import low_state_crc

    message = sdk.unitree_hg_msg_dds__LowState_()
    message.mode_pr = 1
    message.tick = 20
    message.imu_state.quaternion[0] = 0.99
    message.motor_state[10].tau_est = 1.34
    message.reserve[3] = 134
    message.crc = 37

    # Calculated with CRC().Crc on the pinned Unitree SDK source checkout.
    assert low_state_crc(message) == 0x6460AB8E


def test_symbolic_arm_kinematics_matches_pinocchio():
    casadi = pytest.importorskip("casadi")
    pin = pytest.importorskip("pinocchio")
    from rpl_mjlab.sim2sim.arm_ik import (
        FIXED_UPPER_JOINTS,
        LOCKED_JOINTS,
        L_EE,
        R_EE,
        URDF_PATH,
        _end_effector_positions,
    )

    full = pin.buildModelFromUrdf(str(URDF_PATH))
    model = pin.buildReducedModel(
        full, [full.getJointId(name) for name in LOCKED_JOINTS + FIXED_UPPER_JOINTS], np.zeros(full.nq)
    )
    q = casadi.SX.sym("q", model.nq)
    positions = casadi.Function("end_effectors", [q], _end_effector_positions(model, q))
    data = model.createData()
    configurations = np.random.default_rng(0).uniform(model.lowerPositionLimit, model.upperPositionLimit, (10, model.nq))
    for configuration in configurations:
        pin.forwardKinematics(model, data, configuration)
        for actual, (joint_name, offset) in zip(positions(configuration), (L_EE, R_EE), strict=True):
            placement = data.oMi[model.getJointId(joint_name)]
            expected = placement.translation + placement.rotation @ offset
            np.testing.assert_allclose(np.asarray(actual).ravel(), expected, rtol=0, atol=1e-12)


def test_policy_exit_preserves_the_simulators_depth_buffer():
    pytest.importorskip("holosoma_inference")
    shape = (2, 1, 27, 48)
    frames = np.full(shape, 0.25, dtype=np.float32)
    block = shared_memory.SharedMemory(create=True, size=frames.nbytes)
    block.buf[:] = frames.tobytes()
    reader = """
import sys
from rpl_mjlab.sim2sim.depth_sensor import SimDepthShmSensor

sensor = SimDepthShmSensor((2, 1, 27, 48), name=sys.argv[1])
sensor.start()
assert (sensor.get_latest() == 0.25).all()
sensor.stop()
"""
    try:
        for _ in range(2):
            subprocess.run([sys.executable, "-c", reader, block.name], check=True, timeout=10)
    finally:
        block.close()
        block.unlink()


def test_depth_sensor_handles_missing_and_invalid_blocks():
    pytest.importorskip("holosoma_inference")
    from rpl_mjlab.sim2sim.depth_sensor import SimDepthShmSensor

    shape = (2, 1, 27, 48)
    missing = f"rpl_sim2sim_missing_{sys.version_info.major}_{sys.version_info.minor}"
    optional = SimDepthShmSensor(shape, name=missing, required=False)
    optional.start()
    np.testing.assert_array_equal(optional.get_latest(), np.zeros(shape, dtype=np.float32))
    optional.stop()

    with pytest.raises(FileNotFoundError):
        SimDepthShmSensor(shape, name=missing, required=True).start()

    with pytest.raises(ValueError, match="Invalid POSIX shared-memory name"):
        SimDepthShmSensor(shape, name="../escape", required=True).start()

    block = shared_memory.SharedMemory(create=True, size=64)
    try:
        with pytest.raises(ValueError, match="bytes"):
            SimDepthShmSensor(shape, name=block.name, required=True).start()
    finally:
        block.close()
        block.unlink()
