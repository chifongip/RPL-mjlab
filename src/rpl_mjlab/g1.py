"""Build the released RPL G1 from its pinned training URDF."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from mjlab.actuator import BuiltinMotorActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from scipy.spatial.transform import Rotation

G1 = json.loads(Path(__file__).with_name("g1_model.json").read_text())
JOINT_NAMES = tuple(G1["joint_names"])


def rpl_source_root() -> Path:
    sibling = Path(__file__).resolve().parents[3] / "RPL"
    return Path(os.environ.get("RPL_SOURCE_ROOT", sibling)).expanduser().resolve()


def holosoma_source_root() -> Path:
    return rpl_source_root() / "thirdparty/holosoma/src/holosoma"


def _pose(element: ET.Element):
    origin = element.find("origin")
    attrs = {} if origin is None else origin.attrib
    xyz = np.fromstring(attrs.get("xyz", "0 0 0"), sep=" ")
    rotation = Rotation.from_euler(
        "xyz", np.fromstring(attrs.get("rpy", "0 0 0"), sep=" ")
    )
    return xyz, rotation


def _vector(values) -> str:
    return " ".join(str(float(value)) for value in values)


def _inertia(element, translation, rotation):
    center, orientation = _pose(element)
    mass = float(element.find("mass").attrib["value"])
    values = element.find("inertia").attrib
    matrix = np.array(
        [[float(values["i" + "".join(sorted((a, b)))]) for b in "xyz"] for a in "xyz"]
    )
    axes = (rotation * orientation).as_matrix()
    return mass, translation + rotation.apply(center), axes @ matrix @ axes.T


def _merge_inertia(parent, child, translation, rotation):
    child_inertial = child.find("inertial")
    if child_inertial is None:
        return
    parent_inertial = parent.find("inertial")
    m0, c0, i0 = _inertia(parent_inertial, np.zeros(3), Rotation.identity())
    m1, c1, i1 = _inertia(child_inertial, translation, rotation)
    center = (m0 * c0 + m1 * c1) / (m0 + m1)
    inertia = i0 + i1
    for mass, offset in ((m0, c0 - center), (m1, c1 - center)):
        inertia += mass * (
            np.dot(offset, offset) * np.eye(3) - np.outer(offset, offset)
        )
    parent.remove(parent_inertial)
    merged = ET.SubElement(parent, "inertial")
    ET.SubElement(merged, "origin", xyz=_vector(center), rpy="0 0 0")
    ET.SubElement(merged, "mass", value=str(m0 + m1))
    ET.SubElement(
        merged,
        "inertia",
        {
            f"i{a}{b}": str(inertia[i, j])
            for i, a in enumerate("xyz")
            for j, b in enumerate("xyz")
            if j >= i
        },
    )


def _collapse_fixed_links(urdf: ET.Element) -> None:
    links = {link.attrib["name"]: link for link in urdf.findall("link")}
    joints = urdf.findall("joint")
    parent_links = {joint.find("parent").attrib["link"] for joint in joints}
    for joint in joints:
        if joint.attrib["type"] != "fixed" or joint.get("dont_collapse") == "true":
            continue
        child = links[joint.find("child").attrib["link"]]
        parent = links[joint.find("parent").attrib["link"]]
        if child.attrib["name"] in parent_links:
            raise ValueError(
                "The pinned RPL URDF should only collapse fixed leaf links"
            )
        translation, rotation = _pose(joint)
        _merge_inertia(parent, child, translation, rotation)
        for geom in (*child.findall("collision"), *child.findall("visual")):
            xyz, orientation = _pose(geom)
            origin = geom.find("origin")
            if origin is None:
                origin = ET.SubElement(geom, "origin")
            origin.set("xyz", _vector(translation + rotation.apply(xyz)))
            if np.any(rotation.as_rotvec()):
                origin.set("rpy", _vector((rotation * orientation).as_euler("xyz")))
            parent.append(geom)
        urdf.remove(child)
        urdf.remove(joint)


def build_g1_spec() -> mujoco.MjSpec:
    assets = holosoma_source_root() / "holosoma/data/robots"
    asset = assets / G1["urdf_file"]
    source = asset.read_bytes()
    if hashlib.sha256(source).hexdigest() != G1["urdf_sha256"]:
        raise ValueError(f"The RPL G1 URDF differs from the pinned source at {asset}")
    urdf = ET.fromstring(source)
    _collapse_fixed_links(urdf)
    compiler = urdf.find("mujoco/compiler")
    compiler.set("meshdir", str(asset.parent / "meshes"))
    compiler.set("fusestatic", "false")
    for mesh in urdf.iter("mesh"):
        mesh.set("filename", Path(mesh.attrib["filename"]).name)
    spec = mujoco.MjSpec.from_string(ET.tostring(urdf, encoding="unicode"))
    spec.body("pelvis").add_freejoint(name="floating_base_joint")
    for geom in spec.geoms:
        if geom.contype:
            # Ground affinity enables robot-ground pairs and excludes self-collisions.
            geom.conaffinity = 0
            if geom.type == mujoco.mjtGeom.mjGEOM_CYLINDER:
                geom.type = mujoco.mjtGeom.mjGEOM_CAPSULE
    return spec


def make_g1_cfg() -> EntityCfg:
    x, y, z, w = G1["root_orientation_xyzw"]
    return EntityCfg(
        spec_fn=build_g1_spec,
        init_state=EntityCfg.InitialStateCfg(
            pos=tuple(G1["root_position"]),
            rot=(w, x, y, z),
            lin_vel=tuple(G1["root_linear_velocity"]),
            ang_vel=tuple(G1["root_angular_velocity"]),
            joint_pos=dict(
                zip(JOINT_NAMES, G1["standing_joint_position_rad"], strict=True)
            ),
        ),
        articulation=EntityArticulationInfoCfg(
            actuators=tuple(
                BuiltinMotorActuatorCfg(
                    target_names_expr=(name,), effort_limit=effort, armature=armature
                )
                for name, effort, armature in zip(
                    JOINT_NAMES,
                    G1["effort_limits_nm"],
                    G1["joint_armature"],
                    strict=True,
                )
            ),
            soft_joint_pos_limit_factor=G1["joint_position_soft_limit_factor"],
        ),
    )
