"""Robot and controller constants captured from the released RPL preset."""

import json
from pathlib import Path

G1 = json.loads(Path(__file__).with_name("g1_model.json").read_text())
JOINT_NAMES = tuple(G1["joint_names"])
