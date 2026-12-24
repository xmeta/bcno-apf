"""Write reference/stroke.json: one muscle-driven stroke that tests replay."""
import json

import numpy as np

from control import Player, Stroke
from model import PianoHand, events_as_dicts
from validate import REFERENCE, SPEED

ROW_S = 0.002

if __name__ == "__main__":
    sim = PianoHand(aim=(2,))
    player = Player(sim, [Stroke(2, 0.25, SPEED)], stiffness=5000.0, damping=110.0)
    posture = {name: round(float(v), 6) for name, v in zip(player.names, player.plan(0.0)[0])}
    player.play(0.55)
    # Rounding changes the motion slightly, so the stored result is a replay of the rounded rows.
    rows = np.round(player.excitations, 3)
    depth = sim.replay(rows, hold=round(ROW_S / sim.timestep), posture=posture)
    result = {
        "provenance": sim.provenance(), "wanted": {"finger": 2, "onset_s": 0.25, "speed_m_s": SPEED},
        "row_s": ROW_S, "posture": posture, "muscles": sim.muscles, "excitations": rows.tolist(),
        "key_depth_m": np.round(depth[:, 0], 7).tolist(), "events": events_as_dicts(sim.events),
        "diagnostics": sim.diagnostics(),
    }
    (REFERENCE / "stroke.json").write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")
    print(result["events"], result["diagnostics"])
