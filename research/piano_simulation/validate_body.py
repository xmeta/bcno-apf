"""Check the seated body and write reference/body.json. About 10 s."""
import json
from pathlib import Path

import mujoco
import numpy as np

from body import OVERSTRETCHED, Holder, SeatedBody

BACK = ("IL_", "LTp", "MF_")     # iliocostalis, longissimus, multifidus


def summary(body, miss, result):
    """Numbers that describe one balanced posture, `miss` m away from the wanted contacts."""
    support = {"seat": np.zeros(3), "foot": np.zeros(3)}
    pressure = np.zeros(3)
    for name, point, force in result["support"]:
        support[name.split(":")[0]] += force
        # Moment about the origin gives where the total support acts.
        pressure += np.cross(point, force)
    total = support["seat"] + support["foot"]
    names = [body.model.actuator(i).name for i in range(body.model.nu)]
    back = result["activation"][[n.startswith(BACK) for n in names]]
    return {
        "weight_N": round(body.mass * 9.81, 1),
        "support_N": (np.round(total, 2) + 0.0).tolist(),
        "feet_share_percent": round(float(100 * support["foot"][2] / total[2]), 1),
        "balance_offset_mm": np.round(1e3 * (np.array([-pressure[1], pressure[0]]) / total[2]
                                             - result["com"][:2]), 3).tolist(),
        "unbalanced_Nm": float(f"{np.abs(result['residual']).max():.2g}"),
        "sum_squared_activation": round(float((result["activation"] ** 2).sum()), 2),
        "back_activation_mean": round(float(back.mean()), 3),
        "back_activation_max": round(float(back.max()), 3),
        "miss_mm": round(1e3 * miss, 2),
    }


def main():
    report = {"mujoco": mujoco.__version__, "balance": {}}
    for label, shipped in (("adjusted", False), ("as_shipped", True)):
        body = SeatedBody(as_shipped=shipped)
        report.setdefault("mass_percent", {})[label] = {k: round(v, 2) for k, v in body.segments().items()}
        for lean in (0.0, 0.2):
            q, miss = body.sit(lean=lean)
            report["balance"][f"{label}, lean {lean}"] = summary(body, miss, body.balance(q))
    body = SeatedBody()
    d = body.data
    q, miss = body.sit()
    tips = {f"distph3_{s}": (d.geom(f"distph3_coll_2_{s}").xpos.copy(), np.array([0, 0, 5.0])) for s in "rl"}
    report["balance"]["adjusted, 5 N on each middle finger"] = summary(body, miss, body.balance(q, press=tips))
    body.balance(q)
    report["hold"] = [
        {k: np.round(v, 4).tolist() for k, v in row.items()} for row in Holder(body, q).hold(2.0, record=0.25)]
    shipped = SeatedBody(as_shipped=True)
    m, d = shipped.model, shipped.data
    mujoco.mj_forward(m, d)
    report["standing_passive_percent_of_strength"] = {
        n: round(float(-100 * d.actuator_force[m.actuator(n).id] / m.actuator_gainprm[m.actuator(n).id, 2]))
        for n in OVERSTRETCHED}
    path = Path(__file__).with_name("reference") / "body.json"
    path.write_text(json.dumps(report, indent=1) + "\n")
    print(path.read_text())


if __name__ == "__main__":
    main()
