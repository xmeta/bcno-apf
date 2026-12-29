"""The two slips of the tendons that straighten the fingers (#377).

MyoSim leads each of these tendons in one piece to the end of the finger, so a muscle that lifts a finger always pulls its end
joint straight as well. In a hand the tendon splits. The middle slip ends behind the middle joint and the end slip goes on to the
end joint, down the sides of the middle joint. As that one bends, the end slip loses its lever there (Leijnse 1997, J Biomech
30:1087: from as much as the middle slip has, with the joint straight, to almost none), needs less length than the middle slip
and goes slack. The end joint is then hardly pulled.

Here both slips begin tight with the finger straight, and the one with the longer way carries the force. The end slip is the
tendon of MyoSim, whose lever at the middle joint shrinks like that. The middle slip keeps the lever that it has with the joint
straight. The only new number is SOFT.

The muscle itself still sees the length and the speed of MyoSim's tendon, at most 2 mm less than the longer way. So its work and
the work of the slips on the joints do not match; `power` holds the difference.
"""
import mujoco
import numpy as np

SLIPS = {"EDC2": 2, "EIP": 2, "EDC3": 3, "EDC4": 4, "EDC5": 5, "EDM": 5}
# m, assumed: over this difference between their ways the force goes over from one slip to the other. The end slip gives
# way by 1 mm for about 30 N (PMC5034858).
SOFT = 0.0003
BENDS = np.linspace(-0.1, 1.7, 37)      # rad, for the table of the ways


class Slips:
    """Shares the force of each tendon between its slips. Bound to one model."""

    def __init__(self, model, soft=SOFT):
        self.model, self.soft, d = model, soft, mujoco.MjData(model)
        self.power = np.zeros(2 * len(SLIPS))
        joints = {model.joint(j).name: j for j in range(model.njnt)}
        muscles, middle, end, lever, self.way, self.reach = [], [], [], [], [], []

        def length(tendon, bends):
            d.qpos[:] = model.qpos0
            for joint, bend in bends.items():
                d.qpos[model.jnt_qposadr[joint]] = bend
            mujoco.mj_kinematics(model, d)
            mujoco.mj_comPos(model, d)
            mujoco.mj_tendon(model, d)
            return d.ten_length[tendon]

        for side in ("r", "l"):
            for name, finger in SLIPS.items():
                muscle = model.actuator(name if side == "r" else name + "_l").id
                pm, md = (next(j for n, j in joints.items() if n.startswith(f"{part}{finger}_flexion")
                               and n.endswith("_l") == (side == "l")) for part in ("pm", "md"))
                tendon = model.actuator_trnid[muscle, 0]
                straight = length(tendon, {pm: 0, md: 0})
                lever.append((length(tendon, {pm: 0.02, md: 0}) - length(tendon, {pm: -0.02, md: 0})) / 0.04)
                muscles.append(muscle)
                middle.append(pm)
                end.append(md)
                # How much longer the way over the end slip gets than that over the middle slip, by either joint.
                self.way.append([length(tendon, {pm: b, md: 0}) - straight - lever[-1] * b for b in BENDS])
                self.reach.append([length(tendon, {pm: 0, md: b}) - straight for b in BENDS])
        self.finger = np.tile(list(SLIPS.values()), 2)
        self.muscles, self.lever = np.array(muscles), np.array(lever)
        (self.middle, self.end), (self.at_middle, self.at_end) = (
            [address[joints] for joints in (middle, end)] for address in (model.jnt_dofadr, model.jnt_qposadr))
        # The tendons of the muscle that all fingers share, one for each finger.
        self.main = {side: [i for i, m in enumerate(muscles) if model.actuator(m).name in [f"EDC{f}" + end for f in (2, 3, 4, 5)]]
                     for side, end in (("r", ""), ("l", "_l"))}

    def longer(self, q):
        """m, how much longer the way over the end slip is than that over the middle slip, for each tendon."""
        return np.array([np.interp(q[a], BENDS, way) + np.interp(q[b], BENDS, reach)
                         for a, b, way, reach in zip(self.at_middle, self.at_end, self.way, self.reach)])

    def stretched(self, q, side="r"):
        """[(finger, m, slope)] for each finger whose end joint is straighter than its muscles can hold it with the middle
        joint so bent: how much longer the way over the end slip had to be, and how that changes with each coordinate."""
        found, longer = [], self.longer(q)
        for i in range(len(self.muscles)):
            if i in self.main[side] and longer[i] < 0:
                slope = np.zeros(self.model.nv)
                for dof, at, table in ((self.middle, self.at_middle, self.way), (self.end, self.at_end, self.reach)):
                    slope[dof[i]] = np.interp(q[at[i]], BENDS, np.gradient(table[i], BENDS))
                found.append((int(self.finger[i]), -longer[i], slope))
        return found

    def share(self, q):
        """Share of the force of each tendon that goes to the end joint."""
        return 1 / (1 + np.exp(-self.longer(q) / self.soft))

    def change(self, q, levers):
        """What to add to the levers (muscles x coordinates) at the middle and the end joints, for each tendon."""
        rest = 1 - self.share(q)
        return rest * (self.lever - levers[self.muscles, self.middle]), -rest * levers[self.muscles, self.end]

    def correct(self, q, levers):
        """Turn the levers of MyoSim's tendons into those of the slips, in place."""
        middle, end = self.change(q, levers)
        levers[self.muscles, self.middle] += middle
        levers[self.muscles, self.end] += end

    def step(self, data):
        """mj_step with the slips. What they add to the joints goes in through `qfrc_applied`, on top of what the caller applies
        there, and is taken out again. `power` keeps what they add to the power of each muscle (W, positive: the muscle gives)."""
        m = self.model
        mujoco.mj_step1(m, data)
        mujoco.mj_fwdActuation(m, data)
        middle, end = self.change(data.qpos, dense_levers(m, data))
        force = data.actuator_force[self.muscles]
        self.power = force * (middle * data.qvel[self.middle] + end * data.qvel[self.end])
        applied = data.qfrc_applied.copy()
        np.add.at(data.qfrc_applied, self.middle, force * middle)
        np.add.at(data.qfrc_applied, self.end, force * end)
        try:
            mujoco.mj_step2(m, data)
        finally:
            data.qfrc_applied[:] = applied


def dense_levers(model, data):
    """d(length of each muscle)/d(coordinates) in the state of `data`."""
    levers = np.zeros((model.nu, model.nv))
    mujoco.mju_sparse2dense(levers, data.actuator_moment, data.moment_rownnz, data.moment_rowadr, data.moment_colind)
    return levers
