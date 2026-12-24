"""Playing repeated notes without being told which finger to use (#228).

Two methods that command the 39 muscles directly. Neither the observation nor the
reward names a finger, and nothing rewards or punishes repeating or alternating.

    python free.py refine OUT.jsonl GRID.jsonl    # derivative-free search on excitations
    python free.py ppo OUT.jsonl SEED STEPS       # reinforcement learning from scratch
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time

import cma
import numpy as np

from control import MuscleTracker
from model import FINGERS, POSTURE, lowest_tip
from repetition import (CONTROL_S, SCORED, START, WARMUP, Condition, Recorder, build, effort_scale, judge, rollout)

BINS = 10


def striking_fingers(sim_events, touching):
    """The finger pressing hardest at each onset."""
    return [touching(e.time) for e in sim_events if e.kind == "onset"]


class Touch:
    """Remembers which finger pressed the key hardest, per time step."""

    def __init__(self, sim):
        self.sim, self.times, self.fingers = sim, [], []

    def note(self):
        d = self.sim.data
        if d.ncon:
            force = {}
            for finger, _, newton, _ in self.sim.contacts():
                force[finger] = force.get(finger, 0) + newton
            if force:
                self.times.append(d.time)
                self.fingers.append(max(force, key=force.get))

    def at(self, time):
        i = int(np.searchsorted(self.times, time, side="right")) - 1
        return self.fingers[i] if i >= 0 and time - self.times[i] < 0.03 else None


def open_loop(sim, condition, rows, posture, correction=None, fingers=False):
    """Play excitation rows plus a correction that repeats every two notes; score it."""
    wanted = START + condition.ioi * np.arange(WARMUP + SCORED)
    period, hold = 2 * condition.ioi, round(CONTROL_S / sim.timestep)
    sim.reset(posture=posture)
    recorder, touch = Recorder(sim), Touch(sim)
    try:
        for i, row in enumerate(rows):
            if correction is not None:
                phase = ((i * CONTROL_S - START) % period) / period * BINS
                low = int(phase) % BINS
                share = phase - int(phase)
                row = np.clip(row + (1 - share) * correction[low] + share * correction[(low + 1) % BINS], 0, 1)
            for _ in range(hold):
                sim.step(row)
                if fingers:
                    touch.note()
    except FloatingPointError:
        return {"cost": 1e4, "task": {"feasible": False}, "effort": {}}
    finally:
        recorder.close()
    task = judge(condition, wanted, sim.events, sim)
    effort = recorder.effort(float(wanted[WARMUP] - condition.ioi / 2), float(wanted[-1] + condition.ioi / 2), SCORED)
    cost = 100 * task["violation"] + effort[condition.effort] / effort_scale(condition.effort)
    found = sim.diagnostics()
    if found["peak_penetration_m"] > 0.002 or found["peak_limit_overshoot"] > 0.05:
        task["feasible"], cost = False, cost + 100
    result = {"cost": float(cost), "task": task, "effort": effort}
    if fingers:
        result["fingers"] = striking_fingers(sim.events, touch.at)
    return result


def refine(job):
    """Start from a plan's excitations, or from holding still, and change them freely."""
    name, condition, rows, posture, shift, budget, seed = job
    sim = build(condition)
    sim.model.body_pos[sim.model.body("key0").id, 0] += shift
    if rows is None:
        rows, posture = holding(sim, START + (WARMUP + SCORED) * condition.ioi)
    rows = np.asarray(rows, float)
    shape = (BINS, rows.shape[1])
    before = open_loop(sim, condition, rows, posture, fingers=True)
    search = cma.CMAEvolutionStrategy(
        np.zeros(shape[0] * shape[1]), 0.02 if name != "holding still" else 0.1,
        {"seed": seed + 1, "popsize": 20, "CMA_diagonal": True, "verbose": -9, "maxfevals": budget})
    best_x, best, used = np.zeros(shape), before, 0
    while used < budget:
        points = search.ask()
        costs = []
        for x in points:
            found = open_loop(sim, condition, rows, posture, x.reshape(shape))
            costs.append(found["cost"])
            if found["cost"] < best["cost"]:
                best, best_x = found, x.reshape(shape)
        used += len(points)
        search.tell(points, costs)
    after = open_loop(sim, condition, rows, posture, best_x, fingers=True)
    fine = build(condition, timestep=0.0005)
    fine.model.body_pos[fine.model.body("key0").id, 0] += shift
    after["half_step_feasible"] = open_loop(fine, condition, rows, posture, best_x)["task"]["feasible"]
    return {"method": "refine", "start": name, "ioi": condition.ioi, "speed": condition.speed, "seed": seed,
            "rollouts": used, "before": before, "after": after}


def holding(sim, duration):
    """Excitations with which the reference controller keeps the start posture."""
    posture = dict(POSTURE)
    rest = np.array([posture[sim.model.joint(int(j)).name] for j in sim.hand_dofs])
    sim.reset(posture=posture)
    tracker, hold = MuscleTracker(sim, interval=CONTROL_S, effort=1.0), round(CONTROL_S / sim.timestep)
    rows = []
    for _ in range(100):
        rows.append(tracker.excitation(rest, 0, 0))
        for _ in range(hold):
            sim.step(rows[-1])
    steady = np.mean(rows[50:], axis=0)
    return np.tile(steady, (round(duration / CONTROL_S), 1)), posture


class RepeatEnv:
    """Repeated notes as a control task with 10 ms decisions."""

    decision = 0.01

    def __init__(self, ioi=0.2, speed=0.25, notes=WARMUP + SCORED, effort_weight=0.2):
        self.condition = Condition((2, 3), ioi, speed)      # places the key between two fingers
        self.sim = build(self.condition)
        self.notes, self.effort_weight = notes, effort_weight
        self.rows, self.posture = holding(self.sim, 0.01)
        self.wanted = START + ioi * np.arange(notes)
        self.length = round((self.wanted[-1] + ioi / 2) / self.decision)
        self.action_size = self.sim.model.nu
        self.observation_size = len(self.reset(0))

    def reset(self, seed):
        self.sim.reset(seed=seed, noise=0.02, posture=self.posture)
        self.count, self.answered = 0, set()
        return self.observe()

    def observe(self):
        s, t = self.sim.state(), self.sim.data.time
        ahead = [min(1.0, w - t) for w in self.wanted if w > t][:2]
        ahead += [1.0] * (2 - len(ahead))
        since = min([1.0] + [t - w for w in self.wanted if w <= t])
        near = [np.exp(-(x / 0.03) ** 2) for x in ahead + [since]]
        rest = np.array([POSTURE[self.sim.model.joint(int(j)).name] for j in self.sim.hand_dofs])
        return np.concatenate([
            (s["qpos"] - rest) * 3, np.clip(s["qvel"] / 10, -5, 5), s["act"], s["key_depth"] * 100,
            np.clip(s["key_velocity"] * 3, -3, 3), s["key_ready"], np.array(ahead) * 5, [since * 5], near]).astype(np.float32)

    def due(self, t):
        """The key should be down for 40% of the interval after each onset, up otherwise."""
        since = min([9.0] + [t - w for w in self.wanted if w <= t + 0.02])
        return since < 0.4 * self.condition.ioi

    def gap(self):
        """Distance (m) from the key's surface to the nearest fingertip, whichever finger that is."""
        s, d = self.sim, self.sim.data
        top = d.body("key0").xpos
        side, depth = s.keyboard.white_width / 2, s.key_depth()[0]
        tips = np.array([lowest_tip(s.model, d, f) for f in FINGERS])
        return float(np.hypot(np.maximum(np.abs(tips[:, 0] - top[0]) - side, 0), np.maximum(tips[:, 2] - top[2] + depth, 0)).min())

    def step(self, action):
        excitation = np.clip(self.rows[0] + 0.25 * action, 0, 1)
        reward = 0.0
        for _ in range(round(self.decision / self.sim.timestep)):
            for event in self.sim.step(excitation):
                if event.kind == "onset":
                    i = int(np.abs(self.wanted - event.time).argmin())
                    late, fast = abs(self.wanted[i] - event.time), abs(event.velocity / self.condition.speed - 1)
                    if i in self.answered or late > self.condition.ioi / 2:
                        reward -= 1.0
                    else:
                        self.answered.add(i)
                        reward += 3 * np.exp(-late / 0.02) * (0.3 + 0.7 * np.exp(-fast / 0.3))
        self.count += 1
        # Staying up all the time must not be a comfortable answer, so the time down counts more.
        depth = float(np.clip(self.sim.key_depth()[0] / self.sim.p["key_travel"], 0, 1))
        if self.due(self.sim.data.time):
            reward += 0.3 * depth + 0.1 * np.exp(-self.gap() / 0.01)
        else:
            reward += 0.1 * (1 - depth)
        reward -= self.effort_weight * float(self.sim.data.act.mean())
        # Bending joints past their stops or pressing through the key is not playing.
        reward -= 0.1 * max(0.0, self.sim.peaks["limit_overshoot"] - 0.05) * 10
        return self.observe(), float(reward), self.count >= self.length

    def score(self, policy, seed=10_000):
        """Play once without exploration noise; judge like every other method."""
        seen = self.reset(seed)
        recorder, touch, done = Recorder(self.sim), Touch(self.sim), False
        inner = self.sim.step

        def step(u):
            events = inner(u)
            touch.note()
            return events
        self.sim.step = step
        try:
            total = 0.0
            while not done:
                seen, reward, done = self.step(policy(seen))
                total += reward
        finally:
            self.sim.step = inner
            recorder.close()
        ioi = self.condition.ioi
        return {"return": total, "task": judge(self.condition, self.wanted, self.sim.events, self.sim),
                "effort": recorder.effort(self.wanted[WARMUP] - ioi / 2, self.wanted[-1] + ioi / 2, SCORED),
                "fingers": striking_fingers(self.sim.events, touch.at),
                "physics": self.sim.diagnostics()}


def ppo(seed, steps, report=lambda row: None, ioi=0.2, speed=0.25, batch=4096):
    """Proximal policy optimisation, one environment, Gaussian policy."""
    import torch
    from torch import nn
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    env, rng = RepeatEnv(ioi, speed), np.random.default_rng(seed)

    def network(out, gain):
        layers = [nn.Linear(env.observation_size, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, out)]
        for layer, g in zip(layers[::2], (2 ** 0.5, 2 ** 0.5, gain)):
            nn.init.orthogonal_(layer.weight, g)
            nn.init.zeros_(layer.bias)
        return nn.Sequential(*layers)
    actor, critic = network(env.action_size, 0.01), network(1, 1.0)
    log_sd = nn.Parameter(torch.full((env.action_size,), -0.7))
    weights = [*actor.parameters(), *critic.parameters(), log_sd]
    optimizer = torch.optim.Adam(weights, lr=3e-4)

    def policy(seen):
        with torch.no_grad():
            return actor(torch.from_numpy(seen)).numpy()
    seen, history, began, used, episode, episodes = env.reset(int(rng.integers(1 << 30))), [], time.time(), 0, 0.0, []
    while used < steps:
        store = {k: [] for k in ("seen", "action", "logp", "reward", "done", "value")}
        for _ in range(batch):
            x = torch.from_numpy(seen)
            with torch.no_grad():
                normal = torch.distributions.Normal(actor(x), log_sd.exp())
                action = normal.sample()
                store["logp"].append(float(normal.log_prob(action).sum()))
                store["value"].append(float(critic(x)))
            store["seen"].append(seen)
            store["action"].append(action.numpy())
            seen, reward, done = env.step(action.numpy())
            episode += reward
            store["reward"].append(reward)
            store["done"].append(done)
            if done:
                episodes.append(episode)
                episode, seen = 0.0, env.reset(int(rng.integers(1 << 30)))
        used += batch
        with torch.no_grad():
            following = float(critic(torch.from_numpy(seen)))
        advantage, last = np.zeros(batch, np.float32), 0.0
        for i in reversed(range(batch)):
            alive = 1.0 - store["done"][i]
            delta = store["reward"][i] + 0.99 * following * alive - store["value"][i]
            last = delta + 0.99 * 0.95 * alive * last
            advantage[i], following = last, store["value"][i]
        data = [torch.from_numpy(np.asarray(store[k], np.float32)) for k in ("seen", "action", "logp")]
        target = torch.from_numpy(advantage + np.asarray(store["value"], np.float32))
        adv = torch.from_numpy((advantage - advantage.mean()) / (advantage.std() + 1e-8))
        for group in optimizer.param_groups:
            group["lr"] = 3e-4 * (1 - used / (steps + batch))
        for _ in range(8):
            for index in torch.from_numpy(rng.permutation(batch)).split(256):
                x, a, old = (d[index] for d in data)
                normal = torch.distributions.Normal(actor(x), log_sd.exp())
                ratio = (normal.log_prob(a).sum(1) - old).exp()
                gain = torch.min(ratio * adv[index], ratio.clamp(0.8, 1.2) * adv[index]).mean()
                error = (critic(x)[:, 0] - target[index]).pow(2).mean()
                loss = -gain + 0.5 * error - 1e-3 * log_sd.sum()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(weights, 0.5)
                optimizer.step()
        if len(history) % 10 == 0 or used >= steps:
            row = {"steps": used, "wall_s": time.time() - began, "mean_return": float(np.mean(episodes[-20:]) if episodes else 0),
                   **env.score(policy)}
            seen, episode = env.reset(int(rng.integers(1 << 30))), 0.0
        else:
            row = {"steps": used, "mean_return": float(np.mean(episodes[-20:]) if episodes else 0)}
        history.append(row)
        report(row)
    return history


def refine_jobs(grid_path, budget=3000):
    """Best plans of the grid at two intervals, plus a start that holds the hand still."""
    results = [json.loads(line) for line in Path(grid_path).read_text(encoding="utf-8").splitlines()]
    for ioi in (0.15, 0.2):
        for fingers in ((3,), (2, 3)):
            condition = Condition(fingers, ioi, 0.25)
            plans = [r["sturdy"]["coarse"] for r in results if r["name"] == "grid" and r["sturdy"]
                     and r["condition"]["ioi"] == ioi and r["condition"]["speed"] == 0.25
                     and tuple(r["condition"]["fingers"]) == fingers]
            if plans:
                played = rollout(build(condition), condition, min(plans, key=lambda p: p["cost"])["x"], keep=True)
                yield ("fingers " + "-".join(map(str, fingers)), condition, played["excitations"], played["posture"],
                       played["parameters"]["shift"], budget, 0)
        yield "holding still", Condition((2, 3), ioi, 0.25), None, None, 0.0, budget, 0


if __name__ == "__main__":
    kind, target = sys.argv[1], Path(sys.argv[2])
    if kind == "refine":
        with ProcessPoolExecutor(os.cpu_count()) as pool, target.open("a", encoding="utf-8") as out:
            for result in pool.map(refine, refine_jobs(sys.argv[3])):
                out.write(json.dumps(result) + "\n")
                out.flush()
                print(result["start"], result["ioi"], result["before"]["cost"], "->", result["after"]["cost"],
                      result["after"]["task"].get("feasible"), result["after"].get("fingers"), flush=True)
    elif kind == "ppo":
        seed, steps = int(sys.argv[3]), int(sys.argv[4])

        def show(row):
            if "task" in row:
                print(seed, row["steps"], round(row["mean_return"], 2), row["task"]["missed"], row["task"]["extra"],
                      row["task"]["feasible"], row["fingers"], flush=True)
        history = ppo(seed, steps, show)
        with target.open("a", encoding="utf-8") as out:
            out.write(json.dumps({"method": "ppo", "seed": seed, "steps": steps, "history": history}) + "\n")
    else:
        raise SystemExit(f"unknown method: {kind}")
