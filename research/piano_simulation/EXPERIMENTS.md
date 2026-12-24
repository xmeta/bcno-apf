# Experiments on efficient movement (#228)

Pilots with the models described in [README.md](README.md). They ask what this model finds cheap. They do not show what people do or why, and no plan here is claimed to be the best possible one.

```sh
python study.py grid runs/grid.jsonl            # 90 searches, about 1.5 h on 4 cores
python study.py ablations runs/ablations.jsonl  # 40 searches, about 40 min
python transfer.py                              # after report.py, about 1.5 min
python choice.py runs/choice.jsonl              # 12 searches, about 1 h
python leap.py runs/leap.jsonl                  # 48 searches, about 45 min
python report.py runs                           # tables below, and repetition.json, choice.json and leap.json in reference/
python leap_angles.py runs/leap.jsonl
```

Interrupted searches go on where they stopped. Every result carries a hash of the code, the parameters, the package versions and the budget it was made with, and a file with another hash is refused. The stored repetition results carry the hash of the code they were run with, `da33a8ede404` for the named patterns and `3975e3b51f92` for the free choice. Since then `repetition.py` changed in names and comments, and it no longer accepts a plan whose simulation breaks down after its last note. No stored plan did, and `study.py` and `choice.py` in names and in how they read and stamp their files. Every seed's best plan is in `reference/`.

## Leaps with and without the trunk

The right middle finger strikes G5 and then a second key 0.6 or 0.9 s later. A search picks how the arm shares the way among five joints and, if it may, how far and how early the lumbar spine bends and turns. It never changes the notes, and gets 120 plans per case and seed.

- *Clamped*: something outside the body holds trunk, pelvis and legs, at no cost.
- *Held*: the trunk stays still, but muscles, bench and floor must hold it.
- *Mobile*: the lumbar spine may move.

Effort is the sum of squared activations of all 416 muscles over the plan, in seconds, from inverse dynamics. It grows with the length of the plan, so compare only within a row. The best plan of each search was then played by the feedback controller.

| To key | Distance (cm) | Time (s) | Clamped | Held | Mobile |
| ---: | ---: | ---: | --- | --- | --- |
| 55 | 33 | 0.6 | 3.33 (lacks 51.2 N m) / 3.41 (lacks 49.4 N m) | 10.61 (lacks 52.3 N m) ✗ / 10.72 (lacks 51.6 N m) ✗ | 28.16 (lacks 16.2 N m) ✗ / 19.42 (lacks 14.7 N m) ✗ |
| 55 | 33 | 0.9 | 1.56 | 4.01 ~ | 4.38 ✗ / 4.36 ✗ |
| 91 | 16 | 0.6 | 0.63 | 1.89 ✓ | 2.05 ✓ / 2.19 ✓ |
| 91 | 16 | 0.9 | 0.75 / 0.76 | 2.36 ✓ | 2.52 ~ / 2.54 ✓ |
| 103 | 33 | 0.6 | out of reach (64%) | out of reach (64%) | 4.26 (lacks 1.5 N m) ✗ / 7.92 ✓ |
| 103 | 33 | 0.9 | out of reach (67%) | out of reach (67%) | 3.12 ~ / 3.38 ~ |
| 108 | 40 | 0.6 | out of reach (60%) | out of reach (60%) | 6.45 (lacks 5.1 N m) ✓ / 11.97 ~ |
| 108 | 40 | 0.9 | out of reach (62%) | out of reach (62%) | 4.55 ~ / 3.78 ✗ |

Two seeds each; one entry where they agree. Two questions are kept apart:

- *Is the plan possible for the muscles and supports?* "Lacks" is the largest joint torque that the muscles could not supply. More than 1 N m, or more than 1 N or 1 N m missing in the balance of the whole body on bench and floor, makes a plan impossible. The possible plans leave at most 0.002 N and 0.002 N m of the balance open. Two octaves down in 0.6 s leaves up to 32 N and 34 N m.
- *Did the controller play it?* ✓: both keys once, no other, each within 20 ms and with a key speed within 20% of 0.25 m/s. ~: only the right keys, but too late, too early or too softly. ✗: other keys too. No mark: clamped plans were not played.

Of the 18 possible plans that were played, 8 were played well: seven of the eight one-octave leaps, and one of two seeds two octaves up in 0.6 s. In the other ten the second key came too softly, at 0.10 to 0.20 m/s, and in some also at the wrong time or with a neighbour. One plan that is not possible by the first test was still played well (highest key, 0.6 s): the controller may stray from the plan. So most of the table speaks of plans, and the effort of a plan marked ~ or ✗ is not the effort of a leap as wanted.

- **One octave needs no trunk.** The searches that could use it found nothing cheaper. They came out up to 16% dearer, although keeping still was open to them, so they had not finished. The difference is the error of the search, not a cost of moving.
- **Two octaves up and the highest key need it.** Without the trunk the hand gets 60 to 67% of the way. With it the plans are possible, but only one of them was played well.
- **Haste is paid for by trunk and legs.** Among the plans, two octaves in 0.6 s cost more than twice the effort of 0.9 s. In 0.6 s only one of two seeds found a possible plan.
- **Free support hides most of the effort.** Clamping the trunk leaves out about two thirds of it, even in the leap that needs no trunk movement.
- **Two octaves down was not solved.** In 0.6 s no plan was possible, and in 0.9 s none was played well.

**Trunk angles next to a pianist's.** `leap_angles.py` puts virtual markers on the body and measures the plans with the same function as recorded markers ([upper_body_motion](../upper_body_motion/README.md)). Degrees moved during a leap by the mobile trunk, and the width from the 5th to the 95th percentile of eight performances by one pianist:

| | One octave | Two octaves up, highest key | Two octaves down, 0.9 s | Pianist |
| --- | ---: | ---: | ---: | ---: |
| Forward and backward | 1 to 6 | 2 to 12 | 0 to 2 | 15 to 37 |
| Sideways | 0 to 3 | 8 to 20 | 2 | 11 to 25 |
| Turn against the pelvis | 1 to 5 | 2 to 7 | 3 to 5 | 5 to 11 |

So the plans stay within the size of movement seen in one pianist, and lean to the side the hand goes to. This is a check of plausibility, not a validation: a pianist's whole piece is set beside a single leap, the pieces were different, and expressive movement is in one and not in the other. The markers were not used to tune anything.

Limits: the bench does not move and the pelvis cannot be planned, only one finger plays, the other arm hangs at its keys, the search has nine numbers and the shape of the path is fixed, so a pianist's leap may be cheaper. Efforts are those of the plans, not of the performances.

## Repeated notes with one and with several fingers

The single right hand repeats one key. Six notes are played and the last four scored: each onset within 15% of the interval (8 to 20 ms) and each key speed within 20%, every note sounding once. Five finger patterns, named in the plan, were searched separately with the same budget: 192 plans each, on 12 to 20 numbers such as lift, hold, stiffness and timing per finger. The cost is the error of the notes and then the activation of the 39 muscles. Nothing rewards or punishes changing fingers.

Only a plan that also plays with half the time step counts. In an earlier round 18 of 47 plans failed that test, most of them with several fingers, because the controller's commands chattered. Those results were dropped, the controller was changed (see README), and everything was searched again. This time 2 of 49 failed. Only the eight cheapest plans of a search are tested this way, so for those two a dearer plan that passes may exist. The Pareto fronts in `reference/repetition.json` (`pareto_1ms`) hold all plans that played at 1 ms, most of them untested at half the step.

Activation per note (s x 1000), two seeds at 0.25 m/s:

| IOI (ms) | 2 | 3 | 2-3 | 2-3-4 | 2-3-4-5 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | – | – | – | – | – |
| 75 | – | – | – | – | – |
| 100 | 610 (1/2) | 231 / 443 | – | – | – |
| 150 | 305 / 546 | 196 / 197 | 561 / 498 | – | – |
| 200 | 287 / 368 | 154 / 153 | 431 / 492 | 575 / 607 | – |
| 300 | 358 / 221 | 153 / 163 | 247 / 219 | 657 / 530 | – |
| 500 | 375 / 335 | 183 / 184 | 311 / 320 | 799 / 732 | 1006 / 680 |

One seed at 0.15 m/s:

| IOI (ms) | 2 | 3 | 2-3 | 2-3-4 | 2-3-4-5 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | – | – | – | – | – |
| 150 | 367 | 227 | 450 | 510 | – |
| 200 | 232 | 171 | 516 | 511 | – |
| 300 | 247 | 113 | 234 | 255 | – |

"–": no playable plan found, "(1/2)": found with one of two seeds.

- **No advantage of changing fingers appeared.** The middle finger alone needed the least activation in every case that could be played, and the least positive work and peak finger tension in nearly all.
- **At most a hint about fatigue.** With 0.25 m/s and 300 ms or more, index and middle finger in turn left the busiest muscle slightly less tired after a minute than the middle finger alone (300 ms: 8 and 9% against 10 and 11% of its motor units; 500 ms: 5 and 5% against 6 and 7%). The estimate treats the average load of each muscle as constant (3CC-r model), and the gap is about as large as the gap between seeds.
- **Nothing played 50 or 75 ms**, whatever the pattern. People play repeated notes at such intervals, often by changing fingers, so the model lacks something there: the elbow is fixed, the key has no repetition lever, and one set of numbers describes all strokes of a finger.
- **More fingers are harder to search for.** They have more numbers in the plan and found far fewer playable plans, so their values are further from their best. An advantage of the middle finger alone must be read with this in mind. It is not evidence about people.

**One change at a time**, 150 ms, 0.25 m/s, two seeds, activation x 1000:

| Change | 3 | 2-3 |
| --- | ---: | ---: |
| no enslaving | 177 / 171 | 401 / 453 |
| default | 196 / 197 | 561 / 498 |
| strong enslaving | 281 / 219 | 622 (1/2) |
| no force-velocity | 212 / 204 | 457 (1/2) |
| damped forearm | 207 / 226 | 497 / 513 |
| damped wrist | 245 / 232 | 443 (1/2) |
| hammer stays on key | 315 / 342 | – |
| MyoSim joint damping | 239 / 275 | 560 / 429 |
| minimise work | 191 / 201 | 433 / 447 |
| minimise squared activation | 221 / 236 | 565 (1/2) |

"Damped" joints are not locked: a strong damper (100 N m s/rad) resists them. In the best plans the forearm then turned at most 0.1° instead of up to 0.6°, and the wrist bent at most 0.9° instead of up to 2.3°. Neither moves much to begin with. "Enslaving" is the share of a finger's command that reaches its neighbours. The middle finger alone stayed cheapest under every change. The last two rows were searched for other costs, and by those costs it wins as well. Without the coupling between fingers alternation may get a little cheaper, but far from cheap enough. If the hammer never leaves the key, which makes the key heavy on its way up, alternation was not found at all.

## The same plans at tempos and speeds that were not searched

`transfer.py` plays every kept 0.25 m/s plan at other intervals and key speeds, without searching again. The wanted times and speeds scale with the task, everything else in the plan stays. Entries: plans that play at both time steps, of all plans tried, and the lowest activation (s x 1000) among them.

| IOI (ms) | Speed (m/s) | 2 | 3 | 2-3 | 2-3-4 | 2-3-4-5 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 0.3 | 0 of 1 | 0 of 2 |  |  |  |
| 125 | 0.25 | 0 of 3 | 1 of 4 (316) | 0 of 2 |  |  |
| 150 | 0.2 | 1 of 2 (279) | 2 of 2 (151) | 1 of 2 (534) |  |  |
| 150 | 0.3 | 0 of 2 | 0 of 2 | 0 of 2 |  |  |
| 175 | 0.25 | 1 of 4 (330) | 3 of 4 (161) | 2 of 4 (553) | 0 of 2 |  |
| 200 | 0.2 | 2 of 2 (259) | 2 of 2 (159) | 1 of 2 (457) | 0 of 2 |  |
| 200 | 0.3 | 1 of 2 (375) | 0 of 2 | 0 of 2 | 0 of 2 |  |
| 250 | 0.25 | 2 of 4 (355) | 3 of 4 (164) | 2 of 4 (510) | 1 of 4 (809) |  |
| 300 | 0.2 | 2 of 2 (268) | 2 of 2 (152) | 1 of 2 (230) | 0 of 2 |  |
| 300 | 0.3 | 0 of 2 | 0 of 2 | 0 of 2 | 0 of 2 |  |
| 400 | 0.25 | 2 of 4 (251) | 4 of 4 (169) | 4 of 4 (243) | 2 of 4 (740) | 0 of 2 |
| 500 | 0.2 | 2 of 2 (305) | 2 of 2 (178) | 1 of 2 (296) | 1 of 2 (827) | 0 of 2 |
| 500 | 0.3 | 0 of 2 | 0 of 2 | 1 of 2 (324) | 0 of 2 | 0 of 2 |

- **Tempo carries over about half the time** (27 of 57), better at slow tempos.
- **Softer carries over, louder does not**: 20 of 32 at 0.2 m/s, 2 of 35 at 0.3 m/s. The plans have little strength in reserve.
- **The order of the patterns stays**: wherever a plan of the middle finger alone plays, it is the cheapest. At 0.3 m/s none does, so nothing can be compared there.

## Searches that pick the finger of every note

`choice.py` leaves the pattern open. Each of four notes in a row has one score per finger, and the finger with the highest score plays it, so a search may settle on one finger, on changing fingers or on any mixture. The start is random, and neither the cost nor the start prefers changing. Of the 256 possible patterns only 4 use one finger. Each search plays 960 plans at 0.25 m/s, five times the budget of one named pattern.

| IOI (ms) | Seed | Kept | Activation | Middle finger alone | Playable, one finger | Playable, changing | Best pattern fixed after |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 100 | 0 | – | – | 231 | 0 of 2 | 0 of 958 | 64 |
| 100 | 1 | – | – | 231 | 0 of 1 | 0 of 959 | 192 |
| 100 | 2 | – | – | 231 | 0 of 0 | 0 of 960 | 16 |
| 150 | 0 | 3 | 308 | 196 | 2 of 2 | 186 of 958 | 352 |
| 150 | 1 | 3 | 186 | 196 | 575 of 779 | 0 of 181 | 64 |
| 150 | 2 | – | – | 196 | 0 of 0 | 3 of 960 | 832 |
| 200 | 0 | 4-3 | 329 | 153 | 3 of 16 | 279 of 944 | 80 |
| 200 | 1 | 3-2 | 210 | 153 | 0 of 2 | 238 of 958 | 48 |
| 200 | 2 | 4-2-4-4 | 354 | 153 | 0 of 1 | 286 of 959 | 48 |
| 300 | 0 | 4-4-3-3 | 423 | 153 | 64 of 89 | 420 of 871 | 704 |
| 300 | 1 | 3 | 168 | 153 | 347 of 463 | 142 of 497 | 464 |
| 300 | 2 | 4-4-2-4 | 340 | 153 | 0 of 0 | 363 of 960 | 656 |

Activation is per note (s x 1000). "Middle finger alone" is the better of its two searches above. The two are not searched alike: here every finger has its own delay and speed even if it plays alone, and all fingers' numbers share one search, while the named middle finger has neither and a smaller budget. So the columns stand side by side, and their difference is not the effect of free choice. "Playable" plans play at 1 ms, the kept one also at half the step. Only the eight cheapest playable plans of a search are tried at half the step, so "–" does not exclude that a dearer plan passes. The last column counts the plans after which the pattern of the best plan no longer changed.

- **Changing fingers did appear, but was dear.** Of the 12 searches, 8 kept a playable plan: 5 change fingers and 3 use the middle finger alone. Every plan that changes fingers needs more activation than the middle finger alone, 1.4 to 2.8 times as much.
- **The start decides much.** Nearly every random start changes fingers, since 252 of 256 patterns do. Four of the 8 searches had settled within 80 plans and only tuned that pattern afterwards. The two cheapest results use the middle finger alone, but most searches hardly tried it. So the pattern a search ends with says more about the search than about the hand.
- **At 100 ms no search found a playable plan**, although the middle finger alone can play it. There the searches never got near it: at most two of 960 plans used one finger.

**Known fault of the hand.** MyoSim gives most finger segments a moment of inertia of 1e-4 kg m² and every finger joint as much again. A straight index finger then resists turning at the knuckle with 4.1e-4 kg m². The segments of Wu et al. (2008, doi:10.1016/j.jbiomech.2007.09.025) add up to 0.56e-4, about a seventh. This was found after the searches. When some kept plans were replayed with lighter fingers, none played any more. So every result for repeated notes on this page holds for a hand with far too sluggish fingers and may change. New searches are under way.

**Not done yet:** methods without strokes given in advance (one reinforcement learning run of 600,000 steps played one of six notes and was not followed up), other hand sizes, and chords. Whether changing fingers would *emerge* from a method that reliably finds the cheapest movement is still open. Here it appears by chance, does not pay, and at 50 and 75 ms, where people may need it most, the model cannot play at all.
