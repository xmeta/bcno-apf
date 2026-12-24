# Experiments on efficient movement (#228)

Two pilots with the models described in [README.md](README.md). They ask what this model finds cheap. They do not show what people do or why, and no plan here is claimed to be the best possible one.

```sh
python study.py grid runs/grid.jsonl            # 90 searches, about 1.5 h on 4 cores
python study.py ablations runs/ablations.jsonl  # 40 searches, about 40 min
python leap.py runs/leap.jsonl                  # 48 searches, about 45 min
python report.py runs                           # tables below, and reference/repetition.json and leap.json
python leap_angles.py runs/leap.jsonl
```

Interrupted searches go on where they stopped. Every result carries a hash of the code, the parameters and the budget it was made with, and a file with another hash is refused. The stored repetition results carry the hash of the code they were run with, `47e7be8f3cb7`. Since then `repetition.py` changed in names and comments only. Every seed's best plan is in `reference/`.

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

**Not done yet:** methods that are not told which finger to use (refining the best plans freely, reinforcement learning), tempos and speeds that were not searched, other hand sizes, and chords. So whether changing fingers *emerges* is still open. What is shown is that it does not pay here when it is offered.
