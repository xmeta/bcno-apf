# Experiments on efficient movement (#228)

Pilots with the models described in [README.md](README.md). They ask what this model finds cheap. They do not show what people do or why, and no plan here is claimed to be the best possible one.

```sh
python study.py grid runs/grid.jsonl            # 90 searches, about 1.5 h on 4 cores
python study.py ablations runs/ablations.jsonl  # 60 searches, about 40 min
python study.py sizes runs/sizes.jsonl          # 68 searches, about 1 h
python transfer.py                              # after report.py, about 1.5 min
python choice.py runs/choice.jsonl              # 12 searches, about 1 h
python leap.py runs/leap.jsonl                  # 48 searches, about 45 min
python chord.py runs/chord.jsonl                # 55 cases twice, about 100 min
python passing.py runs/passing.jsonl            # 96 hands, about 3 h on 4 cores
python passing.py runs/passing_manners.jsonl manners   # soft, loud, growing, detached and accented: 40 hands, about 80 min
python report.py runs                           # tables below, and repetition.json, choice.json, leap.json, chord.json, passing.json and passing_manners.json in reference/
python leap_angles.py runs/leap.jsonl
```

Interrupted searches go on where they stopped. Every result carries a hash of the code, the parameters, the package versions and the budget it was made with, and a file with another hash is refused. Every seed's best plan is in `reference/`.

## Leaps with and without the trunk

These numbers replace the earlier ones. The first were made with MyoSim's sluggish fingers and let the arm pass through the trunk; the last before these with its stiff knuckles and short little-finger muscles (see README), which changed little here.

The right middle finger strikes G5 and then a second key 0.6 or 0.9 s later. A search picks how the arm shares the way among five joints and, if it may, how far and how early the lumbar spine bends and turns. It never changes the notes, and gets 120 plans per case and seed.

- *Clamped*: something outside the body holds trunk, pelvis and legs, at no cost.
- *Held*: the trunk stays still, but muscles, bench and floor must hold it.
- *Mobile*: the lumbar spine may move.

Effort is the sum of squared activations of all 416 muscles over the plan, in seconds, from inverse dynamics. It grows with the length of the plan, so compare only within a row.

| To key | Distance (cm) | Time (s) | Clamped | Held | Mobile |
| ---: | ---: | ---: | --- | --- | --- |
| 55 | 33 | 0.6 | 3.23 (lacks 54.2 N m, arm 8.2 mm into the body) / 3.18 (lacks 52.4 N m, arm 8.5 mm into the body) | 10.61 (lacks 54.2 N m, arm 8.2 mm into the body, balance off by 8.4 N, balance off by 13.3 N m) / 11.14 (lacks 52.4 N m, arm 8.5 mm into the body, balance off by 7.8 N, balance off by 12.4 N m) | 26.05 (lacks 21.2 N m, balance off by 16.0 N, balance off by 15.7 N m) / 23.30 (lacks 9.3 N m, balance off by 32.6 N, balance off by 33.2 N m) |
| 55 | 33 | 0.9 | 2.13 (lacks 4.4 N m) / 1.91 (lacks 2.3 N m, arm 2.2 mm into the body) | 4.83 (lacks 5.0 N m) / 4.69 (lacks 3.9 N m) | 4.39 / 4.61 |
| 91 | 16 | 0.6 | 0.51 | 1.80 | 2.29 / 2.21 |
| 91 | 16 | 0.9 | 0.60 / 0.61 | 2.25 / 2.24 | 2.37 / 2.17 |
| 103 | 33 | 0.6 | out of reach (63%) | out of reach (63%) | 8.98 / 9.68 |
| 103 | 33 | 0.9 | out of reach (66%) | out of reach (66%) | 3.22 / 3.23 |
| 108 | 40 | 0.6 | out of reach (59%) | out of reach (59%) | 8.18 / 7.24 (lacks 7.4 N m) |
| 108 | 40 | 0.9 | out of reach (60%) | out of reach (60%) | 4.18 / 3.99 |

Two seeds each; one entry where they agree. Brackets name every limit that a plan breaks. A plan counts as possible for this model if

- the muscles lack at most 1 N m at any joint, and no joint is planned more than 0.02 rad beyond its range,
- the balance of the whole body on bench and floor is off by at most 1 N and 1 N m (the possible plans stay below 0.001), and
- no contact between two parts of the body is deeper than 1 mm. This sees only the pairs of simple shapes for which MuJoCo computes contacts here: upper arms and forearms with the torso and with each other, forearms with the legs, and leg with leg. A hand, for instance, may pass through the trunk unnoticed. Plans are looked at every 10 ms.

The controller then played the plans of the free body. It may stray from a plan, so the performance is judged by itself, from every state of the simulation, 1 ms apart, the first and the last included:

| To key | Time (s) | Trunk | Plan possible | Notes | Into the body (mm) | Beyond a joint limit (rad) | Accepted |
| ---: | ---: | --- | --- | :---: | ---: | ---: | --- |
| 55 | 0.6 | held | no | ✗ | 5.0 ! | 0.03 | no |
| 55 | 0.6 | held | no | ✗ | 5.0 ! | 0.04 | no |
| 55 | 0.6 | mobile | no | ✗ | 0.0 | 0.11 ! | no |
| 55 | 0.6 | mobile | no | ✗ | 0.0 | 0.07 ! | no |
| 55 | 0.9 | held | no | ~ | 0.6 | 0.02 | no |
| 55 | 0.9 | held | no | ✗ | 0.8 | 0.03 | no |
| 55 | 0.9 | mobile | yes | ✗ | 0.0 | 0.01 | no |
| 55 | 0.9 | mobile | yes | ✗ | 0.0 | 0.02 | no |
| 91 | 0.6 | held | yes | ✓ | 0.0 | 0.02 | yes |
| 91 | 0.6 | mobile | yes | ✓ | 0.0 | 0.02 | yes |
| 91 | 0.6 | mobile | yes | ✓ | 0.0 | 0.01 | yes |
| 91 | 0.9 | held | yes | ✓ | 0.0 | 0.02 | yes |
| 91 | 0.9 | mobile | yes | ✓ | 0.0 | 0.02 | yes |
| 91 | 0.9 | mobile | yes | ✓ | 0.0 | 0.01 | yes |
| 103 | 0.6 | mobile | yes | ✗ | 0.0 | 0.02 | no |
| 103 | 0.6 | mobile | yes | ✗ | 0.0 | 0.05 | no |
| 103 | 0.9 | mobile | yes | ✓ | 0.0 | 0.01 | yes |
| 103 | 0.9 | mobile | yes | ~ | 0.0 | 0.01 | no |
| 108 | 0.6 | mobile | yes | ✗ | 0.0 | 0.02 | no |
| 108 | 0.6 | mobile | no | ✗ | 0.0 | 0.06 ! | no |
| 108 | 0.9 | mobile | yes | ~ | 0.0 | 0.01 | no |
| 108 | 0.9 | mobile | yes | ✗ | 0.0 | 0.01 | no |

One line where both seeds agree. *Notes*: ✓ both keys once, no other, each within 20 ms and with a key speed within 20% of 0.25 m/s; ~ only the right keys, but too late, too early or too softly; ✗ other keys too. They say nothing about the body. *Into the body* is the deepest contact as defined above (limit 1 mm). *Beyond a joint limit* is the worst of the joints that move by themselves; those that follow another one, such as each of the five lumbar joints, are not looked at one by one (limit 0.05 rad as for the repeated notes, more than for plans because the limits of the simulated joints are springs). "!" marks what is over a limit. *Accepted* needs all of it: a possible plan, the right notes and a body within its limits.

Of 24 performances, 17 came from possible plans, 9 had the right notes, and the same 9 are accepted: all eight one-octave leaps, and one of two seeds two octaves up in 0.9 s. The effort of a plan that is not accepted is not the effort of a leap as wanted.

What follows holds for this model, these nine numbers per plan and 120 plans per search. That a search found nothing does not show that nothing exists.

- **One octave was played without trunk movement.** The searches that could use the trunk came out between 3% cheaper and 27% dearer than keeping still, which was open to them too. That is the error of the search, not a cost or a gain of moving.
- **Two octaves up and to the highest key, plans were found only with trunk movement.** With the trunk still, the hand got 59 to 66% of the way in every plan tried. With it, seven of eight searches found a possible plan, but only one of these was accepted when played.
- **Haste is paid for by trunk and legs.** Two octaves up took about three times the effort in 0.6 s as in 0.9 s, and the highest key twice, in the one possible plan of two searches. None of these fast ones was played cleanly.
- **Free support hides most of the effort.** Clamping the trunk leaves out almost three quarters of it, even in the leap that was played without trunk movement.
- **Two octaves down, feasible plans were found only with a moving trunk.** With the trunk still, every plan found lacked torque, and most also pushed the upper arm 2 to 9 mm into the body. With a mobile trunk both searches found a possible plan for 0.9 s, but a neighbouring key sounded when it was played. For 0.6 s no feasible plan was found.

**Trunk angles next to a pianist's.** `leap_angles.py` puts virtual markers on the body and measures the plans with the same function as recorded markers ([upper_body_motion](../upper_body_motion/README.md)). Degrees moved during a leap by the mobile trunk, and the width from the 5th to the 95th percentile of eight performances by one pianist:

| | One octave | Two octaves up, highest key | Two octaves down, 0.9 s | Pianist |
| --- | ---: | ---: | ---: | ---: |
| Forward and backward | 1 to 5 | 1 to 11 | 0 to 3 | 15 to 37 |
| Sideways | 0 to 5 | 1 to 16 | 3 to 7 | 11 to 25 |
| Turn against the pelvis | 1 to 2 | 2 to 11 | 3 to 8 | 5 to 11 |

So the plans stay within the size of movement seen in one pianist, and lean to the side the hand goes to. This is a check of plausibility, not a validation: a pianist's whole piece is set beside a single leap, the pieces were different, and expressive movement is in one and not in the other. The markers were not used to tune anything.

Limits: the bench does not move and the pelvis cannot be planned, only one finger plays, the other arm hangs at its keys, the search has nine numbers and the shape of the path is fixed, so a pianist's leap may be cheaper. Efforts are those of the plans, not of the performances.

## Chords with every set of fingers

The whole body plays six chords of the right hand with every set of fingers that does not cross: 55 cases. Nothing tells the model which fingers people use, and no set is preferred. All notes should sound at 0.3 s with a key speed of 0.25 m/s, and every key should come up at 0.48 s.

**Starts.** Every set starts six times: once with the usual hand and five times with a hand that has room beside the neighbour keys. For these, `posture.py` draws 3,000 hands (how the hand is tilted, where it is along the keyboard, how thumb and little finger are bent, where on its key each tip goes down) and presses their keys to the bottom, by geometry alone. Of the 100 hands with the most room, more than 2 mm counting as 2 mm, it takes the five that need the least muscle activity to press with 2 N per finger and that differ from each other. The whole search was done twice, with hands drawn anew.

**Tries.** From each start it is played six times. After each try the wanted onset, speed and time to go up of every finger are corrected by what its key did, and a finger that sounded a neighbour of its key goes down 3 mm further from it. A start ends early if the hand cannot get to its keys or stay over them.

**What counts.** The notes and the body are judged apart, and a try must pass both:

- *Notes:* all of them once and no other, each within 5 ms and 10% of the wanted speed, and each key let go within 25 ms of the wanted time. So all tries that count sound nearly the same for nearly as long.
- *Body, in every state from the first to the last:* no joint of the whole body that moves by itself more than 0.05 rad beyond its range, no part more than 1 mm inside another, no finger more than 3 mm inside a key. As with the leaps, only the pairs of parts that MyoSim lists for contact are seen. A value that is not a number fails.

**Finer time step.** All tries that count are then played again with half the time step, in the order of their effort, whichever start they come from, until one passes. For that the notes get wider limits (20 ms, 20%, 50 ms) and the body the same ones. This one is ranked, by its effort at the usual step. No cheaper try that counted is left untested; dearer ones are. The replays go on until one also passes within the narrow limits, to show how much the wider ones matter. `reference/chord.json` keeps every replay, the failed ones too.

Arm effort is the sum of squared activations over 0.65 s, in seconds, of 47 muscles: those with their longest lever at the right arm or hand in the model's zero posture. They are the same in every case. The other columns belong to the cheaper of the two searches.

| Chord | Fingers | Tries that count | Arm effort, first and second search | The same at half the time step | Held to the same limits there | Whole-body effort | Muscle work + / − (J) | Failed at half the time step |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C E G | 1-4-5 | 37 of 72 | 0.17 / 0.12 | 0.17 / 0.12 | 0.17 / 0.12 | 1.37 | 0.27 / 0.23 |  |
| C E G | 2-4-5 | 22 of 72 | 0.13 / 0.16 | 0.13 / 0.16 | 0.13 / 0.16 | 1.41 | 0.23 / 0.18 |  |
| C E G | 1-3-5 | 32 of 72 | 0.15 / 0.16 | 0.15 / 0.16 | 0.15 / 0.16 | 1.49 | 0.34 / 0.31 |  |
| C E G | 1-2-5 | 34 of 58 | 0.19 / 0.16 | 0.19 / 0.16 | 0.19 / 0.16 | 1.60 | 0.31 / 0.28 |  |
| C E G | 1-2-3 | 8 of 31 | 0.21 / – | 0.21 / – | 0.21 / – | 1.45 | 0.31 / 0.27 |  |
| C E G | 2-3-5 | 10 of 72 | – / 0.22 | – / 0.22 | – / 0.22 | 1.57 | 0.24 / 0.20 |  |
| C E G | 1-2-4 | 38 of 66 | 0.24 / 0.24 | 0.24 / 0.24 | 0.24 / 0.24 | 1.51 | 0.31 / 0.27 |  |
| C E G | 3-4-5 | 36 of 72 | 0.38 / 0.27 | 0.38 / 0.27 | 0.38 / 0.27 | 1.65 | 0.29 / 0.26 |  |
| C E G | 1-3-4 | 24 of 60 | 0.42 / 0.29 | 0.42 / 0.29 | 0.42 / 0.29 | 1.67 | 0.30 / 0.29 |  |
| C E G | 2-3-4 | 13 of 66 | 0.31 / 0.31 | 0.32 / 0.32 | 0.31 / 0.31 | 1.46 | 0.21 / 0.17 |  |
| E G C | 1-3-5 | 34 of 72 | 0.17 / 0.22 | 0.17 / 0.21 | 0.17 / 0.22 | 1.45 | 0.28 / 0.25 |  |
| E G C | 1-2-3 | 6 of 27 | – / 0.19 | – / 0.19 | – / 0.19 | 1.42 | 0.36 / 0.30 |  |
| E G C | 1-2-5 | 26 of 66 | 0.21 / 0.26 | 0.20 / 0.26 | 0.21 / 0.26 | 1.65 | 0.32 / 0.28 |  |
| E G C | 1-4-5 | 24 of 72 | 0.23 / 0.27 | 0.23 / 0.27 | 0.29 / 0.27 | 1.74 | 0.51 / 0.42 |  |
| E G C | 3-4-5 | 27 of 72 | 0.25 / 0.25 | 0.25 / 0.24 | 0.25 / 0.25 | 1.44 | 0.25 / 0.20 |  |
| E G C | 1-2-4 | 28 of 72 | 0.27 / 0.28 | 0.27 / 0.27 | 0.27 / 0.28 | 1.50 | 0.32 / 0.27 |  |
| E G C | 2-4-5 | 11 of 72 | 0.48 / 0.34 | 0.48 / 0.34 | 0.48 / 0.34 | 1.77 | 0.30 / 0.24 |  |
| E G C | 2-3-4 | 8 of 61 | 0.40 / 0.40 | 0.40 / 0.40 | 0.40 / 0.40 | 1.65 | 0.29 / 0.22 |  |
| E G C | 1-3-4 | 25 of 60 | 0.45 / 0.43 | 0.45 / 0.43 | 0.45 / 0.43 | 1.71 | 0.33 / 0.29 |  |
| E G C | 2-3-5 | 0 of 72 | – (release) | | | | | |
| G C E | 1-4-5 | 24 of 72 | 0.15 / 0.25 | 0.15 / 0.25 | 0.15 / 0.25 | 1.55 | 0.32 / 0.27 |  |
| G C E | 1-3-5 | 29 of 72 | 0.25 / 0.21 | 0.25 / 0.21 | 0.25 / 0.21 | 1.61 | 0.32 / 0.27 |  |
| G C E | 1-2-3 | 14 of 44 | 0.22 / 0.22 | 0.22 / 0.52 | 0.22 / 0.22 | 1.50 | 0.30 / 0.25 |  |
| G C E | 3-4-5 | 8 of 51 | 0.39 / 0.25 | 0.38 / 0.25 | 0.39 / 0.25 | 1.54 | 0.30 / 0.25 |  |
| G C E | 1-2-5 | 11 of 49 | 1.08 / 0.29 | 0.56 / 0.64 | – / – | 2.20 | 0.40 / 0.34 | 2 |
| G C E | 1-3-4 | 36 of 72 | 0.32 / 0.35 | 0.30 / 0.35 | 0.32 / 0.35 | 1.59 | 0.37 / 0.31 |  |
| G C E | 1-2-4 | 10 of 28 | 0.46 / 0.68 | 0.46 / 0.69 | 0.46 / 0.68 | 1.95 | 0.34 / 0.31 |  |
| G C E | 2-4-5 | 2 of 72 | 0.66 / – | 0.64 / – | 0.66 / – | 2.26 | 0.49 / 0.36 |  |
| G C E | 2-3-4 | 7 of 72 | 0.68 / 1.28 | 0.67 / 1.23 | 0.68 / 1.33 | 2.05 | 0.41 / 0.34 |  |
| G C E | 2-3-5 | 1 of 72 | – (only with the coarser time step) | | | | | 1 |
| D F# A | 1-3-5 | 53 of 72 | 0.14 / 0.11 | 0.14 / 0.10 | 0.14 / 0.11 | 1.34 | 0.23 / 0.21 |  |
| D F# A | 1-2-5 | 54 of 72 | 0.13 / 0.23 | 0.13 / 0.23 | 0.13 / 0.23 | 1.35 | 0.24 / 0.20 |  |
| D F# A | 1-4-5 | 49 of 72 | 0.19 / 0.17 | 0.19 / 0.17 | 0.19 / 0.17 | 1.49 | 0.24 / 0.22 |  |
| D F# A | 2-3-5 | 35 of 72 | 0.17 / 0.21 | 0.17 / 0.21 | 0.17 / 0.21 | 1.58 | 0.29 / 0.25 |  |
| D F# A | 1-2-3 | 23 of 72 | 0.19 / 0.18 | 0.19 / 0.18 | 0.19 / 0.18 | 1.41 | 0.28 / 0.24 |  |
| D F# A | 1-3-4 | 45 of 72 | 0.26 / 0.28 | 0.26 / 0.28 | 0.26 / 0.28 | 1.85 | 0.31 / 0.31 |  |
| D F# A | 2-3-4 | 18 of 68 | 0.28 / 0.28 | 0.28 / 0.28 | 0.28 / 0.28 | 1.85 | 0.31 / 0.28 |  |
| D F# A | 1-2-4 | 27 of 72 | 0.28 / 0.37 | 0.27 / 0.37 | 0.28 / 0.37 | 1.68 | 0.32 / 0.30 |  |
| D F# A | 2-4-5 | 22 of 72 | 0.35 / 0.35 | 0.33 / 0.33 | 0.35 / 0.35 | 1.94 | 0.28 / 0.24 | 1 |
| D F# A | 3-4-5 | 36 of 72 | 0.36 / 0.44 | 0.36 / 0.43 | 0.36 / 0.44 | 2.10 | 0.32 / 0.25 |  |
| C E G Bb | 1-2-4-5 | 23 of 72 | 0.21 / 0.21 | 0.21 / 0.21 | 0.21 / 0.21 | 1.60 | 0.39 / 0.29 |  |
| C E G Bb | 1-3-4-5 | 14 of 60 | 0.24 / 0.24 | 0.24 / 0.24 | 0.24 / 0.24 | 1.69 | 0.37 / 0.31 |  |
| C E G Bb | 1-2-3-5 | 15 of 70 | 0.30 / 0.30 | 0.30 / 0.30 | 0.30 / 0.30 | 1.87 | 0.39 / 0.32 |  |
| C E G Bb | 1-2-3-4 | 4 of 57 | – / 0.31 | – / 0.31 | – / 0.31 | 1.72 | 0.41 / 0.34 |  |
| C E G Bb | 2-3-4-5 | 1 of 42 | 0.33 / – | 0.33 / – | 0.33 / – | 1.85 | 0.32 / 0.27 |  |
| C C | 1-5 | 7 of 72 | 0.30 / 0.53 | 0.30 / 0.52 | 0.31 / 0.53 | 2.13 | 0.45 / 0.40 |  |
| C C | 1-2 | 0 of 1 | – (missed notes, extra notes, time, speed, release) | | | | | |
| C C | 1-3 | 0 of 23 | – (extra notes, time, speed) | | | | | |
| C C | 1-4 | 0 of 42 | – (time, speed) | | | | | |
| C C | 2-3 | 0 of 0 | – (out of reach) | | | | | |
| C C | 2-4 | 0 of 8 | – (extra notes, time, speed, release) | | | | | |
| C C | 2-5 | 0 of 22 | – (extra notes) | | | | | |
| C C | 3-4 | 0 of 0 | – (out of reach) | | | | | |
| C C | 3-5 | 0 of 0 | – (out of reach) | | | | | |
| C C | 4-5 | 0 of 0 | – (out of reach) | | | | | |

"–" in the effort columns: no try of that search passed at both time steps; in brackets, what was wrong in the closest one. "Held to the same limits there" is the effort, at the usual step, of the cheapest try that passes the narrow limits at both.

Next to a teaching page ([Piano Guide Lessons](https://pianoguidelessons.com/?p=4136)), looked up after the first round of searches and not used to tune anything:

| Chord | Taught | The model: least effort in the first / second search |
| --- | --- | --- |
| C E G, root position | 1-3-5 | 2-4-5 / 1-4-5; 1-3-5 is second in both |
| E G C, first inversion | 1-2-5 | 1-3-5 / 1-2-3; 1-2-5 is second / fourth |
| G C E, second inversion | 1-3-5 | 1-4-5 / 1-3-5; 1-3-5 is third in the first search |
| D F# A, root position | 1-3-5 | 1-2-5 / 1-3-5; 1-3-5 is second in the first search |

- **The octave is played, and only with 1 and 5.** Of ten pairs of fingers this one alone succeeded, in both searches. It is still the hardest chord: 7 of 72 tries counted.
- **All chords can be played, most of them with most sets of fingers.** The seventh chord counted with all five sets; 1-2-4-5 took least in both searches.
- **Which triad fingering is cheapest is not settled.** The two searches name different winners for all four triads. The same fingers cost 1.2 times as much in one search as in the other (median; up to 3.8 times), and the leading sets lie closer together than that. The taught fingers took 1.0 to 1.6 times the effort of the cheapest set, so they are neither clearly ahead nor far behind. 1-3-5 is the only set among the three cheapest in all eight searches. That 2-3-4 and 1-3-4 cost more is clearer: at least twice as much as the cheapest set in 15 of 16 comparisons.
- **What was published before in this pull request is withdrawn.** There 1-3-5 seemed to lead in root position, the taught inversions seemed to fail and wide chords were not played. That hand had little-finger muscles with far too short fibres and knuckles that could not spread (see README), started in only two postures, and tries whose keys all came up equally early or late were let through.

**The finer time step and its limits.** None of the choices behind the finer time step changes which set is cheapest, in either search of any chord.

- *Effort there:* 79 of the 82 ranked tries take within 10% of the same effort at half the step. The other three, all G C E, do not: 1-2-3 takes 0.52 instead of 0.22 in the second search, and 1-2-5 takes 0.56 instead of 1.08 and 0.64 instead of 0.29. Their efforts are not to be trusted.
- *The narrow limits there:* 77 of the 82 pass these as well. In three searches a dearer try had to take over (E G C with 1-4-5, G C E with 2-3-4, C C with 1-5), and G C E with 1-2-5 has none left in either search.

**The time at which keys are let go.** The rule changed twice: 20 ms and then 50 ms between the first and the last key, now 25 ms from the wanted time for each. The number of tries of this run that count under each rule, with all other rules unchanged:

| Chord | Each within 10 ms | Each within 25 ms (used) | Each within 50 ms | All within 50 ms of each other |
| --- | ---: | ---: | ---: | ---: |
| C E G | 229 | 254 | 273 | 272 |
| E G C | 179 | 189 | 193 | 193 |
| G C E | 134 | 142 | 147 | 145 |
| D F# A | 354 | 362 | 368 | 365 |
| C E G Bb | 54 | 57 | 57 | 57 |
| C C | 6 | 7 | 7 | 7 |
| Together | 956 | 1,011 | 1,045 | 1,039 |

The four cheapest sets of each chord are the same under all four rules. Two sets for G C E have no try within 10 ms.

Limits: one loudness, one tempo, chords from rest, one hand at one place for each chord, no pedal. "No try counted" means that these tries did not find a way, not that there is none. The inversions lie further right than the root position, so the efforts of different chords should not be compared. Together 3,076 performances at the usual time step and 98 at half of it, of which 4 failed; about 6 hours on one core.

## The thumb passes under the hand

The right hand plays white keys going up: six notes with 1-2-3-1-2-3, a whole octave with 1-2-3-1-2-3-4-5, and seven notes with 1-2-3-4-1-2-3, where the thumb passes after the ring finger. The fingers are given here. This asks whether the model can do it, not whether it is the best way or whether people can.

**Tries.** For each tempo eight hands go down on slightly different places of their keys: the first where `placement` puts them, the others up to 1 mm away, drawn at random. Each plays four times, and after each try the wanted onset, speed and release of every finger are corrected by what its key did.

**The plan is checked in every posture**, one per 2 ms, not only in those that were worked on. A tip may be 0.5 mm off its place, the thumb 0.5 mm nearer to a finger than the 4 mm asked for, a joint 0.002 rad beyond its range, an idle finger 0.5 mm below the height that it has to keep. None failed here.

**What counts.** Three things are judged apart, and a try must pass all three, at the usual time step and again at half of it:

- *Notes:* all of them once and no other, each within 20 ms of its time and 20% of the key speed wanted for it, and each key let go within 50 ms of the time wanted for it. Unless a manner is named, all want 0.25 m/s and to be held until the next note, the last one until another would have come.
- *Thumb:* it touches no other finger, that is, more than 0 mm lie between their shapes at every step.
- *Body:* the same limits as for the chords. The 1 mm that parts of the body may overlap there is not granted to the thumb.

**What these limits are.** They are fixed so that versions can be compared, and say nothing about other ways of playing:

- *Time, speed and release* are judged against what is wanted of each note (`Wanted` in `passing.py`). 20 ms are 7% of the time from note to note at 0.3 s and 3% at 0.6 s, and the margins stay the same for every manner. A key held on into the next note has not been tried. The key is judged by its own movement and no pedal is used, so nothing is said about how long a note is heard. A note counts when the hammer lets off, which does not show that a very slow one would sound.
- *0.05 rad beyond a joint's range* is an assumption, not measured on people, and the same for every joint. It is there because the simulator's joint limits are springs that give way under load, by 0.05 rad at about 0.07 N m in the end joints here. The 0.002 rad for the plan is something else: how exactly the search for postures has to meet the range, with no forces at work.
- *1 mm of overlap* is an assumption too. The shapes are stiff and stand for skin and bone together, so it does not tell soft tissue that gives way from an error of the contact.

**The tendons that straighten the fingers are split in two here** (`extensor.py`), which needs steps of 0.5 ms instead of 1 ms; half of that is 0.25 ms. In MyoSim one tendon runs to the end of each finger, so whatever lifts a finger also pulls its end joint straight. In a hand the slip to the end joint goes slack once the middle joint bends (after the finger model of [Leijnse 1997](https://repub.eur.nl/pub/61369/1-s2.0-S002192909700095X-main.pdf)). Every try that counts was played again at half the step.

| Passage | From note to note (s) | Tries | Only the right keys | Notes right | and the thumb touches nothing | and the body within its limits | also at half the time step | within all limits in the last version | Hands with right notes and a thumb that touches nothing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C D E F G A B C | 0.3 | 32 | 32 | 32 | 32 | 32 | 31 | 28 | 8 of 8 |
| C D E F G A B C | 0.4 | 32 | 32 | 32 | 32 | 32 | 32 | 32 | 8 of 8 |
| C D E F G A B C | 0.5 | 32 | 32 | 32 | 32 | 32 | 32 | 32 | 8 of 8 |
| G A B C D E F G | 0.5 | 32 | 32 | 32 | 32 | 32 | 32 | 29 | 8 of 8 |
| C D E F G A | 0.3 | 32 | 32 | 21 | 21 | 21 | 19 | 14 | 8 of 8 |
| C D E F G A | 0.4 | 32 | 32 | 9 | 9 | 9 | 9 | 13 | 8 of 8 |
| C D E F G A | 0.5 | 32 | 32 | 20 | 20 | 20 | 20 | 16 | 8 of 8 |
| C D E F G A | 0.6 | 32 | 32 | 11 | 11 | 11 | 11 | 10 | 8 of 8 |
| G A B C D E | 0.5 | 32 | 31 | 18 | 18 | 18 | 18 | 18 | 8 of 8 |
| C D E F G A B | 0.4 | 32 | 32 | 26 | 26 | 26 | 26 | 28 | 8 of 8 |
| C D E F G A B | 0.5 | 32 | 32 | 19 | 19 | 19 | 19 | 22 | 8 of 8 |
| G A B C D E F | 0.5 | 32 | 32 | 25 | 25 | 25 | 25 | 24 | 8 of 8 |

**277 of 384 tries passed everything**, 274 of them also at half the step, and every one of the 96 hands has a try that passed at both steps. The last version (`reference/passing_split.json`) had 266, 263 and 92. No joint went further than 0.044 rad beyond its range. No limit was changed. It is not better in everything: the six notes at 0.4 s went from 13 to 9 and the seven notes from C from 28 to 26 and from 22 to 19, and in one try, the first of its hand in G A B C D E, a wrong key sounded, which none of the 384 did before.

**What changed since the last version** is where fingers go down (`placement`), found by looking at which fingers touched which keys. All of it together was compared, not one change at a time, and no change was tried on passages that had not been looked at.

- The second thumb goes down 4 mm instead of 2 mm to the right of the middle of its key. On F it had held down E as well.
- The middle and ring fingers go down 6 and 10 mm nearer to the player, in front of the black keys, once no thumb has to pass under them any more. Between two black keys there are about 15 mm, and a fingertip here is 14 mm wide.
- All fingers but the thumb keep 2.5 mm clear of the white key on the left too, not only of the one on the right. The little finger on C had also rested on B. A finger under which a thumb still has to pass is left out: the hand leans to the right over the thumb, and the ring finger on F sounded G as well when it kept clear of E (in 6 of 32 tries of a run that was stopped for this).

**Fingers on keys where they have no note** are now recorded (`strays`): each finger and key, only for the time in which that finger has no note there. A finger may be on a key from 0.1 s before its note is wanted, to get ready, until 0.1 s after the key should be let go: a key may come up 50 ms late, and the finger still has to leave it (`allowed`). So its own key counts too at any other time, and a finger that only waits over a key has none there. The two margins are choices of ours, made before these numbers were known. Added up by the step are the time of all touches and, apart from it, the time in which the finger presses down with 0.54 N or more, the weight that sinks the heaviest key. The touches are reported apart and are no reason for a try to fail, as before, as long as no wrong key sounds.

All 384 tries, the same hands and tries before and now. The last version was played again with these measurements, and onsets, releases and effort came out the same to the last digit in every try:

| Pressing with 0.54 N or more, no note there | Last version | Now |
| --- | ---: | ---: |
| Tries with such a press | 372 | 376 |
| Seconds per try, all fingers added, mean | 0.058 | 0.031 |
| – on a key that the finger never plays | 0.055 | 0.027 |
| – on its own key at another time | 0.003 | 0.004 |
| – the octaves from C (96 tries) | 0.113 | 0.020 |
| – the octave from G (32) | 0.064 | 0.048 |
| – the six and seven notes (256) | 0.037 | 0.032 |
| Longest for one finger and key in a try (s) | 0.17 | 0.08 |
| Largest force down (N) | 5.3 | 4.8 |
| Seconds per try, touches of any force | 0.561 | 0.331 |

So fingers press on other keys for less time in the octaves from C, and hardly less in the shorter passages. Pressing got shorter in 285 tries and longer in 89. It is not gone: nearly every try still has a short press, mostly by the thumb on its way under the hand. Taken over the last tries only, or over those that passed, the picture is the same (0.060 and 0.033 s; 0.068 and 0.030 s). `report.stray_table` prints it for each passage. It counts all tries, those that broke off with an error and those that were measured, and gives N/A where none was measured. A try that broke off has no contacts to add up, so a mean over the measured tries leaves out what may have been the worst ones. It would flatter a version in which more tries break off, so the numbers of tries belong with every mean. Here that plays no part: all 384 tries were measured in both versions, and so were all 160 of the manners below.

An earlier form of this table added up the whole time of every touch that had at some moment reached 0.54 N, and left out a finger's own keys at all times. Its numbers are withdrawn.

**Other manners.** The octave from C at 0.4 s, 32 tries each. The margins are the same as above, around the speed and the end wanted for each note (`reference/passing_manners.json`):

| Manner | Speed wanted (m/s) | Held for | Only the right keys | Everything passed | also at half the time step | Hands that have such a try |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| even, from the table above | 0.25 | the whole step | 32 | 32 | 32 | 8 of 8 |
| soft | 0.15 | the whole step | 32 | 18 | 18 | 8 of 8 |
| growing | from 0.15 to 0.4 | the whole step | 32 | 24 | 24 | 8 of 8 |
| accented | 0.35 and 0.2 by turns | 60% and the whole step by turns | 32 | 24 | 22 | 8 of 8 |
| detached | 0.25 | 60% of the step | 25 | 15 | 15 | 6 of 8 |
| loud | 0.4 | the whole step | 32 | 21 | 18 | 8 of 8 |

- *Presses where a finger has no note* last 0.016 s (loud), 0.030 s (growing), 0.076 s (detached), 0.079 s (accented) and 0.115 s (soft) per try on average, against 0.015 s for the even one. With soft notes most of it is a finger on its own key at another time.
- *Loud* was not found at first (`reference/passing_manners_stopping.json`, the same hands and tries): none of 32 tries passed, and in 7 a wrong or a second key sounded. The second thumb, just passed under, reached 0.24 to 0.35 m/s though it was asked for up to 0.5. Every finger was planned to come to rest on its key and then to take it along, and from rest this thumb was still too slow at the let-off. Now a finger that has just come to its key goes on into it without that stop, the more so the louder the note (`momentum`: not at all up to 0.25 m/s, up to half of the time to the let-off at 0.4). How loud is the speed that the note should have, not the one that a try asks for, which is corrected from try to try. The thumb reaches 0.31 to 0.35 m/s, and all eight hands pass in their third and fourth try. What still fails is speed alone, in the first two tries. The effort, as the mean over all tries, went from 3.96 to 3.51.
- This was worked out on the first four of the eight hands of the loud passage, where 10 of 16 tries passed. On the other four, 11 of 16 did. It is the same passage, though, so it is no test on other music.
- *First tried for every note*, soft ones too: loud passed as often (21), but soft fell from 18 to 13, and the even octaves that were played before the run was stopped (0.3, 0.4 and half of 0.5 s) from 80 of 80 to 60, because the first try of each hand came out too loud. Detached rose from 15 to 21. The rule that it is only for loud notes was made after seeing this.
- Soft and detached came out the same to the last digit as before, as nothing changes for them. Nor does it for the even passages above: their table was made before this change, and one hand of each of the twelve cases was played again, with the same result to the last digit. The manners were played with revision `558c7081ba1d`. Later `play` was changed only for a caller that asks for speeds without saying what is wanted, which these tries always say; the eight hands with loud notes, played once more after that, came out the same to the last digit. Growing and accented have some louder notes: as many tries passed (24 each), and for accented one less at half the step.
- *Detached* failed in two hands because B sounded a second time while the little finger was on C, and in the first try of two hands the thumb went 12 mm into a finger.
- The first try of every hand failed in all these manners but loud, where two passed. They need the corrections, and the placement was chosen by looking at the first of the eight hands.

**Going down.** The same keys and fingers in the other direction (`python passing.py OUT.jsonl down`, `reference/passing_down.json`): the thumb holds its key while the middle or ring finger goes over it. This is a first version. The octaves are far less sure than going up, 19 of 127 tries against 128 of 128. The six notes are 55 of 158 against 79 of 160, with more tries that passed at 0.4 and 0.6 s. Same hands, limits and corrections, four tries for each of eight hands; a hand stops when no plan is found:

| Passage | From note to note (s) | Tries | Only the right keys | Notes right | and the thumb touches nothing | and the body within its limits | also at half the time step | Hands with a try that passed | going up: passed, of 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C B A G F E D C | 0.3 | 32 | 30 | 5 | 2 | 1 | 1 | 1 of 8 | 32 |
| C B A G F E D C | 0.4 | 32 | 30 | 9 | 9 | 9 | 8 | 6 of 8 | 32 |
| C B A G F E D C | 0.5 | 31 | 27 | 4 | 4 | 3 | 2 | 2 of 8 | 32 |
| G F E D C B A G | 0.5 | 32 | 32 | 7 | 6 | 6 | 6 | 5 of 8 | 32 |
| A G F E D C | 0.3 | 32 | 31 | 21 | 2 | 2 | 1 | 2 of 8 | 21 |
| A G F E D C | 0.4 | 30 | 24 | 15 | 15 | 15 | 15 | 7 of 8 | 9 |
| A G F E D C | 0.5 | 32 | 24 | 13 | 13 | 13 | 12 | 6 of 8 | 20 |
| A G F E D C | 0.6 | 32 | 27 | 13 | 13 | 13 | 13 | 5 of 8 | 11 |
| E D C B A G | 0.5 | 32 | 32 | 25 | 12 | 12 | 12 | 4 of 8 | 18 |
| B A G F E D C | 0.4 | 26 | 21 | 0 | 0 | 0 | 0 | 0 of 8 | 26 |
| B A G F E D C | 0.5 | 20 | 5 | 0 | 0 | 0 | 0 | 0 of 8 | 19 |
| F E D C B A G | 0.5 | 20 | 5 | 0 | 0 | 0 | 0 | 0 of 8 | 25 |

- *With the middle finger over the thumb* (octaves and six notes) 74 of 285 tries passed, 70 of them also at half the step, and 38 of 72 hands have one. By try 0, 15, 27 and 32 hands passed. The corrections had not settled after four tries, and more were not played.
- *With the ring finger over the thumb* (seven notes) none of 66 tries passed. The thumb goes 5 to 10 mm into a finger and presses the key at its left, so that key sounds too early. In 9 of 24 hands not even the first posture was found. Eight other places for the ring finger and the thumb, tried on the first hand of B to C at 0.5 s, did not pass either. This means that no way was found here, not that there is none.
- *What fails otherwise:* of 205 tries of the first kind that were played and did not pass, 98 failed only by time, speed or release, and in 84 the thumb touches a finger, by up to 4 mm. In the fourth try the thumb is the most common reason. At 0.3 s it hardly ever stays clear. 6 tries broke off without a plan.
- *Presses where a finger has no note* last 0.11 to 0.22 s per try in the first kind, against 0.031 s on average going up. Most are the thumb on the key at its left, over which it leans as the hand moves on. That key is the next one, and its note is often too soft.
- *How it is planned:* the hand has the same places as going up, in the opposite order, with three changes that were found on the first hand of four cases. All five fingers are planned, also those without a note, because an idle little finger sank onto the keys. The little finger that starts the way goes down 5.5 mm further right, because it sounded B together with C. The thumb that ends the way is 3 mm further right. The thumb over which the others pass was also tried 3 mm further right on four hands and 1.5 mm on two: it pressed the next key for less time, but at 3 mm on all four and at 1.5 mm on one a note sounded twice, as it presses the key at its right as well.
- *Differences in the last digit can grow:* the same hands were played before with one sum in another order. In 14 of 96 the numbers changed, and one try more passed. Counts that differ by one or two say nothing.
- The way up is not changed by this: one hand of each of the twelve cases, and one with loud notes, came out the same to the last digit.

**What split tendons do.** This was worked out with the last version, before the changes above. Between the version with one tendon (`reference/passing_one_tendon.json`, 1 ms steps) and that one the tendons, the plan and the time step all changed, so 30 tries that passed with one tendon and 266 with split ones do not show what the tendons do. All four combinations of split tendons and changed plan were therefore played with the same hands, tries, limits and 0.5 ms steps (`reference/passing_versions.json`, made with commit `e2908e2`; there `python passing.py OUT.jsonl slips changed` leaves out one or both). Tries that passed everything, of 384, and in brackets those that also passed at half the step:

| | Plan as it was | Changed plan |
| --- | ---: | ---: |
| One tendon | 29 (7) | 15 (3) |
| Split tendons | 203 (202) | 266 (263) |

- *Split tendons.* With either plan many more tries passed. With one tendon the end joints went beyond their limit in 316 and 326 of the 384 tries, by up to 0.11 rad, and with split ones in none. The gain is in the limits of the body: with the plan as it was, notes and thumb were right about as often, in 204 and 203 tries.
- *The changed plan* let more tries pass only together with split tendons. With one tendon fewer passed: in 94 of the 96 tries of the octaves at 0.4 and 0.5 s a finger struck a black key next to its own. In most of the shorter passages notes and thumb were right more often with it, but the end joints still went too far.
- *The time step* alone made little difference with one tendon: 30 passed at 1 ms and 29 at 0.5 ms.

This holds for this model, these passages and this controller. It is no evidence that the same goes on in a person's finger. The changed plan holds three changes, which were not tried one by one:

- An idle finger's end joint is not planned straighter than its slips can hold it.
- The middle finger on E or B goes down 2.5 mm clear of the next white key. `placement` had put it midway between the black key and the edge of its own key, and in 48 tries of 16 hands the next key sounded too. The same rule moves the other fingers, except the thumb, 0.4 to 1.4 mm to the left.
- The thumb takes 0.2 s to come up instead of 0.1 s. In the hands that were looked at its muscles could not stop it sooner, and it flew into the index finger.

Tries of 32, notes right and a clear thumb / everything passed, and the median effort of arm and hand where notes and thumb were right:

| Passage | From note to note (s) | One tendon, plan as it was | One tendon, changed plan | Split, plan as it was | Split, changed plan | Effort: one, as it was | one, changed | split, as it was | split, changed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C D E F G A B C | 0.3 | 21 / 6 | 16 / 6 | 32 / 32 | 28 / 28 | 1.96 | 1.99 | 2.40 | 2.20 |
| C D E F G A B C | 0.4 | 15 / 6 | 0 / 0 | 24 / 24 | 32 / 32 | 2.05 | – | 2.52 | 2.31 |
| C D E F G A B C | 0.5 | 18 / 5 | 0 / 0 | 28 / 28 | 32 / 32 | 2.26 | – | 2.96 | 2.50 |
| G A B C D E F G | 0.5 | 22 / 7 | 2 / 0 | 23 / 23 | 29 / 29 | 1.83 | 1.82 | 2.81 | 2.22 |
| C D E F G A | 0.3 | 2 / 0 | 1 / 0 | 8 / 8 | 14 / 14 | 1.09 | 0.99 | 1.38 | 1.49 |
| C D E F G A | 0.4 | 11 / 0 | 17 / 1 | 12 / 12 | 13 / 13 | 0.95 | 0.92 | 1.62 | 1.66 |
| C D E F G A | 0.5 | 16 / 0 | 27 / 5 | 14 / 14 | 16 / 16 | 1.00 | 0.96 | 1.48 | 1.41 |
| C D E F G A | 0.6 | 11 / 1 | 20 / 1 | 5 / 5 | 10 / 10 | 1.09 | 1.02 | 1.62 | 1.51 |
| G A B C D E | 0.5 | 14 / 4 | 23 / 2 | 12 / 12 | 18 / 18 | 1.14 | 1.10 | 1.76 | 1.64 |
| C D E F G A B | 0.4 | 24 / 0 | 29 / 0 | 19 / 19 | 28 / 28 | 2.36 | 2.26 | 3.27 | 2.96 |
| C D E F G A B | 0.5 | 25 / 0 | 28 / 0 | 6 / 6 | 22 / 22 | 2.70 | 2.55 | 3.59 | 3.31 |
| G A B C D E F | 0.5 | 25 / 0 | 25 / 0 | 20 / 20 | 24 / 24 | 2.85 | 2.78 | 3.72 | 3.20 |

**It is not better in everything.** Counting only notes and thumb, the octave at 0.3 s got worse by the changed plan (32, 28), and split tendons made some passages worse with either plan, among them the six notes at 0.5 and 0.6 s and the seven notes from C at 0.5 s. The changes were found by looking at what failed on these same passages, so this is no untouched test. No bound on how much a passage may lose was set beforehand, so none is claimed to be kept.

**What the effort does and does not say.** It is the sum of the squared activations over time, not work. With split tendons it was 1.1 to 1.8 times as large at the same plan. The muscles still have the length and the speed of MyoSim's single tendon, so their forces are not worked out for the split one, and what the muscles give and what the joints get do not match. That difference was measured apart, for the cheapest try of each of the 94 hands that have one: what the slips add and take is 1.4% of the work, given and taken, of all muscles of arm and hand, and 8.7% of that of the six muscles that they belong to (medians; at most 2.7% and 14.5%; `Watch` in `passing.py` measures it). These 94 were played with the code of that version and came out the same to the last digit as in the search. So it is small as work here, but whether a person's muscles would have to do that much more cannot be read from the effort.

**What fails now**, of the 107 tries in the first table that did not pass: 98 only by speed or release, one by a wrong key, and in 8 the thumb touches a finger. 57 are the first try of a hand and 26 the second, before the corrections have worked. 7 of the 8 contacts of the thumb are in the fourth try of a hand whose third passed, all in the seven notes from C: the corrections go on after a good try and can lead away from it.

**The effort went up.** The median activation effort of the tries that passed is 1.08 to 1.23 times that of the last version in the four octaves, and 0.98 to 1.16 times in the other passages. Holding the fingers further out seems to cost more in this model; this was not taken apart.

**Without the way around the fingers** (`guided=False`, first hand only, one try per case) the thumb goes through a finger.

**What made it possible**, each found by looking at what went wrong:

- The plan is now worked out for all its postures at once. Before, each posture was put right by itself, which left jerks in the arm of up to 400 rad/s² and drove shoulder muscles to their full strength.
- A finger that has no note for a while only has to stay above the keys. Before, it had to follow a place of its own, also when that was in the thumb's way.
- A tip stays where it touches the key. Before, the plan pulled it up to 4 cm towards the player while the key went down, and the little finger slipped and let go of the last key.
- A finger that leaves its key may do so in the way that comes easiest. Before, its tip had to go straight up; it stuck to the key, sprang loose, and now and then the index finger flew 6 cm into the thumb.
- The middle joint of the little finger is planned bent. Straight, it gave way under the load.
- After the ring finger the thumb goes down 10 mm further in. Before, it slipped off the front of its key 0.25 s too early, in every try.

**Of the versions with one tendon, the last was not better throughout either.** The one before it (commit `b11d899`, revision `fc9c2f97d046`) lacked the last two changes about leaving a key, the gentler correction of the releases and the place for the thumb after the ring finger. Its results stay in `reference/passing_before.json`, for comparison only, and its code stays in the history of pull request 376 (`git fetch origin refs/pull/376/head`). Out of 32 tries each:

| Passage | From note to note (s) | Notes right and a clear thumb, before | last with one tendon | Everything passed at both time steps, before | last |
| --- | ---: | ---: | ---: | ---: | ---: |
| C D E F G A B C | 0.3 | 1 | 10 | 0 | 2 |
| C D E F G A B C | 0.4 | 8 | 15 | 1 | 4 |
| C D E F G A B C | 0.5 | 22 | 18 | 1 | 4 |
| G A B C D E F G | 0.5 | 23 | 22 | 1 | 2 |
| C D E F G A | 0.3 | 3 | 5 | 0 | 0 |
| C D E F G A | 0.4 | 16 | 13 | 0 | 0 |
| C D E F G A | 0.5 | 20 | 16 | 0 | 0 |
| C D E F G A | 0.6 | 18 | 13 | 0 | 0 |
| G A B C D E | 0.5 | 20 | 15 | 0 | 1 |
| C D E F G A B | 0.5 | 0 | 26 | 0 | 0 |

With one tendon, better were the octave at 0.3 and 0.4 s and the thumb after the ring finger. Worse were the octave at 0.5 s and the six notes from 0.4 s on, 77 before and 62 then of all 160 tries at six notes. No bound on how much a passage may lose was set beforehand, so none is claimed to be kept. Eight hands with four tries that build on each other are too few to tell small differences from chance. The new version is kept because only it passes the thumb after the ring finger, not because it is better in general, and it does not complete #227.

In the first round (pull request 366) 54 of 160 tries at six notes had right notes and a clear thumb and one passed everything. The last key was not judged then.

Limits: later tries of a hand are not always better, because the correction takes one note at a time. `placement` and the plan were worked out on passages from C at 0.3 to 0.6 s, so those are not untouched tests. The right hand only, white keys, no comparison with people. These tries show that this model, simulated in steps of 0.5 and 0.25 ms and with all that is assumed in it, can do it. They show nothing about a human body. "No try passed" means these tries did not find a way, not that there is none.

### Would a learned distance field help the plan?

`passing.guide` asks again and again how near the thumb is to the other fingers. Learned distance fields are a faster way to ask that of robots with detailed shapes (Neural JSDF, RDF, RNDF; see `field.py` for the papers). Here they are compared with what the plan uses now, MuJoCo's own search (`mj_geomDistance`).

**The search is already exact here.** The fingers of this model are capsules with an ellipsoid at the end, for which `field.py` works out the distance in another way. On 10,600 postures the two never differ by more than 0.001 mm for shapes that are less than 20 mm apart or overlap by less than 4 mm. Deeper than that, "how deep" can mean several things, and in a check on 500 postures they differed by up to 1.5 mm.

**Distances take little of the time.** Of the 10.7 s that `guide` needed for six notes, all 490,000 searches took 0.36 s, and 0.61 s with everything around them. For the octave it was 0.44 s and 0.77 s of 17.3 s. So even distances that cost nothing would make a plan at most 4 to 6% faster. The rest goes into the slopes of the tips and the joints, single postures that are put right, and the least squares.

**The learned fields are less exact.** Each network had 10 minutes of one core for each finger (width 128, one seed). They were fitted to 46,704 postures of the plans, shaken by 0.1 rad (standard deviation), and to as many random ones. They were measured on hands, and on one passage (G A B C D E F G), that none of them had seen. Errors within 20 mm of distance, down to 4 mm of overlap:

| Method | New plans: error, middle / 99% / largest (mm) | Shapes that touch, taken for clear: before `guide`, of 770 | – at random postures, of 912 | Error of the slope on new plans, middle / 99% | Time per posture (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| MuJoCo's search (used now) | 0.00 / 0.00 / 0.00 | 0 | 0 | what the others are measured by | 55 |
| Exact links, thumb as points | 0.00 / 0.11 / 0.15 | 0 | 0 | 0% / 8% | 2,169 |
| `links`, degree 7 (after RDF) | 0.25 / 0.73 / 0.80 | 9 | 9 | 6% / 46% | 1,144 |
| `links`, degree 11 | 0.07 / 0.34 / 0.62 | 4 | 5 | 4% / 18% | 2,033 |
| `joints` (after Neural JSDF) | 0.04 / 0.24 / 0.39 | 1 | 2 | 2% / 13% | 1,633 |
| `chain` (after RNDF) | 0.08 / 0.53 / 1.71 | 2 | 7 | 3% / 21% | 5,169 |
| `pair` (joints straight to the distance) | 0.04 / 0.28 / 0.45 | 0 | 7 | 3% / 18% | 8 |

- Every posture counts once, and a method that gives anything but finite numbers is refused, not scored. None did. Slopes are measured on 200 postures of each set.
- The networks are kept with what made them: hashes of the postures, of the code that fits them and of the weights, versions, seed, time and width. `compare` refuses kept networks where any of it differs. The same is in `reference/field.json`. They are fitted for a time, so another run takes another number of steps and gives slightly other numbers.
- No learned field reaches the 0.1 mm at 99% that #377 names as a goal for now. The thumb taken as points does not quite reach it either (0.11 mm), even in exact fields, and `links`, `joints` and `chain` all use these points.
- Every learned one takes some touching shapes for clear ones somewhere. Finished plans hold no touching shapes, so the misses were counted before `guide` and at random postures.
- Only `pair` is faster than the search, 6 times, when it gets 300 postures at once. The times of the point methods say more about our plain programs than about the methods: each asks about 150 points for each of 16 links.

**So the plan keeps MuJoCo's search**, and the learned fields stay out of it. This holds for these simple shapes. With the skin as a mesh, or with very many postures judged at once, `pair` would be the one to try first, with the exact search for whatever it finds near. These are small networks of ours after the papers' ideas, not the authors' programs, so this does not rank the published methods. `chain` is the largest and got through less than half as many steps as the others in its time. No plan was made with a field, so nothing is known about whether one would play better or worse. Fields around the keys, which would keep fingers off keys they do not play, are not compared here.

## Repeated notes with one and with several fingers

The single right hand repeats one key. Six notes are played and the last four scored: each onset within 15% of the interval (8 to 20 ms) and each key speed within 20%, every note sounding once. Five finger patterns, named in the plan, were searched separately with the same budget: 192 plans each, on 14 to 22 numbers such as lift, hold, stiffness and timing per finger. The cost is the error of the notes and then the activation of the 39 muscles. Nothing rewards or punishes changing fingers.

Only a plan that also plays with half the time step counts. Only the eight cheapest plans of a search are tested this way, so where none passes a dearer one may. That happened in 2 of the 90 searches below. The Pareto fronts in `reference/repetition.json` (`pareto_1ms`) hold all plans that played at 1 ms, most of them untested at half the step.

**This is the fourth round. It replaces the numbers of the first three, which must not be mixed with these.** The first had a chattering controller. In the second the fingers had MyoSim's inertia, about seven times too large at the knuckle (see README). In the third they had the published mass and moments of inertia, but every segment's centre of mass still lay on its joint, as in MyoSim, so they were about 40% too light at the knuckle. Each correction needed changes of the controller as well, so the rounds differ in more than the inertia.

Activation per note (s x 1000), two seeds at 0.25 m/s:

| IOI (ms) | 2 | 3 | 2-3 | 2-3-4 | 2-3-4-5 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | – | – | – | – | – |
| 75 | – | – | – | – | – |
| 100 | 372 (1/2) | 231 (1/2) | – | – | – |
| 150 | 321 / 257 | 181 / 189 | 365 / 359 | 419 / 475 | – |
| 200 | 306 / 256 | 156 / 162 | 343 / 303 | 447 / 443 | 376 (1/2) |
| 300 | 190 / 336 | 141 / 160 | 473 / 282 | 519 / 523 | 737 / 674 |
| 500 | 288 / 280 | 196 / 204 | 354 / 322 | 522 / 675 | 880 / 703 |

One seed at 0.15 m/s:

| IOI (ms) | 2 | 3 | 2-3 | 2-3-4 | 2-3-4-5 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | – | – | – | – | – |
| 150 | 199 | 146 | 230 | 418 | – |
| 200 | 163 | 111 | 305 | 274 | 229 |
| 300 | 296 | 104 | 206 | 345 | 463 |

"–": no plan kept, "(1/2)": from one of two seeds.

- **No advantage of changing fingers appeared.** The middle finger alone needed the least activation in every case that could be played. Index and middle finger in turn needed 1.6 to 2.7 times as much. The index finger alone needed 1.4 to 2.8 times as much, though in two of eight cases 12% and 46% less positive work.
- **No clear sign from fatigue.** After a minute the busiest muscle was less tired with index and middle finger in turn than with the middle finger alone in some searches at 300 and 500 ms, by up to a tenth, and more tired in the others (3CC-r model with a constant load).
- **At 50 and 75 ms no search found a plan, with any pattern.** This says nothing about whether one exists. One limit is the key: it can sound again only after it has risen to 5 mm, and a finger pushes but does not pull. From let-off at 0.25 m/s a key left to itself takes 65 ms for that. It takes less when the finger pushes on after let-off, because our key bed is a stiff spring: 58 ms after 1 N for 4 ms, 42 ms after 10 N and 34 ms after 30 N (`rearm_time` in `validate.py`, more cases in `reference/validation.json`). To this comes the way down for the next note. These are measured cases, not a shortest possible time. Our key bed was not fitted to a measured one, and a real action has a repetition lever, so the fastest repetitions need a better model of the key before anything can be said about them.
- **The error of the search is large.** Where both seeds found a plan, the dearer one needed 1.1 times the activation of the cheaper one in the median and 1.8 times at most. This describes the spread of these searches and is not a statistical test; with two seeds, differences of that size should not be read as effects.
- **More fingers are harder to search for.** They have more numbers in the plan and found fewer playable plans, so their values are further from their best. An advantage of the middle finger alone must be read with this in mind. It is not evidence about people.

**Smaller and larger models**, 0.25 m/s, activation x 1000: median and range over the seeds, and how many of them found a plan. Five seeds for the middle finger alone, two for index and middle finger in turn. Size scales hand and arm in every direction, and muscle force with the cross-section; the keys stay. The sizes were chosen with the span of people in mind: the mean right-hand span of women was 0.89 of that of men among 473 adult pianists ([Boyle et al. 2015](https://paskpiano.org/wp-content/uploads/2023/10/Boyle-Boyle-Booker-_APPCA-2015_Dec-2015.pdf)).

| IOI (ms) | 3, size 0.9 | 3, size 1.0 | 3, size 1.1 | 2-3, size 0.9 | 2-3, size 1.0 | 2-3, size 1.1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 266 [244, 294] (4 of 5) | 222 [207, 237] (4 of 5) | 255 [175, 394] (4 of 5) | – (0 of 2) | – (0 of 2) | 465 [317, 614] (2 of 2) |
| 150 | 230 [206, 241] (5 of 5) | 189 [160, 236] (5 of 5) | 189 [170, 206] (5 of 5) | 421 [351, 491] (2 of 2) | 362 [359, 365] (2 of 2) | 313 [283, 343] (2 of 2) |
| 200 | 186 [170, 206] (5 of 5) | 160 [152, 170] (5 of 5) | 156 [125, 166] (5 of 5) | 345 [316, 374] (2 of 2) | 323 [303, 343] (2 of 2) | 320 [313, 328] (2 of 2) |
| 300 | 194 [147, 200] (5 of 5) | 160 [141, 242] (5 of 5) | 157 [136, 187] (5 of 5) | 383 [328, 439] (2 of 2) | 378 [282, 473] (2 of 2) | 369 [341, 397] (2 of 2) |

- The smaller model needed 1.15 to 1.20 times the activation at 100 to 200 ms, on average over the seeds. The seeds do not overlap at 100 ms, touch at 200 ms and overlap at 150 ms. At 300 ms no difference stands out from the error of the search.
- The larger model does not differ from the normal one by more than the seeds do.
- The middle finger alone stays cheapest at every size.

The seeds show the error of the search only. This compares one scaled model with itself and validates nothing about people: hands of different size also differ in shape, strength and training, and the scaling laws are assumed.

**One change at a time**, 150 ms, 0.25 m/s, two seeds, activation x 1000:

| Change | 3 | 2-3 |
| --- | ---: | ---: |
| no enslaving | 159 / 180 | 294 / 331 |
| default | 181 / 189 | 365 / 359 |
| strong enslaving | 230 / 265 | 371 / 434 |
| no force-velocity | 147 / 168 | 178 / 228 |
| damped forearm | 196 / 202 | 261 / 240 |
| damped wrist | 268 / 233 | 423 / 325 |
| MyoSim finger inertia | 167 / 175 | 619 / 635 |
| a tenth of the joint armature | – (see below) | – (see below) |
| half the joint armature | 217 / 225 | 432 / 297 |
| twice the joint armature | 188 / 230 | 321 / 408 |
| each finger as heavy as its length | 149 / 162 | 335 / 473 |
| hammer stays on key | 368 / 397 | 492 / 529 |
| MyoSim joint damping | 387 / 378 | 719 / 561 |
| minimise work | 187 / 183 | 343 / 368 |
| minimise squared activation | 174 / 180 | 276 / 308 |

- **The middle finger alone stayed cheapest under every change.** The gap was smallest without the force-velocity curve and with a damped forearm, about 1.3 times each, and largest with MyoSim's finger inertia, 3.7 times. Two seeds are too few to rank the changes themselves: with the forearm damped, index and middle finger in turn came out cheaper than with it free, though the free one could have kept as still, so its search had not finished.
- **How sure the finger inertia is.** The armature, an assumption, makes up most of the end joints' inertia. Half and twice of it, and fingers as heavy as their length suggests, change the averages by up to a fifth, about as much as the seeds differ, and not the order. With a tenth of it the notes were played in tolerance by all four searches (3: 233 / 267, 2-3: 377 / 378), but no plan was kept: the end joints went 0.07 to 0.09 rad beyond straight, and we reject plans that pass a joint limit by more than 0.05 rad. The joint limits of the simulator give way more when a joint is lighter. So the order of the patterns held from half to twice the armature. Below that it is not shown, as no plan was accepted with a tenth.
- "Damped" joints are not locked: a strong damper (100 N m s/rad) resists them. In the kept plans the forearm then turned by 0.01° in all instead of 0.2° to 0.4°, and the wrist bent by 0.2° to 0.6° instead of 0.8° to 1.1°. Neither moves much to begin with. "Enslaving" is the share of a finger's command that reaches its neighbours. "MyoSim finger inertia" brings the sluggish fingers back, with every centre of mass on its joint. The two "minimise" rows were searched for other costs.

## The same plans at tempos and speeds that were not searched

`transfer.py` plays every kept 0.25 m/s plan at other intervals and key speeds, without searching again. The wanted times and speeds scale with the task, everything else in the plan stays. Entries: plans that play at both time steps, of all plans tried, and the lowest activation (s x 1000) among them.

| IOI (ms) | Speed (m/s) | 2 | 3 | 2-3 | 2-3-4 | 2-3-4-5 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 0.3 | 0 of 1 | 0 of 1 |  |  |  |
| 125 | 0.25 | 0 of 3 | 0 of 3 | 0 of 2 | 0 of 2 |  |
| 150 | 0.2 | 2 of 2 (246) | 2 of 2 (154) | 2 of 2 (323) | 0 of 2 |  |
| 150 | 0.3 | 0 of 2 | 1 of 2 (195) | 1 of 2 (401) | 0 of 2 |  |
| 175 | 0.25 | 3 of 4 (245) | 2 of 4 (180) | 4 of 4 (303) | 1 of 4 (438) | 1 of 1 (353) |
| 200 | 0.2 | 2 of 2 (226) | 2 of 2 (144) | 1 of 2 (272) | 2 of 2 (385) | 0 of 1 |
| 200 | 0.3 | 1 of 2 (291) | 1 of 2 (180) | 2 of 2 (343) | 0 of 2 | 0 of 1 |
| 250 | 0.25 | 2 of 4 (261) | 3 of 4 (147) | 3 of 4 (274) | 2 of 4 (470) | 1 of 3 (617) |
| 300 | 0.2 | 1 of 2 (304) | 2 of 2 (126) | 2 of 2 (267) | 1 of 2 (466) | 0 of 2 |
| 300 | 0.3 | 0 of 2 | 2 of 2 (159) | 2 of 2 (289) | 0 of 2 | 0 of 2 |
| 400 | 0.25 | 3 of 4 (245) | 4 of 4 (165) | 4 of 4 (296) | 4 of 4 (491) | 4 of 4 (634) |
| 500 | 0.2 | 2 of 2 (248) | 2 of 2 (181) | 2 of 2 (311) | 2 of 2 (506) | 2 of 2 (669) |
| 500 | 0.3 | 1 of 2 (317) | 2 of 2 (214) | 2 of 2 (330) | 1 of 2 (601) | 0 of 2 |

- **Tempo carries over more often at slow tempos**: none of 10 plans at 125 ms, 11 of 17 at 175 ms, 11 of 19 at 250 ms and 19 of 20 at 400 ms.
- **Softer carries over better than louder**: 29 of 37 at 0.2 m/s, 16 of 39 at 0.3 m/s.
- **The order of the patterns stays**: wherever a plan of the middle finger alone plays, it is the cheapest.

## Searches that pick the finger of every note

`choice.py` leaves the pattern open. Each of four notes in a row has one score per finger, and the finger with the highest score plays it, so a search may settle on one finger, on changing fingers or on any mixture. The start is random, and neither the cost nor the start prefers changing. Of the 256 possible patterns only 4 use one finger. Each search plays 960 plans at 0.25 m/s, five times the budget of one named pattern.

| IOI (ms) | Seed | Kept | Activation | Middle finger alone | Playable, one finger | Playable, changing | Best pattern fixed after |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 100 | 0 | 3-5-5-3 | 579 | 231 | 0 of 0 | 3 of 960 | 512 |
| 100 | 1 | 3-3-3-5 | 457 | 231 | 0 of 8 | 37 of 952 | 224 |
| 100 | 2 | – | – | 231 | 0 of 0 | 0 of 960 | 720 |
| 150 | 0 | 2-4-2-2 | 343 | 181 | 0 of 0 | 212 of 960 | 496 |
| 150 | 1 | 3-4-5-5 | 613 | 181 | 0 of 0 | 54 of 960 | 400 |
| 150 | 2 | 2-3-2-4 | 451 | 181 | 0 of 1 | 255 of 959 | 672 |
| 200 | 0 | 3-4-4-3 | 259 | 156 | 0 of 0 | 369 of 960 | 880 |
| 200 | 1 | 3-3-3-5 | 237 | 156 | 6 of 17 | 350 of 943 | 544 |
| 200 | 2 | 2-2-4-4 | 309 | 156 | 2 of 3 | 375 of 957 | 528 |
| 300 | 0 | 4-5-5-5 | 310 | 141 | 0 of 0 | 296 of 960 | 528 |
| 300 | 1 | 3-2 | 172 | 141 | 1 of 1 | 429 of 959 | 128 |
| 300 | 2 | 4-2-4-3 | 478 | 141 | 0 of 6 | 305 of 954 | 656 |

Activation is per note (s x 1000). "Middle finger alone" is the better of its two searches above. The two are not searched alike: here every finger has its own delay and speed even if it plays alone, and all fingers' numbers share one search, while the named middle finger has neither and a smaller budget. So the columns stand side by side, and their difference is not the effect of free choice. "Playable" plans play at 1 ms, the kept one also at half the step. Only the eight cheapest playable plans of a search are tried at half the step, so "–" does not exclude that a dearer plan passes. The last column counts the plans after which the pattern of the best plan no longer changed.

- **Changing fingers did appear, but was dearer.** Of the 12 searches, 11 kept a plan, and all 11 change fingers. They need 1.2 to 3.4 times the activation of the middle finger alone in its own search.
- **None got to the middle finger alone, though that costs less.** 252 of the 256 patterns change fingers, so the searches rarely tried it. The cheapest plan, middle and index finger in turn at 300 ms, is the closest at 1.2 times. A better search might well end with one finger, but this one does not show it.
- **The seeds end with different patterns**, so these searches have not found the best pattern, whichever it is.

**Not done yet:** methods without strokes given in advance (one reinforcement learning run of 600,000 steps played one of six notes and was not followed up) and chords. Whether changing fingers would *emerge* from a method that reliably finds the cheapest movement is still open. Here it appears by chance and does not pay, and at 50 and 75 ms, where people may need it most, no search found a plan at all.
