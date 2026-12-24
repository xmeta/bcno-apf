# Experiments on efficient movement (#228)

Two pilots with the models described in [README.md](README.md). They ask what this model finds cheap. They do not show what people do or why, and no plan here is claimed to be the best possible one.

## Leaps with and without the trunk

The right middle finger strikes G5 and then a second key 0.6 or 0.9 s later. A search picks how the arm shares the way among five joints and, if it may, how far and how early the lumbar spine bends and turns. It never changes the notes, and gets 120 plans per case and seed.

- *Clamped*: something outside the body holds trunk, pelvis and legs, at no cost.
- *Held*: the trunk stays still, but muscles, bench and floor must hold it.
- *Mobile*: the lumbar spine may move.

Effort is the sum of squared activations of all 416 muscles over the plan, in seconds, from inverse dynamics. It grows with the length of the plan, so compare only within a row. The best plan of each search was then played by the feedback controller.

| To key | Distance (cm) | Time (s) | Clamped | Held | Mobile |
| ---: | ---: | ---: | --- | --- | --- |
| 55 | 33 | 0.6 | 3.33 (lacks 51.2 N m) / 3.41 (lacks 49.4 N m) | 10.61 (lacks 52.3 N m)* / 10.72 (lacks 51.6 N m)* | 28.16 (lacks 16.2 N m)* / 19.42 (lacks 14.7 N m)* |
| 55 | 33 | 0.9 | 1.56 | 4.01 | 4.38* / 4.36* |
| 91 | 16 | 0.6 | 0.63 | 1.89 | 2.05 / 2.19 |
| 91 | 16 | 0.9 | 0.75 / 0.76 | 2.36 | 2.52 / 2.54 |
| 103 | 33 | 0.6 | out of reach (64% of the way) | out of reach (64% of the way) | 4.26 (lacks 1.5 N m)* / 7.92 |
| 103 | 33 | 0.9 | out of reach (67% of the way) | out of reach (67% of the way) | 3.12 / 3.38 |
| 108 | 40 | 0.6 | out of reach (60% of the way) | out of reach (60% of the way) | 6.45 (lacks 5.1 N m) / 11.97 |
| 108 | 40 | 0.9 | out of reach (62% of the way) | out of reach (62% of the way) | 4.55 / 3.78* |

Two seeds each; one number where they agree. "Lacks" is the largest joint torque that the muscles could not supply, so the plan is not playable as it stands. A star means that the controller struck a wrong key as well when it played the plan.

- **One octave needs no trunk.** The searches that could use it found nothing cheaper. They came out up to 16% dearer, although keeping still was open to them, so they had not finished. The difference is the error of the search, not a cost of moving.
- **Two octaves up and the highest key need it.** Without the trunk the hand gets 60 to 67% of the way.
- **Haste is paid for by trunk and legs.** Two octaves in 0.6 s cost more than twice the effort of 0.9 s. In 0.6 s only one of two seeds found a playable plan.
- **Free support hides most of the effort.** Clamping the trunk leaves out about two thirds of it, even in the leap that needs no trunk movement.
- **Crossing two octaves down in 0.6 s was not solved**, and even in 0.9 s the controller touched neighbouring keys when the trunk moved.

**Trunk angles next to a pianist's.** `leap_angles.py` puts virtual markers on the body and measures the plans with the same function as recorded markers ([upper_body_motion](../upper_body_motion/README.md)). Degrees moved during a leap by the mobile trunk, and the width from the 5th to the 95th percentile of eight performances by one pianist:

| | One octave | Two octaves up, highest key | Two octaves down, 0.9 s | Pianist |
| --- | ---: | ---: | ---: | ---: |
| Forward and backward | 1 to 6 | 2 to 12 | 0 to 2 | 15 to 37 |
| Sideways | 0 to 3 | 8 to 20 | 2 | 11 to 25 |
| Turn against the pelvis | 1 to 5 | 2 to 7 | 3 to 5 | 5 to 11 |

So the leaps stay within the size of movement seen in one pianist, and lean to the side the hand goes to. This is a check of plausibility, not a validation: a pianist's whole piece is set beside a single leap, the pieces were different, and expressive movement is in one and not in the other. The markers were not used to tune anything.

Limits: the bench does not move and the pelvis cannot be planned, only one finger plays, the other arm hangs at its keys, the search has nine numbers and the shape of the path is fixed, so a pianist's leap may be cheaper. Key speeds were not equal: the second note came out at 0.05 to 0.23 m/s where 0.25 was wanted.
