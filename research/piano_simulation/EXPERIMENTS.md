# Experiments on efficient movement (#228)

Pilots with the models described in [README.md](README.md). They ask what this model finds cheap. They do not show what people do or why, and no plan here is claimed to be the best possible one.

```sh
python study.py grid runs/grid.jsonl            # 90 searches, about 1.5 h on 4 cores
python study.py ablations runs/ablations.jsonl  # 44 searches, about 30 min
python study.py sizes runs/sizes.jsonl          # 32 searches, about 20 min
python transfer.py                              # after report.py, about 1.5 min
python choice.py runs/choice.jsonl              # 12 searches, about 1 h
python leap.py runs/leap.jsonl                  # 48 searches, about 45 min
python report.py runs                           # tables below, and repetition.json, choice.json and leap.json in reference/
python leap_angles.py runs/leap.jsonl
```

Interrupted searches go on where they stopped. Every result carries a hash of the code, the parameters, the package versions and the budget it was made with, and a file with another hash is refused. Every seed's best plan is in `reference/`.

## Leaps with and without the trunk

These runs still use the whole body with MyoSim's sluggish fingers and have to be repeated.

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

The single right hand repeats one key. Six notes are played and the last four scored: each onset within 15% of the interval (8 to 20 ms) and each key speed within 20%, every note sounding once. Five finger patterns, named in the plan, were searched separately with the same budget: 192 plans each, on 14 to 22 numbers such as lift, hold, stiffness and timing per finger. The cost is the error of the notes and then the activation of the 39 muscles. Nothing rewards or punishes changing fingers.

Only a plan that also plays with half the time step counts. Only the eight cheapest plans of a search are tested this way, so where none passes a dearer one may. That happened in 2 of the 90 searches below. The Pareto fronts in `reference/repetition.json` (`pareto_1ms`) hold all plans that played at 1 ms, most of them untested at half the step.

**This is the third round.** The first had a chattering controller. In the second the fingers had MyoSim's inertia, about seven times too large at the knuckle (see README). With measured inertia its plans no longer played, and light fingers needed a better controller and a start of the search that suits them: a finger lifts with its middle joint too, and may strike again before the key is fully up. In the second round a finger in a pattern also left its key more slowly the more fingers took part, which hampered patterns. This is gone.

Activation per note (s x 1000), two seeds at 0.25 m/s:

| IOI (ms) | 2 | 3 | 2-3 | 2-3-4 | 2-3-4-5 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | – | – | – | – | – |
| 75 | – | – | – | – | – |
| 100 | – | 291 / 218 | – | – | – |
| 150 | 387 (1/2) | 193 / 194 | 427 / 555 | – | – |
| 200 | 473 / 522 | 199 / 190 | 382 / 490 | 546 / 610 | – |
| 300 | 242 / 346 | 174 / 145 | 238 / 490 | 353 / 676 | – |
| 500 | 340 / 464 | 184 / 187 | 294 / 452 | 359 / 358 | 459 / 576 |

One seed at 0.15 m/s:

| IOI (ms) | 2 | 3 | 2-3 | 2-3-4 | 2-3-4-5 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | – | – | – | – | – |
| 150 | 281 | 166 | – | – | – |
| 200 | 301 | 173 | 279 | 414 | – |
| 300 | 197 | 108 | 299 | 380 | 285 |

"–": no plan kept, "(1/2)": from one of two seeds.

- **No advantage of changing fingers appeared.** The middle finger alone needed the least activation in every case that could be played. Index and middle finger in turn needed 1.6 to 2.8 times as much, averaged over seeds. The index finger alone sometimes did a little less positive work.
- **No clear sign from fatigue.** After a minute at 300 ms the busiest muscle was less tired with index and middle finger in turn than with the middle finger alone in one seed and far more tired in the other (3CC-r model with a constant load).
- **50 ms cannot be played on this key by any finger.** After a note the key has to rise to 5 mm by itself, because a finger pushes but does not pull. Even with unlimited force the next note at 0.25 m/s comes 69 ms later at the earliest (`fastest_repeat` in `validate.py`). At 75 ms only 6 ms are left for everything else, and nothing played. People do play such intervals, on an action with a repetition lever, which our key lacks. So the intervals at which people may need to change fingers are out of reach of this key, not only of this hand.
- **More fingers are harder to search for.** They have more numbers in the plan and found fewer playable plans, so their values are further from their best. An advantage of the middle finger alone must be read with this in mind. It is not evidence about people.

**Smaller and larger hands**, 0.25 m/s, two seeds, activation x 1000. Size scales hand and arm in every direction, and muscle force with the cross-section; the keys stay. For comparison, the mean right-hand span of women was 0.89 of that of men among 473 adult pianists ([Boyle et al. 2015](https://paskpiano.org/wp-content/uploads/2023/10/Boyle-Boyle-Booker-_APPCA-2015_Dec-2015.pdf)).

| IOI (ms) | 3, size 0.9 | 3, size 1.0 | 3, size 1.1 | 2-3, size 0.9 | 2-3, size 1.0 | 2-3, size 1.1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 278 (1/2) | 291 / 218 | 245 (1/2) | – | – | – |
| 150 | 238 / 246 | 193 / 194 | 181 / 180 | 773 (1/2) | 427 / 555 | 443 / 444 |
| 200 | 206 / 203 | 199 / 190 | 174 / 180 | 516 / 386 | 382 / 490 | 372 / 404 |
| 300 | 218 / 166 | 174 / 145 | 128 / 185 | 501 (1/2) | 238 / 490 | 203 / 345 |

The smaller hand needs more activation at 150 and 200 ms, as its muscles are weaker and the key is not. The middle finger alone stays cheapest at every size. The differences between sizes are about as large as those between seeds at 100 and 300 ms. Real hands of different size also differ in shape and training, which this leaves out.

**One change at a time**, 150 ms, 0.25 m/s, two seeds, activation x 1000:

| Change | 3 | 2-3 |
| --- | ---: | ---: |
| no enslaving | 205 / 200 | 336 / 465 |
| default | 193 / 194 | 427 / 555 |
| strong enslaving | 258 / 279 | – |
| no force-velocity | 205 / 169 | – |
| damped forearm | 203 / 190 | 457 (1/2) |
| damped wrist | 277 / 260 | 562 (1/2) |
| MyoSim finger inertia | 201 / 230 | 388 / 619 |
| hammer stays on key | 382 (1/2) | – |
| minimise work | 204 / 194 | 461 (1/2) |
| MyoSim joint damping | 387 / 377 | 648 / 582 |
| minimise squared activation | 210 / 198 | 406 / 555 |

"Damped" joints are not locked: a strong damper (100 N m s/rad) resists them. In the best plans the forearm then turned at most 0.03° instead of up to 0.4°, and the wrist bent at most 0.8° instead of up to 1.3°. Neither moves much to begin with. "Enslaving" is the share of a finger's command that reaches its neighbours. "MyoSim finger inertia" brings the sluggish fingers back: the order is the same, so the new controller and start changed more than the inertia did. The middle finger alone stayed cheapest under every change. The last two cost rows were searched for other costs. Where the hammer never leaves the key, which makes the key heavy on its way up, alternation was not found, and neither was it with strong enslaving or without the force-velocity curve.

## The same plans at tempos and speeds that were not searched

`transfer.py` plays every kept 0.25 m/s plan at other intervals and key speeds, without searching again. The wanted times and speeds scale with the task, everything else in the plan stays. Entries: plans that play at both time steps, of all plans tried, and the lowest activation (s x 1000) among them.

| IOI (ms) | Speed (m/s) | 2 | 3 | 2-3 | 2-3-4 | 2-3-4-5 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 0.3 |  | 0 of 2 |  |  |  |
| 125 | 0.25 | 0 of 1 | 1 of 4 (251) | 0 of 2 |  |  |
| 150 | 0.2 | 0 of 1 | 0 of 2 | 0 of 2 |  |  |
| 150 | 0.3 | 0 of 1 | 0 of 2 | 0 of 2 |  |  |
| 175 | 0.25 | 0 of 3 | 1 of 4 (224) | 2 of 4 (484) | 0 of 2 |  |
| 200 | 0.2 | 1 of 2 (386) | 1 of 2 (191) | 1 of 2 (440) | 1 of 2 (527) |  |
| 200 | 0.3 | 0 of 2 | 0 of 2 | 0 of 2 | 0 of 2 |  |
| 250 | 0.25 | 0 of 4 | 2 of 4 (229) | 1 of 4 (484) | 0 of 4 |  |
| 300 | 0.2 | 2 of 2 (209) | 2 of 2 (133) | 1 of 2 (206) | 2 of 2 (354) |  |
| 300 | 0.3 | 1 of 2 (283) | 1 of 2 (190) | 1 of 2 (300) | 0 of 2 |  |
| 400 | 0.25 | 3 of 4 (257) | 4 of 4 (168) | 3 of 4 (249) | 2 of 4 (318) | 1 of 2 (492) |
| 500 | 0.2 | 2 of 2 (309) | 2 of 2 (170) | 2 of 2 (291) | 2 of 2 (339) | 1 of 2 (435) |
| 500 | 0.3 | 1 of 2 (369) | 0 of 2 | 2 of 2 (337) | 1 of 2 (368) | 1 of 2 (610) |

- **Tempo carries over about a third of the time** (20 of 54), better at slow tempos.
- **Softer carries over better than louder**: 20 of 31 at 0.2 m/s, 8 of 33 at 0.3 m/s.
- **The order of the patterns stays**: wherever a plan of the middle finger alone plays, it is the cheapest.

## Searches that pick the finger of every note

`choice.py` leaves the pattern open. Each of four notes in a row has one score per finger, and the finger with the highest score plays it, so a search may settle on one finger, on changing fingers or on any mixture. The start is random, and neither the cost nor the start prefers changing. Of the 256 possible patterns only 4 use one finger. Each search plays 960 plans at 0.25 m/s, five times the budget of one named pattern.

| IOI (ms) | Seed | Kept | Activation | Middle finger alone | Playable, one finger | Playable, changing | Best pattern fixed after |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 100 | 0 | – | – | 218 | 0 of 1 | 0 of 959 | 176 |
| 100 | 1 | – | – | 218 | 0 of 21 | 0 of 939 | 352 |
| 100 | 2 | – | – | 218 | 0 of 0 | 0 of 960 | 320 |
| 150 | 0 | – | – | 193 | 0 of 0 | 0 of 960 | 880 |
| 150 | 1 | – | – | 193 | 0 of 1 | 1 of 959 | 256 |
| 150 | 2 | 3-3-3-2 | 314 | 193 | 0 of 11 | 180 of 949 | 272 |
| 200 | 0 | 3-3-2-3 | 232 | 190 | 0 of 1 | 185 of 959 | 96 |
| 200 | 1 | 3-2 | 420 | 190 | 0 of 9 | 268 of 951 | 304 |
| 200 | 2 | 2-3-2-4 | 478 | 190 | 0 of 2 | 88 of 958 | 416 |
| 300 | 0 | 3-5-3-3 | 233 | 145 | 0 of 0 | 271 of 960 | 256 |
| 300 | 1 | 3-3-3-5 | 223 | 145 | 1 of 5 | 303 of 955 | 880 |
| 300 | 2 | 4 | 290 | 145 | 169 of 229 | 233 of 731 | 704 |

Activation is per note (s x 1000). "Middle finger alone" is the better of its two searches above. The two are not searched alike: here every finger has its own delay and speed even if it plays alone, and all fingers' numbers share one search, while the named middle finger has neither and a smaller budget. So the columns stand side by side, and their difference is not the effect of free choice. "Playable" plans play at 1 ms, the kept one also at half the step. Only the eight cheapest playable plans of a search are tried at half the step, so "–" does not exclude that a dearer plan passes. The last column counts the plans after which the pattern of the best plan no longer changed.

- **Changing fingers did appear, but was dearer.** Of the 12 searches, 7 kept a plan: 6 change fingers and one uses the ring finger alone. All need more activation than the middle finger alone in its own search, those that change fingers 1.2 to 2.5 times as much.
- **The cheapest of them mostly use the middle finger.** The three cheapest play three of four notes with it. None got to the middle finger alone, though that costs less: 252 of the 256 patterns change fingers, so the searches rarely tried it. A better search might well end there, but this one does not show it.
- **At 100 ms no search found a playable plan**, and at 150 ms only one did, although the middle finger alone can play both. These are failures of the search.

**Not done yet:** methods without strokes given in advance (one reinforcement learning run of 600,000 steps played one of six notes and was not followed up) and chords. Whether changing fingers would *emerge* from a method that reliably finds the cheapest movement is still open. Here it appears by chance, does not pay, and at 50 and 75 ms, where people may need it most, our key hardly allows any finger to play.
