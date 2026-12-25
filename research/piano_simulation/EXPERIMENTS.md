# Experiments on efficient movement (#228)

Pilots with the models described in [README.md](README.md). They ask what this model finds cheap. They do not show what people do or why, and no plan here is claimed to be the best possible one.

```sh
python study.py grid runs/grid.jsonl            # 90 searches, about 1.5 h on 4 cores
python study.py ablations runs/ablations.jsonl  # 60 searches, about 40 min
python study.py sizes runs/sizes.jsonl          # 68 searches, about 1 h
python transfer.py                              # after report.py, about 1.5 min
python choice.py runs/choice.jsonl              # 12 searches, about 1 h
python leap.py runs/leap.jsonl                  # 48 searches, about 45 min
python report.py runs                           # tables below, and repetition.json, choice.json and leap.json in reference/
python leap_angles.py runs/leap.jsonl
```

Interrupted searches go on where they stopped. Every result carries a hash of the code, the parameters, the package versions and the budget it was made with, and a file with another hash is refused. Every seed's best plan is in `reference/`.

## Leaps with and without the trunk

These numbers replace the earlier ones, which were made with MyoSim's sluggish fingers and let the arm pass through the trunk.

The right middle finger strikes G5 and then a second key 0.6 or 0.9 s later. A search picks how the arm shares the way among five joints and, if it may, how far and how early the lumbar spine bends and turns. It never changes the notes, and gets 120 plans per case and seed.

- *Clamped*: something outside the body holds trunk, pelvis and legs, at no cost.
- *Held*: the trunk stays still, but muscles, bench and floor must hold it.
- *Mobile*: the lumbar spine may move.

Effort is the sum of squared activations of all 416 muscles over the plan, in seconds, from inverse dynamics. It grows with the length of the plan, so compare only within a row.

| To key | Distance (cm) | Time (s) | Clamped | Held | Mobile |
| ---: | ---: | ---: | --- | --- | --- |
| 55 | 33 | 0.6 | 3.23 (lacks 54.2 N m, arm 8.3 mm into the body) / 3.23 (lacks 52.6 N m, arm 8.3 mm into the body) | 10.61 (lacks 54.2 N m, arm 8.3 mm into the body, balance off by 8.4 N, balance off by 13.3 N m) / 11.14 (lacks 52.4 N m, arm 8.5 mm into the body, balance off by 7.8 N, balance off by 12.4 N m) | 26.05 (lacks 21.2 N m, balance off by 16.0 N, balance off by 15.7 N m) / 23.30 (lacks 9.3 N m, balance off by 32.6 N, balance off by 33.2 N m) |
| 55 | 33 | 0.9 | 2.13 (lacks 4.4 N m) / 1.91 (lacks 2.3 N m, arm 2.2 mm into the body) | 4.83 (lacks 5.0 N m) / 4.50 (lacks 2.3 N m, arm 2.2 mm into the body) | 4.39 / 4.61 |
| 91 | 16 | 0.6 | 0.51 | 1.80 | 2.03 / 2.21 |
| 91 | 16 | 0.9 | 0.61 | 2.25 | 2.37 / 2.17 |
| 103 | 33 | 0.6 | out of reach (63%) | out of reach (63%) | 5.13 (lacks 2.9 N m) / 9.68 |
| 103 | 33 | 0.9 | out of reach (66%) | out of reach (66%) | 3.07 / 3.23 |
| 108 | 40 | 0.6 | out of reach (59%) | out of reach (59%) | 7.97 (lacks 4.0 N m) / 7.27 (lacks 7.4 N m) |
| 108 | 40 | 0.9 | out of reach (60%) | out of reach (60%) | 4.18 / 3.99 |

Two seeds each; one entry where they agree. Brackets name every limit that a plan breaks. A plan counts as possible for this model if

- the muscles lack at most 1 N m at any joint, and no joint is planned more than 0.02 rad beyond its range,
- the balance of the whole body on bench and floor is off by at most 1 N and 1 N m (the possible plans stay below 0.001), and
- no contact between two parts of the body is deeper than 1 mm. This sees only the pairs of simple shapes for which MuJoCo computes contacts here: upper arms and forearms with the torso and with each other, forearms with the legs, and leg with leg. A hand, for instance, may pass through the trunk unnoticed. Plans are looked at every 10 ms.

The controller then played the plans of the free body. It may stray from a plan, so the performance is judged by itself, from every time step (1 ms) of the simulation:

| To key | Time (s) | Trunk | Plan possible | Notes | Into the body (mm) | Beyond a joint limit (rad) | Accepted |
| ---: | ---: | --- | --- | :---: | ---: | ---: | --- |
| 55 | 0.6 | held | no | ✗ | 5.0 ! | 0.04 | no |
| 55 | 0.6 | held | no | ✗ | 5.0 ! | 0.03 | no |
| 55 | 0.6 | mobile | no | ✗ | 0.0 | 0.12 ! | no |
| 55 | 0.6 | mobile | no | ✗ | 0.0 | 0.07 ! | no |
| 55 | 0.9 | held | no | ~ | 0.6 | 0.02 | no |
| 55 | 0.9 | held | no | ✓ | 1.2 ! | 0.02 | no |
| 55 | 0.9 | mobile | yes | ✗ | 0.0 | 0.02 | no |
| 55 | 0.9 | mobile | yes | ✗ | 0.0 | 0.01 | no |
| 91 | 0.6 | held | yes | ✓ | 0.0 | 0.02 | yes |
| 91 | 0.6 | mobile | yes | ✓ | 0.0 | 0.01 | yes |
| 91 | 0.6 | mobile | yes | ✓ | 0.0 | 0.02 | yes |
| 91 | 0.9 | held | yes | ✓ | 0.0 | 0.02 | yes |
| 91 | 0.9 | mobile | yes | ✓ | 0.0 | 0.02 | yes |
| 103 | 0.6 | mobile | no | ✗ | 0.0 | 0.07 ! | no |
| 103 | 0.6 | mobile | yes | ✗ | 0.0 | 0.04 | no |
| 103 | 0.9 | mobile | yes | ✓ | 0.0 | 0.02 | yes |
| 103 | 0.9 | mobile | yes | ~ | 0.0 | 0.01 | no |
| 108 | 0.6 | mobile | no | ✓ | 0.0 | 0.01 | no |
| 108 | 0.6 | mobile | no | ✗ | 0.0 | 0.03 | no |
| 108 | 0.9 | mobile | yes | ~ | 0.0 | 0.01 | no |
| 108 | 0.9 | mobile | yes | ✗ | 0.0 | 0.01 | no |

One line where both seeds agree. *Notes*: ✓ both keys once, no other, each within 20 ms and with a key speed within 20% of 0.25 m/s; ~ only the right keys, but too late, too early or too softly; ✗ other keys too. They say nothing about the body. *Into the body* is the deepest contact as defined above (limit 1 mm). *Beyond a joint limit* is the worst of all joints (limit 0.05 rad as for the repeated notes, more than for plans because the limits of the simulated joints are springs). "!" marks what is over a limit. *Accepted* needs all of it: a possible plan, the right notes and a body within its limits.

Of 24 performances, 15 came from possible plans, 11 had the right notes, and 9 are accepted: all eight one-octave leaps, and one of two seeds two octaves up in 0.9 s. The other two with the right notes came from impossible plans, and in one of them the arm was also 1.2 mm in the body. The effort of a plan that is not accepted is not the effort of a leap as wanted.

What follows holds for this model, these nine numbers per plan and 120 plans per search. That a search found nothing does not show that nothing exists.

- **One octave was played without trunk movement.** The searches that could use the trunk came out between 4% cheaper and 23% dearer than keeping still, which was open to them too. That is the error of the search, not a cost or a gain of moving.
- **Two octaves up and to the highest key, plans were found only with trunk movement.** With the trunk still, the hand got 59 to 66% of the way in every plan tried. With it, five of eight searches found a possible plan, but only one of these was accepted when played.
- **Haste is paid for by trunk and legs.** Two octaves up in 0.6 s took three times the effort of 0.9 s in the only possible plan found, and for the highest key no feasible plan was found in 0.6 s.
- **Free support hides most of the effort.** Clamping the trunk leaves out almost three quarters of it, even in the leap that was played without trunk movement.
- **Two octaves down, feasible plans were found only with a moving trunk.** With the trunk still, every plan found lacked torque, and most also pushed the upper arm 2 to 9 mm into the body. With a mobile trunk both searches found a possible plan for 0.9 s, but a neighbouring key sounded when it was played. For 0.6 s no feasible plan was found.

**Trunk angles next to a pianist's.** `leap_angles.py` puts virtual markers on the body and measures the plans with the same function as recorded markers ([upper_body_motion](../upper_body_motion/README.md)). Degrees moved during a leap by the mobile trunk, and the width from the 5th to the 95th percentile of eight performances by one pianist:

| | One octave | Two octaves up, highest key | Two octaves down, 0.9 s | Pianist |
| --- | ---: | ---: | ---: | ---: |
| Forward and backward | 1 to 5 | 1 to 11 | 0 to 3 | 15 to 37 |
| Sideways | 0 to 5 | 1 to 16 | 3 to 7 | 11 to 25 |
| Turn against the pelvis | 1 to 2 | 2 to 6 | 3 to 8 | 5 to 11 |

So the plans stay within the size of movement seen in one pianist, and lean to the side the hand goes to. This is a check of plausibility, not a validation: a pianist's whole piece is set beside a single leap, the pieces were different, and expressive movement is in one and not in the other. The markers were not used to tune anything.

Limits: the bench does not move and the pelvis cannot be planned, only one finger plays, the other arm hangs at its keys, the search has nine numbers and the shape of the path is fixed, so a pianist's leap may be cheaper. Efforts are those of the plans, not of the performances.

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
