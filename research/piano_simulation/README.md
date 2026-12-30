# Muscle-driven hand on a piano key (research prototype)

For #227. One right hand moved only by muscles strikes one piano key in MuJoCo. It is a separate Python experiment: the Rust program does not use it, and nothing here changes a fingering.

**Not validated against people.** The checks below show that the equations are solved correctly and how much the result depends on uncertain numbers. They do not show that the model moves, tires or loads its joints like a pianist.

There are two models. The hand on a fixed elbow (`model.py`) is the diagnostic pilot of #227, so conclusions about effort stop at the elbow there. The seated whole body (`body.py`) has both arms, trunk, pelvis, legs, bench and floor. `body_piano.py` puts keys in front of it. `pedal.py` adds the damper pedal; the other two pedals are missing. See [Whole body](#whole-body).

## Run

Tested with Python 3.13 on Linux only. The peak memory in the report is left empty on Windows.

```sh
python3 -m venv /tmp/piano && . /tmp/piano/bin/activate
pip install -r requirements.txt
python -m unittest test_piano_simulation test_keyboard    # about 10 s
python validate.py                           # about 30 s on 4 cores, writes reference/validation.json
python make_reference.py                     # writes reference/stroke.json
python -m unittest test_body test_body_piano test_pedal  # about 2 min
python -m unittest test_repetition test_leap test_chord  # about 4 min
python -m unittest test_field                 # about 20 s, one test is left out without torch
python validate_body.py                      # about 10 s, writes reference/body.json
```

```python
from model import PianoHand
sim = PianoHand(aim=(2,))            # index finger over the key
sim.reset(seed=0)
events = sim.step([0.0] * 39)        # 39 muscle excitations in [0, 1], 1 ms
sim.state(); sim.contacts(); sim.diagnostics(); sim.provenance()
```

| File | Content |
| --- | --- |
| `model.py` | Hand, work and energy records, snapshot, replay |
| `keyboard.py`, `keyboard.json` | Shape of a keyboard: where each key is, how wide, long and high. No physics in it |
| `keys.py` | Key mechanics and note events, shared by the hand and the whole body |
| `parameters.json` | Every number we chose: value, range, unit, source |
| `control.py` | Reference controller: joint path to muscle excitations |
| `score.py` | Wanted notes against played notes: missed, extra, errors |
| `validate.py` | Physical checks, time-step study, sensitivity |
| `body.py` | Seated whole body: posture, supports, static balance, holding still |
| `body_piano.py` | The whole body plays keys with both hands |
| `validate_body.py` | Balance, segment masses and holding still in numbers |
| `repetition.py`, `study.py` | Repeated notes: one plan, one search, all searches (#228) |
| `leap.py`, `leap_angles.py` | Leaps with a fixed and with a moving trunk, and their joint angles by the definitions of #165 (#228) |
| `chord.py`, `posture.py` | Chords with every set of fingers, and hands that leave the neighbour keys alone (#228) |
| `extensor.py` | The tendons that straighten the fingers, split into a slip to the middle and one to the end joint (#377) |
| `passing.py` | The right thumb passes under the hand (#227) |
| `field.py` | Distance between thumb and fingers: MuJoCo's search against learned fields (#377). Fitting needs `torch`, which is not in `requirements.txt` |
| `report.py` | Tables of the searches |
| `choice.py` | Repeated notes where the search picks the finger of every note (#228) |
| `transfer.py` | Kept plans at tempos and speeds that were not searched (#228) |
| `runs.py` | Result files that refuse results of other code or budgets |
| [`EXPERIMENTS.md`](EXPERIMENTS.md) | What the searches found |

## Which software, and why

Checked on 2026-12-24. All are Apache-2.0. No model file is copied into this repository; `pip` fetches it.

| Project | Revision | Finding | Use |
| --- | --- | --- | --- |
| [MuJoCo](https://github.com/google-deepmind/mujoco) | 4.2.0 (head `f282b94`) | Muscles with activation dynamics, force-length-velocity curves and wrapped tendons | Physics engine |
| [MyoSim](https://github.com/MyoHub/myo_sim) | 0.3.0 (head `47a8413`) | The hand models of MyoSuite as a small package; allows MuJoCo 4 | MyoHand: 23 joints, 39 muscles |
| [MyoSuite](https://github.com/MyoHub/myosuite) | 3.1.0 (head `16bee1a`) | Needs MuJoCo below 4 and MyoSim 0.2.5, and brings many packages for its own training tasks | Not used directly |
| [RoboPianist](https://github.com/google-research/robopianist) | 1.0.10 (`0d9736c`) | Robot hands with motors; keys are springs without a hammer or friction | Key values only, for comparison |
| [OpenSim](https://github.com/opensim-org/opensim-core) | 4.6 (head `7e60ab5`) | Reference tool for muscle models; a second engine without the contact set-up needed here | Not used; no cross-check was run |

Related work: [MUSIC](https://arxiv.org/abs/2604.23886) (2026) plays pieces with a changed MyoHand and reinforcement learning on a GPU. It names fatigue as a limitation, and we found no repeated-note analysis in it.

## Model

`M(q) q'' + bias(q, q') = R(q)^T F_muscle + passive + J(q)^T F_contact`, where the bias holds Coriolis forces and gravity. SI units.

**Hand.** The elbow is fixed in space and the upper arm lifted by 0.45 rad. Forearm rotation, wrist and all fingers move. Muscles follow MuJoCo's Hill-type model with a stiff tendon; their curves, strengths and paths are MyoSim's. We changed four things:

- Finger inertia. MyoSim puts the centre of mass of every finger segment on the joint, gives each segment 1e-4 kg m² and each joint as much again: about seven times too much for a straight finger at the knuckle and hundreds of times for a fingertip. We use the masses and moments of inertia that [Wu et al. (2008)](https://doi.org/10.1016/j.jbiomech.2007.09.025) calculated from the measured dimensions of an index finger with its flesh.
  - *Taken from the paper:* mass and the three principal moments of inertia of each segment, about its centre of mass.
  - *Our approximations:* the centre of mass lies half-way along the segment; all four fingers get the index finger's values, although in the model the middle finger is 8% longer, the ring finger 3% and the little finger 13% shorter; every joint gets 5e-6 kg m² of armature to steady the numerics. At the knuckle that is 8% of the total, but at the end joint it is about ten times the segment's own inertia. [EXPERIMENTS.md](EXPERIMENTS.md) repeats the searches with a tenth, half and twice the armature and with fingers as heavy as their length suggests.
  - The thumb is as in MyoSim.
- Joint damping. MyoSim uses 0.05 N m s/rad at every finger joint. Measured values are about 0.003 at the knuckle while tapping, and 0.0008 to 0.0018 relaxed. With 0.05 at the knuckles, the same excitations give a stroke at 0.16 instead of 0.20 m/s.
- Passive joint stiffness. MyoSim has none. We add measured values for the fingers and the same for the thumb.
- Neighbouring fingers. A share (0.1, assumed) of the excitation of the long finger muscles also reaches the next finger.

**Key.** A hinge with inertia, balance force, friction and damping. When the key passes 8 mm, the hammer flies off: the key loses the hammer's inertia and that kinetic energy leaves the system. When the key rises above 5 mm, the hammer is picked up again and the key can sound again. The hammer is not a body of its own, so check, repetition lever and string are not simulated. A note's speed is the key's speed at 8 mm.

The two hammer events are a first-order approximation. Their time and speed are interpolated to the crossing, but the inertia changes at the end of that step, so up to 1 ms late; in the reference stroke the speed differs from the interpolated one by about 0.001 m/s. Letting go keeps the key's speed; picking up keeps its angular momentum and loses energy.

**Size.** `PianoHand(size=0.9)` makes the arm and hand smaller in every direction and keeps the keys. Lengths and moment arms grow with size, muscle force with its square, joint torque, stiffness, damping and mass with its cube, moments of inertia with its fifth power. Real hands of different size also differ in shape and strength.

**Left out.** Contact between fingers, shoulder and elbow movement, finger pulp beyond a soft contact, elastic tendons, the tissue that couples the last two finger joints, pain and fatigue.

## Keyboard shape

`KeyboardGeometry` describes 88 keys and depends on nothing else here, so a fingering program or a 3-D view can use it too; `keyboard.json` holds the numbers with their sources. Give other values for other instruments, or `scaled(0.94)` for narrow keys.

```python
from keyboard import KeyboardGeometry
piano = KeyboardGeometry()
piano.distance(60, 64), piano.distance(64, 65)   # 0.0470 and 0.0235 m: not proportional to semitones
piano.parts(61)                                  # boxes of C sharp: left, right, front, back, heights
```

| Size | Value | Basis |
| --- | ---: | --- |
| White key width, gap between white keys | 22.5, 1.0 mm | chosen by the project owner (2026-12-24, pull request 241), who accepts a gap of 1.0 to 1.08 mm without new runs (2026-12-28, pull request 376); all runs use 1.0 mm, none was made at 1.08 mm |
| White key pitch, octave, 88 keys | 23.5, 164.5, 1221 mm | follow from these. DIN 8996 (1985): 23.6 mm including machining allowance, 165.2, 1227 mm |
| Floor to white key tops | 730 mm | chosen by the project owner (2026-12-24); `key_height` of `BodyPiano`, not part of the shape |
| White key length, wide front part | 150, 50 mm | DIN 8996 |
| Black key length, width | 95, 11.5 mm | DIN 8996 |
| Black key height, front and back | 13, 11 mm | DIN 8996 |
| Gap beside black keys | 1.0 mm | assumed, as between white keys |
| Black keys off the line between white keys | 2.1 mm in the group of two, 3.1 and 0 mm in the group of three | assumed, not in DIN; gives equally wide white tails within each group |
| Key dip | 10 mm, white and black | assumed, not in DIN; in `parameters.json` with the other mechanics |

White and black keys turn about the same line, so a black key's lever is 50 mm shorter. Weight, inertia, damping and dip apply at the front edge of either kind.

**Downweight.** 55 g at the lowest key, falling evenly to 50 g at the highest. The range was chosen by the project owner (2026-12-24); the even fall, and equal weights for black and white keys, are our assumptions. It means the weight that just sinks a key as far as the let-off. Friction stays at 15 g, so the upweight runs from 25 to 20 g. The single hand's key has no pitch and needs 51 g, inside the range.

## Checks

From `reference/validation.json` (Xeon 2.10 GHz, 4 cores), and repeated in smaller form by the tests.

| Check | Result |
| --- | --- |
| Moment arms against the slope of muscle length, 20 random postures | largest gap 2.4e-9 m |
| Both sides of the equation of motion, with key contact | largest gap 2.5e-6 N m |
| Muscle force and activation rate against the formulas written out again | equal to 6 decimals |
| Weight that just sinks / just lets the key rise (set: 50 / 20 g) | 51 / 20 g |
| Free return from key bed to 5 mm | 50.1 ms, separate integration 50.4 ms |
| Same with RoboPianist's key values | 31.7 ms, separate integration 32.0 ms |
| Penetration, joint-limit overshoot in the reference stroke | 1.2 mm, 0.034 rad (tolerances 2 mm, 0.05 rad) |
| Replay and restore | bit for bit on one machine |

The same excitations at five time steps:

| Time step (ms) | Onset (ms) | Speed (m/s) | Energy not accounted for (mJ) |
| ---: | ---: | ---: | ---: |
| 2 | 267.9 | 0.247 | 2.49 |
| 1 (default) | 268.0 | 0.241 | 1.13 |
| 0.5 | 269.0 | 0.238 | 0.81 |
| 0.25 | 268.9 | 0.235 | 0.38 |
| 0.125 | 268.7 | 0.236 | 0.19 |

The unexplained energy falls about in step with the time step, as expected of a first-order method. At 1 ms it is 0.4% of the positive muscle work. That work itself is 0.32 J at 1 ms and 0.36 J at the other steps, so the movement after the note is less certain than the note. The peak contact force is 2.6 to 2.7 N. The tests ask for the same key speed within 0.005 m/s between 1 and 0.5 ms and between 0.5 and 0.25 ms.

**Sensitivity.** Each parameter was set to the ends of its range, once with the same excitations and once with the controller adapting. Starting from 0.241 m/s, the largest changes with the same excitations come from the rise of the key's weight with depth and key mass (0.06 each), key damping (0.05) and finger damping (0.04). At the upper end of the knuckle's damping and of the enslaving the same excitations no longer sound the note; with the controller adapting they do. A conclusion about playing technique should hold across these ranges.

## Known problems

- **Weak against measured force.** The largest steady downward force the model can produce in this posture is 1.6, 14.8, 12.2, 3.4 and 11.3 N for thumb to little finger. Pianists reached 64 N (28 to 100) in finger flexion ([Furuya et al. 2015](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4621510/)). The tasks differ, but the thumb and ring finger values look too low. In this single-hand model the thumb does not play a note yet.
- **Forearm.** Beyond about 1.1 rad of pronation MyoHand's pronator teres turns into a supinator, so we stay at 1.0 rad and lift the upper arm.
- **The controller is a tool, not a person.** It knows the whole state. At a wanted 0.25 m/s it strikes the reference note 18 ms late and at 0.24 m/s, and end joints of idle fingers sag. Muscles need time to follow, so it chooses commands by where they bring the activations five commands later. Aiming only one command ahead made the commands chatter, and plans then worked at one time step and failed at another. A finger on a key also moves the key, so part of the key's inertia counts when it is off its plan; without that light fingers hardly sound a note. The end joints of the fingers have no muscle of their own and, being light, would count most when torque errors are weighed by inertia. The rest of the finger was then bent to serve them, and slid off the key; so they count only 30%. The muscles that lift a finger also straighten it, so the plan lifts it at both knuckle and middle joint. For faster playing see [EXPERIMENTS.md](EXPERIMENTS.md).
- **Unmeasured values.** Of the numbers in `parameters.json`, most are marked `assumed`. Touch weight, let-off and return were not measured on an instrument (#127).

## Whole body

`SeatedBody` loads MyoSim's `myofullbody` (Apache-2.0, 416 muscles) and adds a bench. It has 77 free coordinates; 51 more joints follow them by fixed polynomials. Bench and floor push only through contact with friction, and nothing else holds the body up.

```python
from body import Holder, SeatedBody
body = SeatedBody(bench=0.46)
q, miss = body.sit(key=0.73, lean=0.0)     # posture with the fingertips at key height
result = body.balance(q)                   # activations and support forces
rows = Holder(body, q).hold(2.0)           # simulate; muscles alone keep the posture
```

**How the load is shared.** `balance` minimises `|unbalanced|² + 0.001 (Σa² + Σ(f / 400 N)²)`, with activations `a` and forces `f` along the four edges of each contact's friction cone. So balance holds nearly, not exactly, and the support forces have a price of their own. The result is not the smallest possible muscle effort. The controller weighs each equation by inertia and gives muscle activity a price 300 times higher. With the lower one, all muscles worked for small errors of the light fingers, and the index fingers folded while the body held still.

**What moves.** Lumbar spine, shoulders, elbows, forearms, wrists, fingers, hips, knees and feet. The five lumbar joints share the bending in fixed proportions. Collarbone and shoulder blade follow the upper arm, so a free shrug is impossible. Chest, neck and head are one rigid piece.

**What we changed**, all undone by `as_shipped=True`:

- *Segment masses.* MyoSim's head and neck are 2.8% of the body and the trunk 56%. We scale each segment to the measured shares for men, for example 6.9% and 43.5% ([de Leva 1996](https://ebm.ufabc.edu.br/wp-content/uploads/2013/12/Leva-1996.pdf), table 4). The total stays 84.3 kg. Centres of mass within segments stay as they are.
- *Finger inertia.* The fingers other than the thumb get the published values of the single hand (see above), 3% more after the scaling of the hand.
- *Overstretched abdominal muscles.* In plain standing, rectus abdominis and one external oblique bundle pull passively with 104% and 226% of their strength. The back muscles must fight this all the time. We remove the passive force of these four muscles.
- *Knuckles.* MyoSim's knuckles stop when straight and turn at most 15° sideways. We take the means that 31 adults reached by themselves ([Latz et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC6436119/)): 22 to 31° beyond straight, and up to 48.5° outwards for the little finger. The study does not say from where it counts sideways turns, and its row for the middle finger with a straight wrist repeats another row, so we use the rows for a bent wrist there.
- *The little finger's own muscles.* MuJoCo derives the length of a muscle's fibres from the range over which it is said to work. For three small muscles of the little finger that range is only a few millimetres, so their fibres came out at 11, 13 and 22 mm. The lumbrical alone then pulled a finger spread by 35° back with 0.09 to 0.17 N m, more than the finger's other muscles could hold in most of the postures we tried. We use 50.1 and 23.6 mm (Jacobson et al. 1992, as listed by [Wang et al. 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4155599/)) and 37.7 mm ([Mirakhorlo et al. 2016](https://research.tudelft.nl/files/4755868/Anatomical_parameters_for_musculoskeletal_modeling_of_the_hand_and_wrist.pdf), one hand of an 87-year-old woman). The single hand of `model.py` still has MyoSim's values; it was only used with fingers that hardly spread.

The upper thigh's contact shape is also 1.5 cm slimmer, because it hung below the pelvis shape and tipped the body off the bench.

| Sitting still, hands at key height | Our settings | As shipped |
| --- | ---: | ---: |
| Sum of squared activations | 1.09 | 19.75 |
| Mean / largest back muscle activation | 0.06 / 0.21 | 0.30 / 1.00 |
| Weight carried by the feet | 24% | 21% |

As shipped, sitting needs the back at full strength, which cannot be right, so any effort result for the trunk would have been about this flaw. A textbook page gives about 25% of the weight on the feet for relaxed upright sitting ([Cornell notes](https://ergo.human.cornell.edu/DEA3250Flipbook/DEA3250notes/sitting.html)). Our 24% agrees, but the split follows from the cost above and from the posture. Treat it as plausible, not as validation.

| Check | Result |
| --- | --- |
| Support forces against body weight | 826.64 N both |
| Offset between the point of support and the centre of mass | below 0.001 mm |
| Largest unbalanced force / joint torque | below 0.000001 N / 0.004 N m |
| Weight of the balance term changed 10 times up and down, price of support 4 times | feet 24 to 25%, sum of squares 1.04 to 1.23, back mean 0.059 |
| Acceleration of the tied joints, including the part from their curvature | equals finite differences |
| 5 N upward on each middle finger | bench and floor carry 10 N less |
| Holding still for 2 s by muscles only | seat 665 N + feet 162 N; centre of mass within 0.4 cm. In the first second the feet carry only 35 to 42 N and the effort is 4.7 to 4.9 instead of 1.1 |

**Limits.** No comparison with people has been made. Seat and thigh are stiff simple shapes, not soft tissue. Some joints drift slowly while holding still (end joints of the fingers by up to 0.23 rad after 2 s, the rest less). Leaning the lumbar spine 0.2 rad forward raises the effort from 1.1 to 8.6; how much of that is real is unknown, because ligaments and the disc's own stiffness are missing. The controller knows the full state.

**Playing.** `BodyPiano` puts part of the keyboard in front of the body, which sits at its middle. Every key within four semitones of the hand's notes is there, black ones included, so wrong keys can sound. The player settles on the bench, then follows planned fingertip paths with 416 excitations.

```python
from body_piano import BodyPiano, Performer, Place
from control import Stroke
piano = BodyPiano((Place("r", 3, 79), Place("l", 3, 50)))     # middle fingers on G5 and D3
Performer(piano, piano.ready(), {0: [Stroke(3, 0.3, 0.25)], 1: [Stroke(3, 0.5, 0.25)]}, 0.8).play()
[(piano.keys[e.key], e.kind, e.time, e.velocity) for e in piano.events]
```

Wanted speed 0.25 m/s; "2" to "5" are fingers, "1" the thumb. No wrong key sounds in any of these:

| Task | Wanted onsets (s) | Played (s) | Speed (m/s) |
| --- | --- | --- | --- |
| Right G5, then left D3 (3, 3) | 0.300, 0.500 | 0.298, 0.498 | 0.27, 0.27 |
| G5, then G6 with the same finger (3) | 0.250, 1.050 | 0.248, 1.047 | 0.27, 0.27 |
| G5, then B flat 5 (black) with the same finger (3) | 0.250, 0.850 | 0.248, 0.846 | 0.27, 0.26 |
| Third E flat 5 and G5 (2 on black, 4 on white) | 0.300 | 0.297, 0.292 | 0.26, 0.30 |
| Trill E5, G5, E5 (2, 4, 2) | 0.300, 0.465, 0.630 | 0.302, 0.465, 0.625 | 0.20, 0.25, 0.27 |
| C5 alone (thumb) | 0.300 | 0.302 | 0.22 |
| C5 E5 G5 (1, 3, 5) in the right hand | 0.300 | 0.301, 0.293, 0.301 | 0.24, 0.31, 0.21 |
| then C3 E3 G3 (5, 3, 1) in the left | 0.400 | 0.407, 0.394, 0.401 | 0.12, 0.31, 0.24 |

Two things failed. The leap from G5 to G6 in 0.5 s struck both keys (0.248 and 0.761 s, 0.27 and 0.17 m/s), but an idle finger then also sounded F6 softly (0.11 m/s). In a trill with fingers 3 and 5 on F5 and A5 the idle ring finger sounded the key between them.

What made several fingers of one hand work:

- Idle fingers and thumbs are held 8 mm higher, also above a black key that lies below them. At the 25 mm used before, with the knuckle nearly straight, no set of muscle activations holds the fingers still; heavy fingers only hid that.
- The controller plans with activations that a muscle can reach within five intervals of 2 ms, follows the plan 8 ms ahead of time and counts 30% of the key's inertia when a finger on a key is off its plan.
- Muscle activity has a price of its own (see above). With less, all muscles strained to remove small errors that they cannot remove, and light fingers were flung aside.
- The end joints of the fingers count as if they were 30 times heavier. No muscle moves them alone, and being light they would count most, so the rest of the finger was bent to serve them and curled up.
- The finger lifts with its middle joint more than with the knuckle, and presses on the key bed with 0.5 N instead of 2 N, so it leaves the key about 50 ms sooner.
- The springs of the finger joints rest in a slightly bent hand, as in the single hand, not in a straight one.
- The arm hardly follows a stroke. When it did, the other fingers had to move against it, their knuckles bent back and their middle joints curled up.
- What the muscles cannot supply is shared out so that the accelerations stay as right as possible, those of the fingertips above all (`Holder.excitation`).
- The finger comes down on the key before it takes it along, and the plan includes the force to accelerate the key. With its hammer a key is heavier than a finger, and one that is hit in flight stops the finger.
- Joint ranges hold while the hand is spread over its keys. In a hand whose thumb plays, the longer fingers reach further into the keys (`INTO_WITH_THUMB`, assumed).

This shows that the model can play while it balances. It says nothing yet about good technique: which joints move is our choice (`FROM_THE_FINGER`, `FROM_THE_ARM`), the trunk only holds still, and holding idle fingers up costs effort that a pianist may not spend. Passing the thumb under works for an octave going up, with the end joints of the fingers at their limit (see below).

**Wide hands.** Chords and octaves need more than a usual hand at the right place. `posture.py` finds hands whose playing fingers have room beside the neighbour keys, `ready(begin=...)` starts from them, and `aim=True` keeps the tips over their keys while the body settles. With them thumb and little finger play an octave without touching a key between. [EXPERIMENTS.md](EXPERIMENTS.md) tells which fingers can play which chord.

**Thumb under.** The shapes of the fingers do not collide with each other in this model, so a plan for the fingertips alone sends the thumb 10 mm deep through the fingers that it passes. `passing.guide` plans around them: it looks for the calmest way of arm and hand, over the whole passage at once, that keeps the tips on their keys and 4 mm of room for the thumb. Fingers without a note only have to stay above the keys. With it the right hand plays a whole octave going up (1-2-3-1-2-3-4-5) at 0.3 to 0.5 s from note to note, and seven notes with the thumb after the ring finger (1-2-3-4-1-2-3) at 0.4 and 0.5 s, without the thumb touching another finger. 274 of 384 tries passed all limits at both time steps, and each of the 96 hands has such a try. Speed and length can be wanted for each note: the octave at 0.4 s also passed soft, loud, growing, accented and detached in some of the tries. For loud notes a finger that has just come to its key goes on into it without a stop. Fingers still press on keys beside their own for a moment, which is measured but does not make a try fail. For this the tendons that straighten the fingers are split (`SeatedBody(slips=True)`, off by default; chords and leaps were made without): MyoSim's single tendon pulls the end joint straight whenever the finger is lifted, while the slip to the end joint of a hand goes slack when the middle joint bends. It needs steps of 0.5 ms. With the same steps and the same plan, that of an earlier version, 15 of 384 tries passed all limits at the usual step with the single tendon and 266 with the split one. This is a finding about the model. The muscles keep the length and speed of the single tendon, so their effort with split tendons is not that of a person. [EXPERIMENTS.md](EXPERIMENTS.md) has the counts. Going down, with the middle finger over the thumb, 74 of 285 tries passed, and with the ring finger over it none of 66. Black keys and the left hand have not been tried.

**Damper pedal.** With `pedal=DamperPedal()` the right foot stands with its heel on the floor and its ball over the pedal. The ankle and the rest of the leg press it with muscles, while the other foot and the bench carry the body.

```python
from pedal import DamperPedal, Press
from posture import clear_starts
piano = BodyPiano((Place("r", 1, 72), Place("r", 3, 76), Place("r", 5, 79)), pedal=DamperPedal())
chord = {i: [Stroke(3, t, 0.25, hold=0.25, up=0.08) for t in (0.3, 0.95)] for i in range(3)}
start = clear_starts(piano, 1)[0]                              # about a minute
piano.aside[:], piano.deeper[:] = start["aside"], start["deeper"]
Performer(piano, piano.ready(begin=start["begin"], aim=True), chord, 1.3, pedal=[Press(0.42, 0.95, move=0.12)]).play()
piano.pedal.events
```

The triad is struck twice, by a hand chosen for the room it leaves beside the neighbour keys; with the usual hand the idle ring finger also sounds the F. The pedal passes the depth at which the dampers count as lifted at 0.436 s (wanted 0.420), after the first chord, and passes it again on its way up at 0.957 s (wanted 0.950), with the second one. No wrong key is struck. These are times of events, not sound: there are no strings, no dampers and no ringing in the model, so it cannot show whether the chords are heard as joined.

Depths and forces hold at the load point, `load_inset` behind the front end. The foot rests on the end itself, which moves further with less force; the plan converts both. The time at which the dampers come down again must lie within the simulated time; the foot may still be rising when the simulation ends. A press that ends later is refused, and so is a pedal that the foot cannot reach or would only meet beside its end.

| Pedal value | Used | Range | Basis |
| --- | --- | --- | --- |
| Height above the floor | 65 mm | 46 to 87 mm | nine pianos, a technician's measurements |
| Travel | 22 mm | 20.6 to 24.6 mm | the same |
| Force at the bottom | 40 N | 30 to 60 N | measured 25 mm from the end, player piano builder |
| Force at rest, friction, mass, damping, lever, width, place | see `pedal.json` | see there | assumed |

The sources are a forum and a builder's web page, not a standard or a paper. Dampers are simply on or off; half pedal is not modelled, nor are sound, the soft pedal and the sostenuto pedal. The foot has no shoe, and since its contact shape is two rods with a gap, the end of the pedal is wider for the contact than it is drawn.

Settling matters. Pulled back for ever to a computed posture that the bench does not quite allow, the model kept its hip flexors at 0.84 and spent almost three times the effort of sitting (4.9 instead of 1.8).

With other jobs on the machine, set `OMP_NUM_THREADS=1`; the matrices are small and competing threads make it many times slower.

## Sources

- Jindrich, Balakrishnan, Dennerlein 2004, [Finger joint impedance during tapping on a computer keyswitch](https://stacks.cdc.gov/view/cdc/214530/cdc_214530_DS1.pdf)
- Tsakonas et al. 2023, [Parameter estimation of a model describing the human fingers](https://wrap.warwick.ac.uk/182491/)
- Halaki, O'Dwyer, Cathers 2006, [Joint mechanics at the human wrist](https://core.ac.uk/download/41231875.pdf)
- Gillespie, [thesis, chapter 3](https://public.websites.umich.edu/~brentg/Publications/Thesis/Chapter3.pdf) (citing Dijksterhuis for the key's mass)
- Somma, Roudet, Fabre 2024, [Pianist-controlled engaged mass](https://doi.org/10.1051/aacus/2024063)
- DIN 8996, January 1985, Klaviatur für Pianos und Flügel, sections 1 to 3, read from a scan
- F. Gadd, [Sustain pedal height and travel](https://my.ptg.org/discussion/sustain-pedal-height-and-travel), Piano Technicians Guild forum
- G.-W. Raes, [Player piano pedal robot](https://www.logosfoundation.org/instrum_gwr/pedal.html), Logos Foundation
- Zatsiorsky, Li, Latash 2000, [Enslaving effects in multi-finger force production](https://pure.psu.edu/en/publications/enslaving-effects-in-multi-finger-force-production/)
