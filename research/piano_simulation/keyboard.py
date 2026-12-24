"""Shape of a piano keyboard, apart from its mechanics. Lengths in m, notes as MIDI numbers.

x runs from the left edge of the lowest key to higher notes, y from the front edge of the white
keys towards the fallboard, z upwards from the white key tops at rest.
"""
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path

STANDARD = {name: entry["value"] for name, entry in json.loads(
    (Path(__file__).with_name("keyboard.json")).read_text(encoding="utf-8")).items() if name != "comment"}
BLACK = (1, 3, 6, 8, 10)
WHITE_BEFORE = (0, 1, 1, 2, 2, 3, 4, 4, 5, 5, 6, 6)     # white keys of the octave below each pitch class


@dataclass(frozen=True)
class Box:
    """Part of a key seen from above, with the height of its top at the front and at the back."""
    left: float
    right: float
    front: float
    back: float
    front_height: float
    back_height: float

    def overlaps(self, other, touch=1e-9):
        return (min(self.right, other.right) - max(self.left, other.left) > touch
                and min(self.back, other.back) - max(self.front, other.front) > touch)


@dataclass(frozen=True)
class KeyboardGeometry:
    pitch: float = STANDARD["pitch"]                    # between middles of neighbouring white keys
    white_width: float = STANDARD["white_width"]        # of the surface, so less than the pitch
    gap: float = STANDARD["gap"]                        # beside black keys
    white_length: float = STANDARD["white_length"]
    head_length: float = STANDARD["head_length"]
    black_width: float = STANDARD["black_width"]
    black_length: float = STANDARD["black_length"]
    black_front_height: float = STANDARD["black_front_height"]
    black_back_height: float = STANDARD["black_back_height"]
    black_offsets: tuple = tuple(STANDARD["black_offsets"][str(c)] for c in BLACK)
    lowest: int = 21
    highest: int = 108

    def __post_init__(self):
        sizes = (self.pitch, self.white_width, self.white_length, self.head_length, self.black_width,
                 self.black_length, self.black_front_height, self.black_back_height)
        if not all(math.isfinite(v) for v in (*sizes, self.gap, *self.black_offsets)):
            raise ValueError("key sizes must be finite")
        if min(sizes) <= 0 or self.gap < 0 or self.white_width > self.pitch or self.head_length >= self.white_length:
            raise ValueError("impossible key sizes")
        if self.head_length + self.black_length > self.white_length:
            raise ValueError("black keys must not reach behind the white ones")
        if len(self.black_offsets) != 5 or not 0 <= self.lowest <= self.highest <= 127:
            raise ValueError("expected five black key offsets and a range of MIDI notes")
        if self.is_black(self.lowest) or self.is_black(self.highest):
            raise ValueError("a keyboard starts and ends with a white key")
        parts = {note: self.parts(note) for note in range(self.lowest, self.highest + 1)}
        if any(part.left >= part.right for boxes in parts.values() for part in boxes):
            raise ValueError("no room between the black keys")
        for note, boxes in parts.items():
            for other in range(note + 1, min(note + 4, self.highest) + 1):
                if any(a.overlaps(b) for a in boxes for b in parts[other]):
                    raise ValueError(f"keys {note} and {other} overlap")

    def scaled(self, factor):
        """The same keyboard with narrower or wider keys, such as 0.94 for a 6.1 inch octave."""
        return replace(self, pitch=self.pitch * factor, white_width=self.white_width * factor,
                       black_width=self.black_width * factor,
                       black_offsets=tuple(o * factor for o in self.black_offsets))

    @staticmethod
    def is_black(note):
        return note % 12 in BLACK

    def _white(self, note):
        """How many white keys lie between MIDI note 0 and this note."""
        return 7 * (note // 12) + WHITE_BEFORE[note % 12]

    @property
    def width(self):
        """Outer edge to outer edge."""
        return (self._white(self.highest) - self._white(self.lowest)) * self.pitch + self.white_width

    def middle(self, note):
        """x of the middle of a key."""
        self._check(note)
        x = (self._white(note) - self._white(self.lowest)) * self.pitch
        if self.is_black(note):
            return x - (self.pitch - self.white_width) / 2 + self.black_offsets[BLACK.index(note % 12)]
        return x + self.white_width / 2

    def distance(self, one, other):
        """Sideways distance between key middles, positive upwards. Not proportional to semitones."""
        return self.middle(other) - self.middle(one)

    def front(self, note):
        """y of the front edge of a key."""
        self._check(note)
        return self.head_length if self.is_black(note) else 0.0

    def height(self, note, y):
        """z of a key's resting top at distance y from the front of the white keys."""
        part = self.parts(note)[-1]
        share = (y - part.front) / (part.back - part.front)
        return part.front_height + min(1, max(0, share)) * (part.back_height - part.front_height)

    def parts(self, note):
        """The one or two boxes of a key: a white key has a wide head and a narrow tail."""
        x = self.middle(note)
        if self.is_black(note):
            half = self.black_width / 2
            return (Box(x - half, x + half, self.head_length, self.head_length + self.black_length,
                        self.black_front_height, self.black_back_height),)
        left, right = x - self.white_width / 2, x + self.white_width / 2
        head = Box(left, right, 0.0, self.head_length, 0.0, 0.0)
        for other in (note - 1, note + 1):
            if self.lowest <= other <= self.highest and self.is_black(other):
                edge = self.black_width / 2 + self.gap
                if other < note:
                    left = max(left, self.middle(other) + edge)
                else:
                    right = min(right, self.middle(other) - edge)
        return head, Box(left, right, self.head_length, self.white_length, 0.0, 0.0)

    def _check(self, note):
        if not self.lowest <= note <= self.highest:
            raise ValueError(f"note {note} is not on this keyboard")
