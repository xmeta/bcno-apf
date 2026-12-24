//! Learned choice of the hand that plays each note.
//!
//! Bidirectional LSTMs of the kind in `recurrent` read all notes of a score in
//! onset, then pitch order and give the log-odds that the left hand plays each.
//! Attacks that one hand could not strike are then split again, at the least
//! loss of log-odds. The fingers are solved afterwards, hand by hand.
use super::packed::Lines;
use super::recurrent::{check, threads, Member, Sizes};
use super::window::{inputs, times};
use super::Clock;
use crate::Note;

const FORMAT: &str = "BEM-1-hands-v1";
/// Keys and semitones one hand can strike at once: five fingers, and the
/// practical span from thumb to little finger.
const KEYS: usize = 5;
const SPAN: i32 = 15;
/// Largest attack that is split again; two hands have ten fingers.
const LARGEST: usize = 2 * KEYS;

#[derive(Clone, Debug, PartialEq)]
pub struct Hands {
    sizes: Sizes,
    members: Vec<Member>,
}

/// Whether one hand can strike the notes of `attack` that `mask` picks. The
/// notes rise in pitch.
fn fits(attack: &[Note], mask: usize) -> bool {
    let mut keys = (0..attack.len()).filter(|i| mask >> i & 1 == 1);
    let Some(low) = keys.next() else {
        return true;
    };
    let high = keys.next_back().unwrap_or(low);
    mask.count_ones() as usize <= KEYS && attack[high].p - attack[low].p <= SPAN
}

/// Change as little as possible of the log-odds so that each hand can strike
/// its part of one attack. An attack no two hands can strike stays as it is.
fn split(attack: &[Note], odds: &[f64], left: &mut [bool]) {
    let all = (1usize << attack.len().min(LARGEST)) - 1;
    let mine = left
        .iter()
        .take(LARGEST)
        .enumerate()
        .fold(0, |m, (i, &l)| m | usize::from(l) << i);
    if attack.len() > LARGEST || (fits(attack, mine) && fits(attack, all & !mine)) {
        return;
    }
    let gain = |mask: usize| -> f64 {
        let signed = |(i, o): (usize, &f64)| if mask >> i & 1 == 1 { *o } else { -o };
        odds.iter().enumerate().map(signed).sum()
    };
    let best = (0..=all)
        .filter(|&m| fits(attack, m) && fits(attack, all & !m))
        .max_by(|&a, &b| gain(a).total_cmp(&gain(b)));
    if let Some(best) = best {
        for (i, l) in left.iter_mut().enumerate() {
            *l = best >> i & 1 == 1;
        }
    }
}

impl Hands {
    /// Whether the left hand plays each note. Notes are in onset, then pitch
    /// order, with true pitches and no key struck twice at once.
    pub fn assign(&self, notes: &[Note], clock: &Clock) -> Result<Vec<bool>, String> {
        self.assign_with_logits(notes, clock).map(|(left, _)| left)
    }

    /// Raw aggregate f32 values and the legacy f64-split assignment from one
    /// forward evaluation of the caller's canonical slice.
    pub(crate) fn assign_with_logits(
        &self,
        notes: &[Note],
        clock: &Clock,
    ) -> Result<(Vec<bool>, Vec<[f32; 1]>), String> {
        check(&self.sizes, notes.len())?;
        let ms = times(notes, clock)?;
        let x: Vec<_> = (0..notes.len()).map(|t| inputs(notes, &ms, t)).collect();
        let mut odds = vec![[0f32; 1]; notes.len()];
        for member in &self.members {
            member.score(
                x.as_flattened(),
                &self.sizes,
                &mut odds,
                threads(notes.len()) > 1,
            )?;
        }
        let raw = odds;
        let odds: Vec<f64> = raw.iter().map(|o| f64::from(o[0])).collect();
        let mut left: Vec<bool> = odds.iter().map(|&o| o > 0.).collect();
        let mut start = 0;
        for attack in notes.chunk_by(|a, b| a.on == b.on) {
            let range = start..start + attack.len();
            split(attack, &odds[range.clone()], &mut left[range.clone()]);
            start = range.end;
        }
        Ok((left, raw))
    }

    /// The format name, the numbers of networks, hidden units and layers, then
    /// the weights of each network.
    pub fn decode(file: &[u8]) -> Option<Self> {
        let mut lines = Lines::new(file)?;
        if lines.next()?.text()? != FORMAT {
            return None;
        }
        let sizes = Sizes::decode(lines.next()?.text()?, 1)?;
        let members = (0..sizes.members)
            .map(|_| Member::decode(&mut lines, &sizes))
            .collect::<Option<_>>()?;
        lines.next().is_none().then_some(Self { sizes, members })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn attack(pitches: &[i32]) -> Vec<Note> {
        let note = |&p: &i32| Note { p, on: 0, off: 1 };
        pitches.iter().map(note).collect()
    }

    fn after_split(pitches: &[i32], odds: &[f64]) -> Vec<bool> {
        let mut left: Vec<_> = odds.iter().map(|&o| o > 0.).collect();
        split(&attack(pitches), odds, &mut left);
        left
    }

    #[test]
    fn possible_attacks_keep_their_hands() {
        // Crossed hands are possible, so they are left alone.
        let left = after_split(&[40, 44, 48, 52], &[-1., 2., -1., 2.]);
        assert_eq!(left, [false, true, false, true]);
    }

    #[test]
    fn wide_or_crowded_attacks_are_split_at_the_least_loss() {
        // Two octaves in one hand: the least certain note moves.
        assert_eq!(after_split(&[40, 64], &[-0.5, -3.]), [true, false]);
        // Six keys in one hand.
        let left = after_split(&[60, 61, 62, 63, 64, 65], &[-1., -2., -2., -2., -2., -2.]);
        assert_eq!(left, [true, false, false, false, false, false]);
    }

    #[test]
    fn impossible_attacks_stay_as_they_are() {
        assert_eq!(
            after_split(&[21, 60, 108], &[1., -1., -1.]),
            [true, false, false]
        );
        let many: Vec<i32> = (40..51).collect();
        assert_eq!(after_split(&many, &[-1.; 11]), [false; 11]);
    }
}

#[cfg(test)]
mod raw_logits_panel {
    use super::*;
    #[test]
    fn actual_model_raw_and_legacy_split_agree() {
        let zeros = |n| vec!["0"; n].join(" ");
        for bias in ["-1", "0", "1"] {
            let mut rows = vec!["BEM-1-hands-v1".to_string(), "2 1 1".into()];
            for b in [bias, "-0.5"] {
                rows.extend([
                    zeros(98 * 96),
                    zeros(96),
                    zeros(96 * 4),
                    zeros(4),
                    zeros(4),
                    zeros(96 * 4),
                    zeros(4),
                    zeros(4),
                    zeros(2),
                    b.into(),
                ]);
            }
            let model = Hands::decode(rows.join("\n").as_bytes()).unwrap();
            let clock = Clock {
                divisions: 480,
                ..Clock::default()
            };
            let notes = (0..6)
                .map(|i| Note {
                    p: 50 + i,
                    on: 0,
                    off: 1,
                })
                .collect::<Vec<_>>();
            // Frozen legacy body, no extra model or new assign in the comparison.
            let ms = times(&notes, &clock).unwrap();
            let x = (0..notes.len())
                .map(|t| inputs(&notes, &ms, t))
                .collect::<Vec<_>>();
            let mut odds = vec![[0f32; 1]; notes.len()];
            for member in &model.members {
                member
                    .score(x.as_flattened(), &model.sizes, &mut odds, false)
                    .unwrap();
            }
            let f64odds = odds.iter().map(|o| f64::from(o[0])).collect::<Vec<_>>();
            let mut old = f64odds.iter().map(|&o| o > 0.).collect::<Vec<_>>();
            split(&notes, &f64odds, &mut old);
            let (left, raw) = model.assign_with_logits(&notes, &clock).unwrap();
            assert_eq!(left, old);
            assert_eq!(
                raw.iter().map(|a| a[0].to_bits()).collect::<Vec<_>>(),
                odds.iter().map(|a| a[0].to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(model.assign(&notes, &clock).unwrap(), old);
        }
    }
}
