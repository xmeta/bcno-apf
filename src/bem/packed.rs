//! Model files of numbers in binary form, which are read faster than text.
//!
//! A packed file holds the lines of a text model. After the format name and a
//! line break, each line is one byte for its kind, four for its length and then
//! either its text or its numbers as `f32`, all in little-endian order.

const FORMAT: &[u8] = b"BEM-1-packed-v1\n";
/// Lines of at least this many numbers are stored as numbers.
const LONG: usize = 16;
const TEXT: u8 = b't';
const NUMBERS: u8 = b'n';

/// Bytes of the longest line that is read as text: names and sizes.
const NAME: usize = 256;

/// A line of a model file.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Line<'a> {
    Text(&'a str),
    /// Four bytes each.
    Numbers(&'a [u8]),
    /// A packed line that is cut short or of no known kind. It is neither text
    /// nor numbers, and nothing follows it.
    Damaged,
}

impl<'a> Line<'a> {
    pub(super) fn text(self) -> Option<&'a str> {
        match self {
            Self::Text(text) if text.len() <= NAME => Some(text),
            _ => None,
        }
    }

    /// The numbers of the line, if there are `len`. No more are stored.
    pub(super) fn numbers(self, len: usize) -> Option<Vec<f32>> {
        match self {
            Self::Text(text) => {
                super::kernel::numbers(text, len).filter(|numbers| numbers.len() == len)
            }
            Self::Numbers(bytes) => {
                let (numbers, _) = bytes.as_chunks();
                let read = || numbers.iter().map(|&b| f32::from_le_bytes(b)).collect();
                (numbers.len() == len).then(read)
            }
            Self::Damaged => None,
        }
    }
}

/// The lines of a model file, each read when it is asked for: a file can hold
/// many more lines than any model, and the decoders stop at the first wrong one.
pub(super) enum Lines<'a> {
    Text(std::str::Lines<'a>),
    /// What is left of a packed file.
    Packed(&'a [u8]),
}

impl<'a> Lines<'a> {
    /// None if the file is neither packed nor text.
    pub(super) fn new(file: &'a [u8]) -> Option<Self> {
        match file.strip_prefix(FORMAT) {
            Some(rest) => Some(Self::Packed(rest)),
            None => Some(Self::Text(std::str::from_utf8(file).ok()?.lines())),
        }
    }
}

impl<'a> Iterator for Lines<'a> {
    type Item = Line<'a>;

    fn next(&mut self) -> Option<Line<'a>> {
        match self {
            Self::Text(lines) => lines.next().map(Line::Text),
            Self::Packed([]) => None,
            Self::Packed(rest) => {
                let (line, after) = split(rest).unwrap_or((Line::Damaged, &[]));
                *rest = after;
                Some(line)
            }
        }
    }
}

/// The first line of the rest of a packed file, and what follows it.
fn split(rest: &[u8]) -> Option<(Line<'_>, &[u8])> {
    let (&kind, rest) = rest.split_first()?;
    let (len, rest) = rest.split_first_chunk()?;
    let len = usize::try_from(u32::from_le_bytes(*len)).ok()?;
    match kind {
        TEXT => {
            let (line, rest) = rest.split_at_checked(len)?;
            Some((Line::Text(std::str::from_utf8(line).ok()?), rest))
        }
        NUMBERS => {
            let (line, rest) = rest.split_at_checked(len.checked_mul(4)?)?;
            Some((Line::Numbers(line), rest))
        }
        _ => None,
    }
}

/// The packed form of a text model. The caller has read the text as a model,
/// which bounds its lines.
pub(super) fn pack(text: &str) -> Option<Vec<u8>> {
    let mut out = FORMAT.to_vec();
    let mut add = |kind: u8, len: usize, bytes: &[u8]| {
        out.push(kind);
        out.extend(u32::try_from(len).ok()?.to_le_bytes());
        out.extend(bytes);
        Some(())
    };
    for line in text.lines() {
        match super::kernel::numbers(line, usize::MAX) {
            Some(v) if v.len() >= LONG => {
                let bytes: Vec<u8> = v.iter().flat_map(|v| v.to_le_bytes()).collect();
                add(NUMBERS, v.len(), &bytes)?;
            }
            _ => add(TEXT, line.len(), line.as_bytes())?,
        }
    }
    Some(out)
}

/// Whether a packed file holds the lines of a text, with every bit of their
/// numbers.
pub(super) fn holds(packed: &[u8], text: &str) -> bool {
    let Some(mut lines) = Lines::new(packed) else {
        return false;
    };
    let same = text.lines().all(|text| match lines.next() {
        Some(Line::Text(line)) => line == text,
        Some(Line::Numbers(bytes)) => {
            let numbers = super::kernel::numbers(text, bytes.len() / 4).unwrap_or_default();
            numbers
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .eq(bytes.iter().copied())
        }
        Some(Line::Damaged) | None => false,
    });
    same && lines.next().is_none()
}

#[cfg(test)]
mod tests {
    use super::super::hands::Hands;
    use super::super::history::{pack_model, Learned};
    use super::*;
    use crate::allocations::peak;

    /// Numbers that a comparison of values would take for others, or that are
    /// easily rounded.
    fn text() -> String {
        let odd = ["-0", "0", "1e-45", "-1.17549435e-38", "16777217", "0.1"];
        let long: Vec<_> = odd.iter().cycle().take(40).copied().collect();
        format!("name\nlstm 1 2 0\n{}\n0.5\n", long.join(" "))
    }

    #[test]
    fn packed_lines_hold_every_bit() {
        let text = text();
        let packed = pack(&text).unwrap();
        assert!(holds(&packed, &text));
        let lines: Vec<_> = Lines::new(&packed).unwrap().collect();
        assert_eq!(lines[..2], [Line::Text("name"), Line::Text("lstm 1 2 0")]);
        let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        let expected = text.lines().nth(2).unwrap().split(' ');
        let expected: Vec<f32> = expected.map(|v| v.parse().unwrap()).collect();
        assert!(matches!(lines[2], Line::Numbers(_)));
        assert_eq!(bits(lines[2].numbers(40).unwrap()), bits(expected));
        assert_eq!(lines[3..], [Line::Text("0.5")]);
        // Zero without its sign is equal, but not the same.
        assert!(!holds(&packed, &text.replacen("-0 ", "0 ", 1)));
        assert!(!holds(&packed, &text[..text.len() - 4]));
        assert!(!holds(&packed, &format!("{text}\n")));
    }

    #[test]
    fn damaged_files_are_refused() {
        let packed = pack(&text()).unwrap();
        let whole = |file: &[u8]| Lines::new(file).unwrap().all(|l| l != Line::Damaged);
        let ends = (FORMAT.len()..=packed.len()).filter(|&n| whole(&packed[..n]));
        // Only a file that ends with a whole line can be read.
        assert_eq!(ends.count(), 5);
        let mut bad = packed.clone();
        bad[FORMAT.len()] = b'x';
        let lines: Vec<_> = Lines::new(&bad).unwrap().collect();
        assert_eq!(lines, [Line::Damaged]);
        assert!(Line::Damaged.text().is_none() && Line::Damaged.numbers(0).is_none());
        assert!(Lines::new(&[0xff, 0xfe]).is_none());
    }

    #[test]
    fn every_kind_of_model_keeps_every_bit() {
        use super::super::window::{FORMAT as WINDOW, INPUTS, OUTPUTS, PAIR, SHAPES, TRIPLE};
        let odd = ["-0", "0", "1e-45", "-1.17549435e-38", "0.1", "-999.99994"];
        let file = |head: &[&str], lengths: &[usize]| {
            let line = |&len: &usize| {
                let numbers: Vec<_> = odd.iter().cycle().take(len).copied().collect();
                numbers.join(" ")
            };
            let head = head.iter().map(ToString::to_string);
            let lines: Vec<_> = head.chain(lengths.iter().map(line)).collect();
            lines.join("\n")
        };
        let network = |outputs: usize| {
            let mut all = vec![INPUTS * 96, 96];
            all.extend([96 * 4, 4, 4].repeat(2));
            all.extend([2 * outputs, outputs]);
            all
        };
        let shapes = SHAPES.iter().flat_map(|&(a, b)| [a * b, b]);
        let window: Vec<_> = shapes.chain([PAIR, TRIPLE]).collect();
        let recurrent = [network(OUTPUTS), vec![PAIR, TRIPLE]].concat();
        for text in [
            file(&[WINDOW], &window),
            file(&["BEM-1-recurrent-v1", "1 1 1"], &recurrent),
        ] {
            let packed = pack_model(&text).unwrap();
            // The text of a number tells all its bits, also the sign of zero.
            let read = |file| format!("{:?}", Learned::decode(file).unwrap());
            assert!(read(&packed) == read(text.as_bytes()));
            assert!(read(&packed).contains("-0.0"));
        }
        let text = file(&["BEM-1-hands-v1", "1 1 1"], &network(1));
        let packed = pack_model(&text).unwrap();
        let read = |file| format!("{:?}", Hands::decode(file).unwrap());
        assert!(read(&packed) == read(text.as_bytes()));
        assert!(read(&packed).contains("-0.0"));
    }

    #[test]
    fn floods_of_lines_take_no_memory() {
        const MANY: usize = 1 << 20;
        let record = |text: &str| {
            [
                &[TEXT][..],
                &(text.len() as u32).to_le_bytes(),
                text.as_bytes(),
            ]
            .concat()
        };
        let heads: [&[&str]; 7] = [
            &[],
            &["BEM-1-window-v1"],
            &["BEM-1-recurrent-v1", "1 1 1"],
            &["BEM-1-hands-v1", "1 1 1"],
            &["BEM-1-networks-v1", "8", "lstm 8 1 0"],
            // Sizes that no network may have.
            &["BEM-1-networks-v1", "1", "lstm 8 99999999 0"],
            &["BEM-1-networks-v1", "1", "mixed 8 99999999 1 0"],
        ];
        for head in heads {
            let mut text = head.join("\n");
            text.push_str(&"\n".repeat(MANY));
            let mut packed = FORMAT.to_vec();
            head.iter().for_each(|line| packed.extend(record(line)));
            let mut numbers = packed.clone();
            packed.extend(record("").repeat(MANY));
            numbers.extend([NUMBERS, 0, 0, 0, 0].repeat(MANY));
            for file in [text.as_bytes(), &packed, &numbers] {
                let held = peak(|| {
                    assert!(Learned::decode(file).is_none());
                    assert!(Hands::decode(file).is_none());
                });
                assert!(held < 1 << 16, "{head:?}: {held} bytes");
            }
            let held = peak(|| assert!(pack_model(&text).is_none()));
            assert!(held < 1 << 16, "{head:?}: {held} bytes");
        }
    }

    #[test]
    fn long_lines_take_no_memory() {
        let many = vec!["0"; 1 << 20].join(" ");
        let bytes = vec![0; 4 << 20];
        let held = peak(|| {
            for len in [0, 1, 100] {
                assert!(Line::Text(&many).numbers(len).is_none());
                assert!(Line::Numbers(&bytes).numbers(len).is_none());
            }
            assert!(Line::Text("1 2").numbers(1 << 30).is_none());
            assert!(Line::Numbers(&bytes[..8]).numbers(1 << 30).is_none());
            // Sizes are not read from a line this long.
            assert!(Line::Text(&many).text().is_none());
        });
        assert!(held < 1 << 12, "{held} bytes");
    }
}
