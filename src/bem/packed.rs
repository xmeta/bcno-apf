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

/// A line of a model file.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Line<'a> {
    Text(&'a str),
    /// Four bytes each.
    Numbers(&'a [u8]),
}

impl<'a> Line<'a> {
    pub(super) fn text(self) -> Option<&'a str> {
        match self {
            Self::Text(text) => Some(text),
            Self::Numbers(_) => None,
        }
    }

    /// The numbers of the line. `expected` only guides the allocation.
    pub(super) fn numbers(self, expected: usize) -> Option<Vec<f32>> {
        match self {
            Self::Text(text) => super::kernel::numbers(text, expected),
            Self::Numbers(bytes) => {
                let (numbers, _) = bytes.as_chunks();
                Some(numbers.iter().map(|&b| f32::from_le_bytes(b)).collect())
            }
        }
    }
}

/// The lines of a model file of either form.
pub(super) fn lines(file: &[u8]) -> Option<Vec<Line<'_>>> {
    let Some(mut rest) = file.strip_prefix(FORMAT) else {
        return Some(
            std::str::from_utf8(file)
                .ok()?
                .lines()
                .map(Line::Text)
                .collect(),
        );
    };
    let mut all = Vec::new();
    while let Some((&kind, after)) = rest.split_first() {
        let (len, after) = after.split_first_chunk()?;
        let len = usize::try_from(u32::from_le_bytes(*len)).ok()?;
        let size = if kind == NUMBERS {
            len.checked_mul(4)?
        } else {
            len
        };
        let (line, after) = after.split_at_checked(size)?;
        all.push(match kind {
            TEXT => Line::Text(std::str::from_utf8(line).ok()?),
            NUMBERS => Line::Numbers(line),
            _ => return None,
        });
        rest = after;
    }
    Some(all)
}

/// The packed form of a text model.
pub(super) fn pack(text: &str) -> Option<Vec<u8>> {
    let mut out = FORMAT.to_vec();
    let mut add = |kind: u8, len: usize, bytes: &[u8]| {
        out.push(kind);
        out.extend(u32::try_from(len).ok()?.to_le_bytes());
        out.extend(bytes);
        Some(())
    };
    for line in text.lines() {
        match super::kernel::numbers(line, 0) {
            Some(v) if v.len() >= LONG => {
                let bytes: Vec<u8> = v.iter().flat_map(|v| v.to_le_bytes()).collect();
                add(NUMBERS, v.len(), &bytes)?;
            }
            _ => add(TEXT, line.len(), line.as_bytes())?,
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text() -> String {
        let long: Vec<String> = (0..40).map(|i| format!("{}", i as f32 * -0.37)).collect();
        format!("name\nlstm 1 2 0\n{}\n0.5\n", long.join(" "))
    }

    #[test]
    fn packed_lines_hold_the_same_numbers() {
        let text = text();
        let packed = pack(&text).unwrap();
        let (plain, short) = (lines(text.as_bytes()).unwrap(), lines(&packed).unwrap());
        assert_eq!(plain.len(), short.len());
        assert_eq!(plain[..2], short[..2]);
        assert!(matches!(short[2], Line::Numbers(_)));
        for (a, b) in plain.iter().zip(&short) {
            assert_eq!(a.numbers(1), b.numbers(1));
        }
    }

    #[test]
    fn damaged_files_are_refused() {
        let packed = pack(&text()).unwrap();
        let ends = (FORMAT.len()..=packed.len()).filter(|&n| lines(&packed[..n]).is_some());
        // Only a file that ends with a whole line can be read.
        assert_eq!(ends.count(), 5);
        let mut bad = packed.clone();
        bad[FORMAT.len()] = b'x';
        assert_eq!(lines(&bad), None);
        assert_eq!(lines(&[0xff, 0xfe]), None);
    }
}
