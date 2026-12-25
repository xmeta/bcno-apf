//! The f32 values of the event pooling fixture are written with no more
//! digits than they need (clippy::excessive_precision), as
//! research/event_encoder/generate_pool_fixture.py writes them.
use std::{fs, path::Path};

/// Significant digits of a decimal literal such as "-0.012", "1e-08" or "3.5".
fn significant(literal: &str) -> usize {
    let mantissa = literal
        .trim_start_matches('-')
        .split(['e', 'E'])
        .next()
        .unwrap();
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let digits = digits.trim_start_matches('0').trim_end_matches('0');
    digits.len().max(1)
}

#[test]
fn fixture_values_use_the_shortest_digits() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/bem/event_pool_fixture.rs");
    let text = fs::read_to_string(path).unwrap();
    let literals: Vec<&str> = text
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '.' || c == '-'))
        .filter_map(|word| word.strip_suffix("f32"))
        .filter(|word| !word.is_empty())
        .collect();
    assert_eq!(literals.len(), 3584);
    for literal in literals {
        let value: f32 = literal.parse().unwrap();
        // Rust prints the shortest decimal that reads back as the same f32.
        let shortest = format!("{value}");
        assert_eq!(shortest.parse::<f32>().unwrap().to_bits(), value.to_bits());
        assert!(
            significant(literal) <= significant(&shortest),
            "{literal} has more digits than {shortest}"
        );
    }
}

#[test]
fn significant_digits_ignore_sign_point_exponent_and_padding() {
    assert_eq!(significant("-0.0120"), 2);
    assert_eq!(significant("1e-08"), 1);
    assert_eq!(significant("3.366903663e-01"), 10);
    assert_eq!(significant("0.0"), 1);
}
