use super::Note;
use roxmltree::{Document, Node};
use std::{collections::HashMap, fs, io::Write};

type Result<T> = std::result::Result<T, String>;
const HELP: &str = "bcno-apf INPUT.musicxml OUTPUT.musicxml [--left] [--beam N]
  第1譜表は右手、第2譜表は左手。--left は左手単独譜用。
  既定は厳密探索。--beam N で探索幅を制限。出力先は新規ファイル。
bcno-apf bench    合成データのベンチマーク";

pub fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [] => {
            println!("{HELP}");
            return Ok(());
        }
        [a] if a == "--help" || a == "-h" => {
            println!("{HELP}");
            return Ok(());
        }
        [a] if a == "bench" => {
            super::benchmark();
            return Ok(());
        }
        [_, _, ..] => {}
        _ => return Err(HELP.into()),
    }
    let mut opts = args[2..].iter();
    let mut left = false;
    let mut width = None;
    while let Some(a) = opts.next() {
        match a.as_str() {
            "--left" => left = true,
            "--beam" => {
                width = Some(
                    opts.next()
                        .and_then(|s| s.parse::<usize>().ok())
                        .filter(|&n| n > 0)
                        .ok_or("--beam には正の整数が必要です")?,
                )
            }
            _ => return Err(HELP.into()),
        }
    }
    let input = fs::read_to_string(&args[0]).map_err(|e| format!("{}: {e}", args[0]))?;
    let (output, count) = annotate(&input, left, width)?;
    let mut file = fs::File::create_new(&args[1]).map_err(|e| format!("{}: {e}", args[1]))?;
    file.write_all(output.as_bytes())
        .map_err(|e| e.to_string())?;
    println!("指番号を{count}個追加しました → {}", args[1]);
    Ok(())
}

fn child<'a, 'b>(n: Node<'a, 'b>, tag: &str) -> Option<Node<'a, 'b>> {
    n.children().find(|c| c.has_tag_name(tag))
}
fn field<'a>(n: Node<'a, '_>, tag: &str) -> Result<&'a str> {
    child(n, tag)
        .and_then(|c| c.text())
        .map(str::trim)
        .ok_or_else(|| format!("{tag} がありません"))
}
fn positive(n: Node, tag: &str) -> Result<i32> {
    field(n, tag)?
        .parse()
        .ok()
        .filter(|&v| v > 0)
        .ok_or_else(|| format!("{tag} は正の整数で指定してください"))
}
fn pitch(n: Node) -> Result<i32> {
    let p = child(n, "pitch").ok_or("音高がありません")?;
    let step = match field(p, "step")? {
        "C" => 0,
        "D" => 2,
        "E" => 4,
        "F" => 5,
        "G" => 7,
        "A" => 9,
        "B" => 11,
        _ => return Err("不正な音名".into()),
    };
    let octave = field(p, "octave")?
        .parse::<u8>()
        .map_err(|_| "不正なオクターブ")?;
    let alter = if child(p, "alter").is_some() {
        field(p, "alter")?
            .parse::<i8>()
            .map_err(|_| "整数以外の変化記号には未対応です")?
    } else {
        0
    };
    let midi = 12 * (i32::from(octave) + 1) + step + i32::from(alter);
    if !(21..=108).contains(&midi) {
        return Err("88鍵の範囲外です".into());
    }
    Ok(midi)
}

struct Event<'a, 'b> {
    note: Note,
    xml: Node<'a, 'b>,
    fixed: Option<usize>,
}

fn read_part<'a, 'b>(part: Node<'a, 'b>, left: bool) -> Result<[Vec<Event<'a, 'b>>; 2]> {
    let mut hands: [Vec<Event>; 2] = [vec![], vec![]];
    let mut ties = HashMap::<(usize, i32), usize>::new();
    let mut end: i32 = 0;
    let mut divisions = None;
    for measure in part.children().filter(|m| m.has_tag_name("measure")) {
        let start = end;
        let mut cursor = start;
        let mut previous = None;
        for n in measure.children().filter(Node::is_element) {
            let tag = n.tag_name().name();
            match tag {
                "attributes" => {
                    if child(n, "divisions").is_some() {
                        let d = positive(n, "divisions")?;
                        if divisions.replace(d).is_some_and(|v| v != d) {
                            return Err("途中の divisions 変更には未対応です".into());
                        }
                    }
                    continue;
                }
                "backup" => {
                    cursor = cursor
                        .checked_sub(positive(n, "duration")?)
                        .filter(|&v| v >= start)
                        .ok_or("backup が小節を超えています")?;
                    previous = None;
                    continue;
                }
                "forward" | "note" => {}
                _ => continue,
            }
            if child(n, "grace").is_some() {
                return Err("装飾音には未対応です".into());
            }
            let chord = child(n, "chord").is_some();
            let on = if chord {
                previous.ok_or("和音の先頭音がありません")?
            } else {
                cursor
            };
            let off = on
                .checked_add(positive(n, "duration")?)
                .ok_or("曲が長すぎます")?;
            end = end.max(off);
            if !chord {
                cursor = off;
                previous = Some(on)
            }
            if tag == "forward" || child(n, "rest").is_some() {
                previous = None;
                continue;
            }
            let staff = if child(n, "staff").is_some() {
                positive(n, "staff")?
            } else {
                1
            };
            let hand = match staff {
                1 => usize::from(left),
                2 if !left => 1,
                _ => return Err("譜表番号と手の設定を確認してください".into()),
            };
            let key = pitch(n)?;
            // Reflect around D (the black-key pattern is symmetric about D).
            let p = if hand == 1 { 124 - key } else { key };
            let mut marks = n.descendants().filter(|v| {
                v.has_tag_name("fingering")
                    && v.parent().is_some_and(|a| a.has_tag_name("technical"))
            });
            let fixed = marks
                .next()
                .map(|v| {
                    v.text()
                        .unwrap_or("")
                        .trim()
                        .parse::<usize>()
                        .ok()
                        .filter(|f| (1..=5).contains(f))
                        .map(|f| f - 1)
                        .ok_or("指番号は1〜5で指定してください")
                })
                .transpose()?;
            if marks.next().is_some() {
                return Err("一音に複数の指番号があります".into());
            }
            let tie = |kind: &str| {
                n.descendants().any(|v| {
                    (v.has_tag_name("tie") || v.has_tag_name("tied"))
                        && v.attribute("type") == Some(kind)
                })
            };
            let events = &mut hands[hand];
            let id = if tie("stop") {
                let id = ties.remove(&(hand, p)).ok_or("タイの開始音がありません")?;
                let e = &mut events[id];
                if e.note.off != on || (fixed.is_some() && e.fixed.is_some() && fixed != e.fixed) {
                    return Err("タイの時刻または指番号が一致しません".into());
                }
                e.note.off = off;
                e.fixed = e.fixed.or(fixed);
                id
            } else {
                events.push(Event {
                    note: Note { p, on, off },
                    xml: n,
                    fixed,
                });
                events.len() - 1
            };
            if tie("start") && ties.insert((hand, p), id).is_some() {
                return Err("タイが重複しています".into());
            }
        }
    }
    if !ties.is_empty() {
        return Err("タイの終了音がありません".into());
    }
    Ok(hands)
}


// Prefer adding fingering to an existing MusicXML <technical> / <notations>
 // element. Creating another <notations> element is not valid for a note.
fn fingering_edit(note: Node<'_, '_>, input: &str, finger: usize) -> Result<(usize, usize, String)> {
    let fingering = format!("<fingering>{finger}</fingering>");
    if let Some(notations) = child(note, "notations") {
        if let Some(technical) = child(notations, "technical") {
            return insert_into(technical, input, &fingering);
        }
        return insert_into(
            notations,
            input,
            &format!("<technical>{fingering}</technical>"),
        );
    }
    let range = note.range();
    let pos = note
        .children()
        .find(|v| matches!(v.tag_name().name(), "lyric" | "play" | "listen"))
        .map(|v| v.range().start)
        .unwrap_or_else(|| range.start + input[range].rfind("</").unwrap());
    Ok((
        pos,
        pos,
        format!("<notations><technical>{fingering}</technical></notations>"),
    ))
}

fn insert_into(element: Node<'_, '_>, input: &str, content: &str) -> Result<(usize, usize, String)> {
    let range = element.range();
    let xml = &input[range.clone()];
    if let Some(open) = xml.strip_suffix("/>") {
        // Expand self-closing elements, retaining attributes and namespace prefixes.
        let qualified_name = open
            .strip_prefix('<')
            .and_then(|s| s.split(|c: char| c.is_whitespace() || c == '/' || c == '>').next())
            .filter(|s| !s.is_empty())
            .ok_or("不正な空要素タグです")?;
        return Ok((
            range.start,
            range.end,
            format!("{open}>{content}</{qualified_name}>"),
        ));
    }
    let pos = range.start + xml.rfind("</").ok_or("終了タグがありません")?;
    Ok((pos, pos, content.to_string()))
}

fn annotate(input: &str, left: bool, width: Option<usize>) -> Result<(String, usize)> {
    let doc = parse_xml(input)?;
    let root = doc.root_element();
    if !root.has_tag_name("score-partwise") {
        return Err("score-partwise 形式が必要です".into());
    }
    let mut parts = root.children().filter(|p| p.has_tag_name("part"));
    let part = parts.next().ok_or("パートがありません")?;
    if parts.next().is_some() {
        return Err("ピアノ1パートのみを指定してください".into());
    }
    let mut hands = read_part(part, left)?;
    if hands.iter().all(Vec::is_empty) {
        return Err("音符がありません".into());
    }
    let mut edits = Vec::new();
    for (hand, events) in hands.iter_mut().enumerate() {
        events.sort_by_key(|e| (e.note.on, e.note.p));
        let notes: Vec<_> = events.iter().map(|e| e.note).collect();
        let fixed: Vec<_> = events.iter().map(|e| e.fixed).collect();
        let solution = super::search(&notes, width, Some(&fixed)).ok_or_else(|| {
            format!(
                "{}の運指が見つかりません。音の重なり、指番号、探索幅を確認してください",
                ["右手", "左手"][hand]
            )
        })?;
        if super::check(&notes, &solution.path, true) != Some(solution.cost) {
            return Err("運指の検証に失敗しました".into());
        }
        for (e, f) in events.iter().zip(solution.path) {
            if let Some(pin) = e.fixed {
                if pin != f {
                    return Err("指定された指番号と一致しません".into());
                }
                if e.xml.descendants().any(|v| {
                    v.has_tag_name("fingering")
                        && v.parent().is_some_and(|a| a.has_tag_name("technical"))
                }) {
                    continue;
                }
            }
            edits.push(fingering_edit(e.xml, input, f + 1)?);
        }
    }
    edits.sort_unstable_by_key(|edit| edit.0);
    let mut output = String::new();
    let mut last = 0;
    for (start, end, replacement) in &edits {
        if *start < last || *start > *end {
            return Err("XML 編集範囲が重複しています".into());
        }
        output.push_str(&input[last..*start]);
        output.push_str(replacement);
        last = *end;
    }
    output.push_str(&input[last..]);
    parse_xml(&output)?;
    Ok((output, edits.len()))
}

fn parse_xml(text: &str) -> Result<Document<'_>> {
    if text.contains("<!ENTITY") {
        return Err("XML の実体宣言には未対応です".into());
    }
    Document::parse_with_options(
        text,
        roxmltree::ParsingOptions {
            allow_dtd: true,
            ..Default::default()
        },
    )
    .map_err(|e| e.to_string())
}
#[cfg(test)]
mod tests {
    use super::*;
    const SCORE: &str = include_str!("../examples/scale.musicxml");
    fn marks(xml: &str) -> String {
        parse_xml(xml)
            .unwrap()
            .descendants()
            .filter(|v| v.has_tag_name("fingering"))
            .map(|v| v.text().unwrap())
            .collect()
    }
    #[test]
    fn scale_and_chord() {
        let (xml, count) = annotate(SCORE, false, None).unwrap();
        assert_eq!(count, 11);
        assert_eq!(marks(&xml), "12312345531");
        assert_eq!(annotate(&xml, false, Some(8)).unwrap(), (xml, 0));
    }
    fn simple(body: &str) -> String {
        format!("<score-partwise><part><measure>{body}</measure></part></score-partwise>")
    }
    fn note(step: &str, extra: &str) -> String {
        format!("<note><pitch><step>{step}</step><octave>4</octave></pitch><duration>1</duration>{extra}</note>")
    }
    #[test]
    fn left_and_fixed() {
        let xml = simple(
            &(note(
                "C",
                "<notations><technical><fingering>5</fingering></technical></notations>",
            ) + &note("D", "<lyric><text>歌</text></lyric>")),
        );
        let (out, n) = annotate(&xml, true, None).unwrap();
        assert_eq!(n, 1);
        assert_eq!(marks(&out), "54");
        assert!(out.contains("</notations><lyric>"));
    }
    #[test]
    fn tie_across_bar_and_second_voice() {
        let xml = simple(
            &(note("C", r#"<tie type="start"/>"#)
                + "</measure><measure>"
                + &note("C", r#"<tie type="stop"/>"#)
                + "<backup><duration>1</duration></backup>"
                + &note("E", "")),
        );
        let (out, count) = annotate(&xml, false, None).unwrap();
        assert_eq!(count, 2);
        assert_eq!(marks(&out), "13");
        assert!(annotate(&xml.replace("<step>E", "<step>C"), false, None).is_err());
    }
    #[test]
    fn reuses_existing_notations_and_technical() {
        let xml = simple(
            &(note("C", "<notations><articulations><staccato/></articulations></notations>")
                + &note("D", "<notations><technical><other-technical>mark</other-technical></technical></notations>")
                + &note("E", "<notations/>")
                + &note("F", "<notations><technical/></notations>")),
        );
        let (out, added) = annotate(&xml, false, None).unwrap();
        assert_eq!(added, 4);
        let doc = parse_xml(&out).unwrap();
        let notes: Vec<_> = doc.descendants().filter(|v| v.has_tag_name("note")).collect();
        assert_eq!(notes.len(), 4);
        for note in notes {
            let notations: Vec<_> = note.children().filter(|v| v.has_tag_name("notations")).collect();
            assert_eq!(notations.len(), 1);
            let technical: Vec<_> = notations[0]
                .children()
                .filter(|v| v.has_tag_name("technical"))
                .collect();
            assert_eq!(technical.len(), 1);
            assert_eq!(
                technical[0].children().filter(|v| v.has_tag_name("fingering")).count(),
                1
            );
        }
        assert!(out.contains("<staccato/>"));
        assert!(out.contains("<other-technical>mark</other-technical>"));
        assert_eq!(annotate(&out, false, None).unwrap(), (out, 0));
    }
    #[test]
    fn invalid_inputs() {
        for xml in [
            SCORE.replace("<duration>1", "<duration>0"),
            SCORE.replace("<step>C", "<step>H"),
            simple(&note(
                "C",
                "<notations><technical><fingering>6</fingering></technical></notations>",
            )),
            simple(&note("C", r#"<tie type="start"/>"#)),
        ] {
            assert!(annotate(&xml, false, None).is_err());
        }
    }
}
