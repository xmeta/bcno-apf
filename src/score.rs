use super::Note;
use crate::bem;
use roxmltree::{Document, Node};
use std::{cmp::Reverse, collections::HashMap, fs, io::Write};
mod learned_repair;
mod midi;
mod motion;
mod mxl;
mod timeline_compare;

type Result<T> = std::result::Result<T, String>;
// --auto-hands cost of each inverted key pair when --cross-weight is not given.
// At 0 both hands can swap over a whole piece; see evaluation/cross_weight.md.
const DEFAULT_CROSS_WEIGHT: i64 = 20;
const HELP: &str = "bcno-apf INPUT.{musicxml,mxl} OUTPUT.{musicxml,mxl} [--left | --split-midi N | --two-parts | --hand-model FILE] [--beam N] [--bpm N] [--weights FILE | --classic] [--repair-staff-overlaps] [--strict | --relaxation-report FILE.json] [--history-model FILE] [--span-model NAME] [--recovery-weight 0..1000 [--recovery-ms MS]]
  BEM-1 は楽譜の sound tempo を使用（既定120 BPM）。--classic で旧モデル。
  --span-model は指の開きの表: parncutt（既定、半音）、balliauw-large / balliauw-medium / balliauw-small（14鍵単位）。
  BEM-1 の解き方（固定手、--hand-model、--auto-hands、MIDI）で使え、--classic、--context-model、--weights、--repair-learned-hands とは併用できない。
  --recovery-weight は試験的（既定0で今と同じ）。同じ指を前の打鍵から δ ms で使い直すと floor(重み×(T−δ)²/δ²) を足す（δ<T のとき）。
  T は --recovery-ms（既定200、1〜2000。1つか、親指から順にコンマで5つ）。仮説の値で、生理学の定数ではない。
  固定手の BEM-1 だけで使え、--auto-hands、--classic、--context-model、--history-model、--repair-learned-hands とは併用できない。
bcno-apf INPUT.{musicxml,mxl} OUTPUT.{musicxml,mxl} --context-model FILE [--left | --split-midi N | --two-parts] [--beam N] [--bpm N]
  --context-model は BEM-2 文脈依存モデル（MusicXML/MXL/MIDI の固定手のみ）。
bcno-apf INPUT.{mid,midi} OUTPUT.json (--left | --split-midi N | --hand-model FILE) [--beam N] [--bpm N] [--weights FILE] [--context-model FILE] [--strict | --relaxation-report FILE.json] [--history-model FILE] [--repair-midi] [--span-model NAME] [--recovery-weight 0..1000 [--recovery-ms MS]]
  MIDI 入力は実験的。指番号を JSON で出力する。
bcno-apf midi-timeline INPUT.mid OUTPUT.json [--repair-midi] [--tempo-map]
bcno-apf compare-timeline INPUT.mid INPUT.{musicxml,mxl} (--left | --split-midi N)
  --repair-midi は同じ鍵の重なりや閉じていない音などを直し、直した件数を JSON の midi_repairs に書く。
bcno-apf INPUT.{musicxml,mxl} OUTPUT.{json,musicxml,mxl} --auto-hands [--two-parts | --repair-score] [--allow-reattack] [--cross-weight 0..1000 (既定20)] [--adaptive-beam [--adaptive-refine] | --beam 1..128] [--bpm N] [--weights FILE] [--history-model FILE] [--hand-candidates 1..8] [--candidate-details] [--finger-bem-scale 0..10] [--repeat-hand-weight 0..1000] [--span-model NAME]
bcno-apf INPUT.{mid,midi} OUTPUT.json --auto-hands [--repair-midi] [--release-on-block] [--release-legato] [--allow-reattack] [--cross-weight 0..1000 (既定20)] [--adaptive-beam [--adaptive-refine] | --beam 1..128] [--bpm N] [--weights FILE] [--history-model FILE] [--hand-candidates 1..8] [--candidate-details] [--finger-bem-scale 0..10] [--repeat-hand-weight 0..1000] [--span-model NAME]
bcno-apf train OUTPUT.weights SCORE.musicxml ...
bcno-apf train-crf OUTPUT.weights REF.xml [REF2.xml ...] [--next REF.xml ...]
bcno-apf train-context OUTPUT.model [--budget TRANSITIONS] [--iterations COUNT] REF.xml [REF2.xml ...] [--next REF.xml ...]
bcno-apf train-context OUTPUT.model [--budget TRANSITIONS] [--iterations COUNT] --score-list FILE
bcno-apf check-context REF.xml
bcno-apf release-context REF.xml
bcno-apf export-partial-context REF.xml OUTPUT.xml
bcno-apf train-history MODEL SCORE1.xml [SCORE2.xml ...] | --score-list FILE
  指の移り方の統計を学習し、--history-model で BEM-1 に加える。
  前後の音も見るモデルは evaluation/window_model.py、曲の流れ全体を見るモデルは
  evaluation/recurrent_model.py で学習する。
  --hand-model FILE は左右の手を学習モデルで割り当てる。evaluation/hand_model.py で学習する。
  --repair-learned-hands TRANSITIONS は --hand-model と --strict でのみ、beam なしの厳密手修復を試す (1..100000000 DP trials)。
  文脈依存CRF学習（train-context）。単一REFは未指定指を自由ラベル、複数REFは同曲の完全な代替。
  第1譜表は右手、第2譜表は左手。--left は左手単独譜用。
  手の制約を満たす運指がない場合は制約を緩めて出力。--strict でエラーにする。
  --relaxation-report は緩めた音（早く離す時刻、開きの超過）を JSON で書き出す。
  既定は厳密探索。--beam N で探索幅を制限。出力先は新規ファイル。
bcno-apf bench    合成データのベンチマーク
bcno-apf motion INPUT.{mid,midi,xml,musicxml,mxl} OUTPUT.csv [--model FILE] [--body [--body-model FILE] [--body-pose FILE.csv] [--body-auto]] [--split-midi N | --left] [--bpm N] [--fps N] [--beam N]
bcno-apf motion FINGERING.csv OUTPUT.csv --fingering [--model FILE] [--body [--body-model FILE] [--body-pose FILE.csv] [--body-auto]] [--fps N]
  MIDI または MusicXML/MXL から 120 Hz の手と指の IK モーション（21 マーカー×両手）を予測し CSV に書きます。
  運指は BEM-1 の両手同時探索（既定）。--split-midi N で手を固定。--fingering は
  SKY-Piano の fingering.csv(.gz) 形式の音符・運指を使います。--model 省略時は同梱モデル。
  --body は肩・肘・手首・手・胴・頭の 18 マーカー（MOSA モデル）も追記します。
bcno-apf pack-model INPUT.model OUTPUT.model
  テキスト形式のニューラルネットを、読み込みの速いバイナリ形式に変換する（運指は同じ）。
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
    if args[0] == "compare-timeline" {
        const USAGE: &str =
            "compare-timeline INPUT.mid INPUT.{musicxml,mxl} (--left | --split-midi N)";
        let (left, split) = match args.as_slice() {
            [_, _, _, flag] if flag == "--left" => (true, None),
            [_, _, _, flag, value] if flag == "--split-midi" => (
                false,
                Some(
                    value
                        .parse::<i32>()
                        .ok()
                        .filter(|s| (22..=108).contains(s))
                        .ok_or(USAGE)?,
                ),
            ),
            _ => return Err(USAGE.into()),
        };
        if !midi::is_midi(&args[1])
            || ![".xml", ".musicxml", ".mxl"]
                .iter()
                .any(|e| args[2].to_ascii_lowercase().ends_with(e))
        {
            return Err(USAGE.into());
        }
        return compare_timeline(&args[1], &args[2], left, split);
    }
    if args[0] == "midi-timeline" {
        const USAGE: &str = "midi-timeline INPUT.mid OUTPUT.json [--repair-midi] [--tempo-map]";
        if args.len() < 3 || args[1..3].iter().any(|a| a.starts_with("--")) {
            return Err(USAGE.into());
        }
        let (mut repair, mut tempo_map) = (false, false);
        for option in &args[3..] {
            match option.as_str() {
                "--repair-midi" if !repair => repair = true,
                "--tempo-map" if !tempo_map => tempo_map = true,
                _ => return Err(USAGE.into()),
            }
        }
        return midi::export_timeline(&args[1], &args[2], repair, tempo_map);
    }
    if args[0] == "pack-model" {
        return match &args[1..] {
            [input, output] => pack_model(input, output),
            _ => Err("pack-model INPUT.model OUTPUT.model".into()),
        };
    }
    if args[0] == "train-crf" {
        return train_crf(&args[1..]);
    }
    if args[0] == "export-partial-context" {
        if args.len() != 3 || args[1..].iter().any(|a| a.starts_with("--")) {
            return Err(HELP.into());
        }
        let input = mxl::read(&args[1])?;
        let output = partial_context_xml(&input)?;
        write_new_atomic(&args[2], output.as_bytes())?;
        return Ok(());
    }
    if args[0] == "release-context" {
        if args.len() != 2 || args[1].starts_with("--") {
            return Err(HELP.into());
        }
        let scores = read_context_scores(&args[1..])?;
        let score = &scores[0];
        let mut rows = Vec::new();
        for hand in 0..2 {
            let pins = &score.references[0][hand];
            let (count, path) = bem::context::minimum_label_release_witness(
                &score.notes[hand],
                pins,
                &score.clock,
                1_000_000,
            )
            .map_err(|e| format!("release-context hand {}: {e}", hand + 1))?;
            let indices: Vec<_> = pins
                .iter()
                .zip(&path)
                .enumerate()
                .filter_map(|(i, (p, f))| p.is_some_and(|v| v != *f).then_some(i))
                .collect();
            let labelled = pins.iter().filter(|p| p.is_some()).count();
            rows.push(format!(
                r#"{{"hand":{},"notes":{},"labelled":{},"released":{},"indices":{:?}}}"#,
                hand + 1,
                pins.len(),
                labelled,
                count,
                indices
            ));
        }
        println!(
            r#"CONTEXT_RELEASE {{"version":1,"hands":[{}]}}"#,
            rows.join(",")
        );
        return Ok(());
    }
    if args[0] == "check-context" {
        if args.len() != 2 || args[1] == "--next" {
            return Err(HELP.into());
        }
        let score = read_context_scores(&args[1..])?;
        bem::context::check_score(&score[0])?;
        println!("CONTEXT_CHECK feasible");
        return Ok(());
    }
    if args[0] == "train-context" {
        return train_context(&args[1..]);
    }
    if args[0] == "train-history" {
        return train_history(&args[1..]);
    }
    if args[0] == "train" {
        return train(&args[1..]);
    }
    if args[0] == "motion" {
        return motion::run(&args[1..]);
    }
    let mut model = Model {
        relaxed: true,
        ..Default::default()
    };
    let mut opts = args[2..].iter();
    let mut report_file = None;
    let mut left = false;
    let mut auto_hands = false;
    let mut reattack = false;
    let mut cross_weight = None;
    let mut adaptive = false;
    let mut width = None;
    let mut span_model = None;
    let mut recovery_weight = None;
    let mut recovery_ms = None;
    while let Some(a) = opts.next() {
        match a.as_str() {
            "--span-model" => {
                if span_model.is_some() {
                    return Err("duplicate --span-model".into());
                }
                span_model = Some(
                    opts.next()
                        .and_then(|name| bem::SpanModel::parse(name))
                        .ok_or("--span-model には parncutt、balliauw-large、balliauw-medium、balliauw-small のどれかを指定してください")?,
                );
            }
            "--classic" => model.classic = true,
            "--weights" => model.weights = Some(load_weights(opts.next().ok_or(HELP)?)?),
            "--context-model" => {
                if model.context_model.is_some() {
                    return Err("duplicate --context-model".into());
                }
                model.context_model = Some(load_context_model(opts.next().ok_or(HELP)?)?);
            }
            "--bpm" => model.bpm = Some(bpm(opts.next().ok_or(HELP)?)?),
            "--left" => left = true,
            "--auto-hands" => auto_hands = true,
            "--adaptive-beam" => adaptive = true,
            "--adaptive-refine" => model.adaptive_refine = true,
            "--allow-reattack" => reattack = true,
            "--cross-weight" => {
                if cross_weight.is_some() {
                    return Err("duplicate --cross-weight".into());
                }
                cross_weight = Some(
                    opts.next()
                        .and_then(|v| v.parse::<i64>().ok())
                        .filter(|v| (0..=1000).contains(v))
                        .ok_or("--cross-weight requires integer 0..1000")?,
                );
            }
            "--strict" => model.relaxed = false,
            "--relaxation-report" => report_file = Some(opts.next().ok_or(HELP)?),
            "--history-model" => {
                model.history = Some(load_history(opts.next().ok_or(HELP)?)?);
            }
            "--repair-learned-hands" => {
                if model.learned_repair_budget.is_some() {
                    return Err("duplicate --repair-learned-hands".into());
                }
                model.learned_repair_budget =
                    Some(learned_repair::budget(opts.next().ok_or(HELP)?)?);
            }
            "--hand-model" => {
                if model.hands.is_some() {
                    return Err("duplicate --hand-model".into());
                }
                model.hands = Some(load_hands(opts.next().ok_or(HELP)?)?);
            }
            "--two-parts" => model.two_parts = true,
            "--repair-staff-overlaps" => model.repair_staff_overlaps = true,
            "--repair-score" => model.repair_score = true,
            "--repeat-hand-weight" => {
                if model.repeat_weight.is_some() {
                    return Err("duplicate --repeat-hand-weight".into());
                }
                model.repeat_weight = Some(
                    opts.next()
                        .and_then(|s| s.parse().ok())
                        .filter(|v| (0..=1000).contains(v))
                        .ok_or("--repeat-hand-weight requires integer 0..1000")?,
                );
            }
            "--candidate-details" => model.candidate_details = true,
            "--finger-bem-scale" => {
                if model.finger_scale.is_some() {
                    return Err("duplicate --finger-bem-scale".into());
                }
                model.finger_scale = Some(
                    opts.next()
                        .and_then(|s| s.parse().ok())
                        .filter(|v| (0..=10).contains(v))
                        .ok_or("--finger-bem-scale requires integer 0..10")?,
                );
            }
            "--hand-candidates" => {
                if model.hand_candidates.is_some() {
                    return Err("duplicate --hand-candidates".into());
                }
                model.hand_candidates = Some(
                    opts.next()
                        .and_then(|s| s.parse().ok())
                        .filter(|k| (1..=bem::joint::MAX_CANDIDATES).contains(k))
                        .ok_or("--hand-candidates requires integer 1..8")?,
                );
            }
            "--release-on-block" => model.release_on_block = true,
            "--release-legato" => model.release_legato = true,
            "--repair-midi" => model.repair_midi = true,
            "--split-midi" => {
                model.split = Some(
                    opts.next()
                        .and_then(|v| v.parse::<i32>().ok())
                        .filter(|v| (22..=108).contains(v))
                        .ok_or("--split-midi requires MIDI 22..108")?,
                );
            }
            "--recovery-weight" => {
                if recovery_weight.is_some() {
                    return Err("--recovery-weight が2回あります".into());
                }
                recovery_weight = Some(
                    opts.next()
                        .and_then(|s| s.parse::<i64>().ok())
                        .ok_or("--recovery-weight は 0〜1000 の整数です")?,
                );
            }
            "--recovery-ms" => {
                if recovery_ms.is_some() {
                    return Err("--recovery-ms が2回あります".into());
                }
                recovery_ms = Some(recovery_times(opts.next().ok_or(HELP)?)?);
            }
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
    if model.classic && (model.weights.is_some() || model.bpm.is_some()) {
        return Err("--classic は --weights や --bpm と併用できません".into());
    }
    if recovery_ms.is_some() && recovery_weight.is_none() {
        return Err("--recovery-ms は --recovery-weight と一緒に指定してください".into());
    }
    if let Some(weight) = recovery_weight {
        if auto_hands
            || model.classic
            || model.context_model.is_some()
            || model.history.is_some()
            || model.learned_repair_budget.is_some()
        {
            return Err("--recovery-weight は固定手の BEM-1 だけで使えます（--auto-hands、--classic、--context-model、--history-model、--repair-learned-hands とは併用できません）".into());
        }
        let ms = recovery_ms.unwrap_or([bem::RECOVERY_DEFAULT_MS; 5]);
        model.recovery = Some(bem::Recovery::new(weight, ms)?);
    }
    if !model.relaxed && (model.classic || (auto_hands && !midi::is_midi(&args[0]))) {
        return Err("--strict cannot be combined with --classic or MusicXML --auto-hands".into());
    }
    if report_file.is_some() && (!model.relaxed || model.classic || auto_hands) {
        return Err(
            "--relaxation-report cannot be combined with --strict, --classic or --auto-hands"
                .into(),
        );
    }
    if model.history.is_some() && (model.classic || model.context_model.is_some()) {
        return Err("--history-model cannot be combined with --classic or --context-model".into());
    }
    if model.learned_repair_budget.is_some() {
        learned_repair::mode(model.hands.is_some(), !model.relaxed, width)?;
    }
    if model.hands.is_some()
        && (left
            || model.split.is_some()
            || model.two_parts
            || model.repair_staff_overlaps
            || model.classic
            || model.context_model.is_some()
            || auto_hands)
    {
        return Err("--hand-model cannot be combined with --left, --split-midi, --two-parts, --repair-staff-overlaps, --classic, --context-model or --auto-hands".into());
    }
    if left && model.split.is_some() {
        return Err("--left and --split-midi are mutually exclusive".into());
    }
    if model.two_parts && (left || model.split.is_some() || midi::is_midi(&args[0])) {
        return Err("--two-parts requires MusicXML without --left or --split-midi".into());
    }
    if model.repair_staff_overlaps
        && (left
            || model.split.is_some()
            || model.two_parts
            || model.classic
            || auto_hands
            || midi::is_midi(&args[0]))
    {
        return Err("--repair-staff-overlaps requires staff-based MusicXML/MXL without --left, --split-midi, --two-parts, --auto-hands or --classic".into());
    }
    if model.repair_score && (!auto_hands || midi::is_midi(&args[0]) || model.two_parts) {
        return Err("--repair-score requires single-part MusicXML/MXL --auto-hands".into());
    }
    if model.repeat_weight.is_some() && model.hand_candidates.is_none() {
        return Err("--repeat-hand-weight requires --hand-candidates".into());
    }
    if model.candidate_details
        && (model.hand_candidates.is_none() || !args[1].to_ascii_lowercase().ends_with(".json"))
    {
        return Err("--candidate-details requires --hand-candidates and JSON output".into());
    }
    if model.finger_scale.is_some() && (!auto_hands || model.history.is_none()) {
        return Err("--finger-bem-scale requires --auto-hands and --history-model".into());
    }
    if model.release_legato && model.hand_candidates.is_some() {
        return Err("--release-legato cannot be combined with --hand-candidates".into());
    }
    if model.hand_candidates.is_some() && (!auto_hands || model.history.is_none()) {
        return Err("--hand-candidates requires --auto-hands and --history-model".into());
    }
    if model.release_on_block && (!auto_hands || !midi::is_midi(&args[0]) || adaptive) {
        return Err("--release-on-block requires MIDI --auto-hands without --adaptive-beam".into());
    }
    if model.release_legato && (!auto_hands || !midi::is_midi(&args[0])) {
        return Err("--release-legato requires MIDI --auto-hands".into());
    }
    // --strict keeps every held note to its end, as read, so it refuses the options
    // that end held notes earlier.
    if !model.relaxed && (model.release_on_block || model.release_legato || reattack) {
        return Err(
            "--strict cannot be combined with --release-on-block, --release-legato or --allow-reattack"
                .into(),
        );
    }
    model.release_blocked =
        auto_hands && midi::is_midi(&args[0]) && !model.release_on_block && model.relaxed;
    if model.repair_midi && !midi::is_midi(&args[0]) {
        return Err("--repair-midi requires MIDI input".into());
    }
    if reattack && !auto_hands {
        return Err("--allow-reattack requires --auto-hands".into());
    }
    if cross_weight.is_some() && !auto_hands {
        return Err("--cross-weight requires --auto-hands".into());
    }
    if adaptive && (!auto_hands || width.is_some()) {
        return Err("--adaptive-beam requires --auto-hands without --beam".into());
    }
    if model.adaptive_refine && !adaptive {
        return Err("--adaptive-refine requires --adaptive-beam".into());
    }
    let span_model = span_model.unwrap_or_default();
    if span_model.in_keys()
        && (model.classic
            || model.context_model.is_some()
            || model.weights.is_some()
            || model.learned_repair_budget.is_some())
    {
        return Err("--span-model の balliauw-* は、半音の表で作った --classic、--context-model、--weights、--repair-learned-hands と併用できません".into());
    }
    bem::init_span_model(span_model)?;
    if model.context_model.is_some() {
        if model.classic {
            return Err("--context-model cannot be combined with --classic".into());
        }
        if model.weights.is_some() {
            return Err("--context-model cannot be combined with --weights".into());
        }
        if auto_hands {
            return Err("--context-model does not support --auto-hands".into());
        }
        if model.repair_midi {
            return Err("--context-model does not support --repair-midi".into());
        }
    }
    if auto_hands {
        if left || model.split.is_some() || model.classic {
            return Err(
                "--auto-hands cannot be combined with --left, --split-midi or --classic".into(),
            );
        }
        if midi::is_midi(&args[0]) {
            return midi::joint(
                &args[0],
                &args[1],
                model,
                width.unwrap_or(16),
                reattack,
                cross_weight.unwrap_or(DEFAULT_CROSS_WEIGHT),
                adaptive,
            );
        }
        let input = mxl::read(&args[0])?;
        if !args[1].to_ascii_lowercase().ends_with(".json") {
            if ![".xml", ".musicxml", ".mxl"]
                .iter()
                .any(|ext| args[1].to_ascii_lowercase().ends_with(ext))
            {
                return Err("joint output requires JSON, MusicXML or MXL".into());
            }
            let output = joint_output(
                &input,
                model,
                width.unwrap_or(16),
                reattack,
                true,
                cross_weight.unwrap_or(DEFAULT_CROSS_WEIGHT),
                adaptive,
            )?;
            return mxl::write(&args[1], &output);
        }
        let output = joint_output(
            &input,
            model,
            width.unwrap_or(16),
            reattack,
            false,
            cross_weight.unwrap_or(DEFAULT_CROSS_WEIGHT),
            adaptive,
        )?;
        let mut file = fs::File::create_new(&args[1]).map_err(|e| e.to_string())?;
        return file.write_all(output.as_bytes()).map_err(|e| e.to_string());
    }
    if midi::is_midi(&args[0]) {
        return midi::run(&args[0], &args[1], left, width, model, report_file);
    }
    let input = mxl::read(&args[0])?;
    let mut report = RelaxationReport::default();
    let (output, count) = generate(&input, left, width, model, &mut report)?;
    if report.learned_repair.is_some() {
        mxl::write_atomic(&args[1], &output)?;
    } else {
        mxl::write(&args[1], &output)?;
    }
    if let Some(file) = report_file {
        report.write(file, &args[0], &args[1])?;
    }
    if let Some(diagnostic) = report.learned_repair {
        eprintln!("{}", diagnostic.line());
    }
    for notice in [&report.graces, &report.ties].into_iter().flatten() {
        eprintln!("{notice}");
    }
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
    voice: Option<String>,
    // Set when repair moves this event to the other hand.
    moved: bool,
    // The note that starts a tie on this event that the score never ends;
    // the event is then read as untied there.
    unended_tie: Option<Node<'a, 'b>>,
}

fn read_part<'a, 'b>(
    part: Node<'a, 'b>,
    left: bool,
    clock: &mut bem::Clock,
    split: Option<i32>,
    mut boundaries: Option<&mut Vec<i32>>,
    strict_tempos: bool,
    repairs: Option<&mut ScoreRepairs>,
) -> Result<[Vec<Event<'a, 'b>>; 2]> {
    // Played notes in score order; ties are joined after the whole part is
    // read, in time order, because voices are written one after another.
    let mut played = Vec::new();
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
                        clock.divisions = d;
                        if divisions.replace(d).is_some_and(|v| v != d) {
                            return Err("途中の divisions 変更には未対応です".into());
                        }
                    }
                    continue;
                }
                "direction" | "sound" if clock.override_bpm.is_none() => {
                    for snd in n.descendants().filter(|v| v.has_tag_name("sound")) {
                        if let Some(value) = snd.attribute("tempo") {
                            let offset = child(snd, "offset")
                                .or_else(|| child(n, "offset"))
                                .filter(|v| v.attribute("sound") != Some("no"))
                                .map(|v| {
                                    v.text()
                                        .unwrap_or("")
                                        .trim()
                                        .parse::<i32>()
                                        .map_err(|_| "テンポのoffsetが不正です")
                                })
                                .transpose()?
                                .unwrap_or(0);
                            let tick = cursor
                                .checked_add(offset)
                                .filter(|t| *t >= 0)
                                .ok_or("テンポ位置が範囲外です")?;
                            let tempo = bpm(value)?;
                            if strict_tempos
                                && clock.changes.get(&tick).is_some_and(|old| *old != tempo)
                            {
                                return Err("conflicting tempos within part".into());
                            }
                            clock.changes.insert(tick, tempo);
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
            // Grace notes take no time and get no fingering; see `graces`.
            if child(n, "grace").is_some() {
                continue;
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
            // Cue notes are silent reminders of another part: they take time,
            // but nobody plays them. `previous` stays, so a cue chord's later
            // notes still find their onset.
            if child(n, "cue").is_some() {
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
            let hand = split.map_or(hand, |threshold| usize::from(key < threshold));
            let voice = child(n, "voice")
                .and_then(|v| v.text())
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty());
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
            played.push(Played {
                xml: n,
                hand,
                note: Note { p, on, off },
                fixed,
                voice,
                stop: tie("stop"),
                start: tie("start"),
            });
        }
        if let Some(b) = boundaries.as_deref_mut() {
            b.push(end);
        }
    }
    join_ties(played, repairs)
}

/// A played note as read, before its ties are joined.
struct Played<'a, 'b> {
    xml: Node<'a, 'b>,
    hand: usize,
    note: Note,
    fixed: Option<usize>,
    voice: Option<String>,
    stop: bool,
    start: bool,
}

/// Where a note is, for error messages: `小節 3 の E4`, or the measure alone
/// when the note has no spelling.
fn note_place(note: Node) -> String {
    let measure = note
        .ancestors()
        .find(|m| m.has_tag_name("measure"))
        .map_or_else(|| "?".to_string(), measure_label);
    match spelled(note) {
        Some(name) => format!("小節 {measure} の {name}"),
        None => format!("小節 {measure}"),
    }
}

/// Why a tie stop at `on` with `fixed` cannot continue `before`, if it cannot:
/// a gap or an overlap in time, or two different printed fingers.
fn tie_mismatch(before: &Event, on: i32, fixed: Option<usize>) -> Option<String> {
    let end = before.note.off;
    if end < on {
        Some(
            "前の音が終わってから、タイの終わりの音が始まります。1パートの楽譜なら、--auto-hands --repair-score で2つの音として読めます"
                .into(),
        )
    } else if end > on {
        Some("前の音が鳴っている間に、タイの終わりの音が始まります".into())
    } else {
        match (before.fixed, fixed) {
            (Some(a), Some(b)) if a != b => Some(format!(
                "タイでつながる音に、違う指番号 {} と {} が書かれています",
                a + 1,
                b + 1
            )),
            _ => None,
        }
    }
}

/// Joins tied notes into one event per attack. Notes are taken in time
/// order, the tie ends at each time before the attacks, so a tie may go on in
/// a voice that the score writes later. The events keep the score order of
/// their first notes.
fn join_ties<'a, 'b>(
    played: Vec<Played<'a, 'b>>,
    mut repairs: Option<&mut ScoreRepairs>,
) -> Result<[Vec<Event<'a, 'b>>; 2]> {
    let mut order: Vec<usize> = (0..played.len()).collect();
    order.sort_by_key(|&i| (played[i].note.on, !played[i].stop, i));
    // Each hand's events, with the score position of their first notes.
    let mut hands: [Vec<(usize, Event)>; 2] = [vec![], vec![]];
    // Open ties by hand and key: the event, the note that starts the tie and
    // the voice that holds it. Two voices may hold ties on one key at once.
    let mut ties = HashMap::<(usize, i32), Vec<(usize, Node, Option<String>)>>::new();
    for i in order {
        let Played {
            xml: n,
            hand,
            note,
            fixed,
            ref voice,
            stop,
            start,
        } = played[i];
        let Note { p, on, off } = note;
        let events = &mut hands[hand];
        if !stop {
            // A new attack in a voice that still holds a tie on this key,
            // after the tied note ended: that tie never got its end.
            if let Some(open) = ties.get_mut(&(hand, p)) {
                open.retain(|&(old, source, ref v)| {
                    let unended = v == voice && events[old].1.note.off <= on;
                    if unended {
                        events[old].1.unended_tie = Some(source);
                    }
                    !unended
                });
                if open.is_empty() {
                    ties.remove(&(hand, p));
                }
            }
        }
        let mut continuation = None;
        if stop {
            let open = ties
                .get_mut(&(hand, p))
                .ok_or_else(|| format!("{}: タイの開始音がありません", note_place(n)))?;
            let at = tie_start_for(open, events, on, voice.as_deref());
            let (id, source, _) = open.remove(at);
            if open.is_empty() {
                ties.remove(&(hand, p));
            }
            let e = &events[id].1;
            if let Some(report) = repairs.as_deref_mut().filter(|_| e.note.off < on) {
                report.gaps.push((e.note.off, on));
                for (node, kind) in [(source, "start"), (n, "stop")] {
                    for mark in node.descendants().filter(|m| {
                        (m.has_tag_name("tie") || m.has_tag_name("tied"))
                            && m.attribute("type") == Some(kind)
                    }) {
                        report.remove.push(mark.range());
                    }
                }
            } else if let Some(why) = tie_mismatch(e, on, fixed) {
                return Err(format!(
                    "{}: タイの時刻または指番号が一致しません（{why}）",
                    note_place(n)
                ));
            } else {
                continuation = Some(id);
            }
        }
        let id = if let Some(id) = continuation {
            let e = &mut events[id].1;
            e.note.off = off;
            e.fixed = e.fixed.or(fixed);
            id
        } else {
            events.push((
                i,
                Event {
                    note,
                    xml: n,
                    fixed,
                    voice: voice.clone(),
                    moved: false,
                    unended_tie: None,
                },
            ));
            events.len() - 1
        };
        if start {
            let open = ties.entry((hand, p)).or_default();
            if let Some(at) = open.iter().position(|(_, _, v)| v == voice) {
                // The voice already holds a tie on this key. If that note
                // ended before this one, its tie never got its end: read it
                // as an untied note.
                let (old, source, _) = open[at];
                if events[old].1.note.off > on {
                    return Err(format!(
                        "{}: タイが重複しています（同じ声部のタイの音が鳴っている間に、もう一度タイを始めています）",
                        note_place(n)
                    ));
                }
                open.remove(at);
                events[old].1.unended_tie = Some(source);
            }
            open.push((id, n, voice.clone()));
        }
    }
    // A tie still open at the end of the part never got its end either.
    for ((hand, _), open) in ties {
        for (id, source, _) in open {
            hands[hand][id].1.unended_tie = Some(source);
        }
    }
    Ok(hands.map(|mut events| {
        events.sort_by_key(|(first, _)| *first);
        events.into_iter().map(|(_, e)| e).collect()
    }))
}

/// Which open tie on a key a tie stop at `on` ends: one that ends right
/// there, in the stop's own voice if several do; otherwise one in its voice;
/// otherwise the first. `open` is never empty.
fn tie_start_for(
    open: &[(usize, Node<'_, '_>, Option<String>)],
    events: &[(usize, Event<'_, '_>)],
    on: i32,
    voice: Option<&str>,
) -> usize {
    let meets = |&(id, _, _): &(usize, Node, Option<String>)| events[id].1.note.off == on;
    let same = |(_, _, v): &(usize, Node, Option<String>)| v.as_deref() == voice;
    open.iter()
        .position(|t| meets(t) && same(t))
        .or_else(|| open.iter().position(meets))
        .or_else(|| open.iter().position(same))
        .unwrap_or(0)
}

// Prefer adding fingering to an existing MusicXML <technical> / <notations>
/// Records the hand of a note where the staff does not show it.
fn hand_mark(hand: usize) -> String {
    let name = ["right", "left"][hand];
    format!("<other-technical>bcno-apf:hand={name}</other-technical>")
}

/// Text of the mark that fixes a note's hand for `--auto-hands`, as
/// `<other-technical>bcno-apf:hand-pin=left</other-technical>` (or `=right`).
/// Unlike the output mark `bcno-apf:hand=`, the score's author writes it.
const HAND_PIN: &str = "bcno-apf:hand-pin=";

/// The hand a note is pinned to (0 right, 1 left), if it carries a hand pin.
fn hand_pin(note: Node<'_, '_>) -> Result<Option<usize>> {
    let mut marks = note.descendants().filter_map(|n| {
        n.has_tag_name("other-technical")
            .then(|| n.text())
            .flatten()
            .and_then(|t| t.trim().strip_prefix(HAND_PIN))
    });
    let Some(value) = marks.next() else {
        return Ok(None);
    };
    if marks.next().is_some() {
        return Err("一音に複数の手の指定（bcno-apf:hand-pin）があります".into());
    }
    match value.trim() {
        "right" => Ok(Some(0)),
        "left" => Ok(Some(1)),
        _ => Err("手の指定は bcno-apf:hand-pin=left または =right で書いてください".into()),
    }
}

/// Every hand pin in the score must sit on a note that starts an attack:
/// a pin on a tie continuation or a rest would otherwise be dropped silently.
fn check_hand_pin_marks(doc: &Document<'_>, attacks: &[Node<'_, '_>]) -> Result<()> {
    let starts: std::collections::HashSet<usize> =
        attacks.iter().map(|n| n.range().start).collect();
    for mark in doc.descendants().filter(|n| {
        n.has_tag_name("other-technical")
            && n.text().is_some_and(|t| t.trim().starts_with(HAND_PIN))
    }) {
        let note = mark.ancestors().find(|n| n.has_tag_name("note"));
        if let Some(note) = note.filter(|n| !starts.contains(&n.range().start)) {
            hand_pin(note)?;
            return Err("手の指定（bcno-apf:hand-pin）は、タイの続きや休符、装飾音、キュー音符ではなく打鍵する音に書いてください".into());
        }
        if note.is_none() {
            return Err("手の指定（bcno-apf:hand-pin）は音の中に書いてください".into());
        }
    }
    Ok(())
}

fn is_hand_mark(node: Node<'_, '_>) -> bool {
    node.has_tag_name("other-technical")
        && node.text().is_some_and(|t| t.starts_with("bcno-apf:hand="))
}

// Rewrite the <staff> element of a note so the output reflects the hand that
// the solver actually used (relevant after a staff-based repair moves a note).
fn staff_edit(note: Node<'_, '_>, input: &str, new_staff: usize) -> Result<(usize, usize, String)> {
    let staff = note
        .children()
        .find(|n| n.has_tag_name("staff"))
        .ok_or("staff element missing")?;
    let range = staff.range();
    let xml = &input[range.clone()];
    let open_end = range.start + xml.find('>').ok_or("staff open tag missing")? + 1;
    let close_start = range.start + xml.rfind('<').ok_or("staff close tag missing")?;
    Ok((open_end, close_start, new_staff.to_string()))
}
fn technical_edit(
    note: Node<'_, '_>,
    input: &str,
    fingering: &str,
) -> Result<(usize, usize, String)> {
    if let Some(notations) = child(note, "notations") {
        if let Some(technical) = child(notations, "technical") {
            return insert_into(technical, input, fingering);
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

fn insert_into(
    element: Node<'_, '_>,
    input: &str,
    content: &str,
) -> Result<(usize, usize, String)> {
    let range = element.range();
    let xml = &input[range.clone()];
    if let Some(open) = xml.strip_suffix("/>") {
        // Expand self-closing elements, retaining attributes and namespace prefixes.
        let qualified_name = open
            .strip_prefix('<')
            .and_then(|s| {
                s.split(|c: char| c.is_whitespace() || c == '/' || c == '>')
                    .next()
            })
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

fn extract<'a, 'b>(
    doc: &'a Document<'b>,
    left: bool,
    clock: &mut bem::Clock,
    split: Option<i32>,
) -> Result<[Vec<Event<'a, 'b>>; 2]> {
    extract_score(doc, left, clock, split, None)
}

#[derive(Default)]
struct ScoreRepairs {
    gaps: Vec<(i32, i32)>,
    remove: Vec<std::ops::Range<usize>>,
    rolls: Vec<i32>,
    // Rolls too long for their shortest note, played in fewer steps.
    squeezed: Vec<i32>,
}

fn extract_score<'a, 'b>(
    doc: &'a Document<'b>,
    left: bool,
    clock: &mut bem::Clock,
    split: Option<i32>,
    repairs: Option<&mut ScoreRepairs>,
) -> Result<[Vec<Event<'a, 'b>>; 2]> {
    extract_score_with_clock_policy(doc, left, clock, split, repairs, false)
}

fn extract_score_with_clock_policy<'a, 'b>(
    doc: &'a Document<'b>,
    left: bool,
    clock: &mut bem::Clock,
    split: Option<i32>,
    repairs: Option<&mut ScoreRepairs>,
    strict_tempos: bool,
) -> Result<[Vec<Event<'a, 'b>>; 2]> {
    if doc
        .descendants()
        .any(|n| n.is_element() && n.tag_name().namespace().is_some())
    {
        return Err("名前空間付きのMusicXML要素には対応していません".into());
    }
    let root = doc.root_element();
    if !root.has_tag_name("score-partwise") {
        return Err("score-partwise 形式が必要です".into());
    }
    let mut parts = root.children().filter(|p| p.has_tag_name("part"));
    let part = parts.next().ok_or("パートがありません")?;
    if parts.next().is_some() {
        return Err("ピアノ1パートのみを指定してください".into());
    }
    let mut hands = read_part(part, left, clock, split, None, strict_tempos, repairs)?;
    if hands.iter().all(Vec::is_empty) {
        return Err("音符がありません".into());
    }
    for events in &mut hands {
        events.sort_by_key(|e| (e.note.on, e.note.p));
    }
    Ok(hands)
}

// No source files or output score are changed: compare parsed fixed-hand
// physical attacks and exact effective native clock only.
fn compare_timeline(midi_path: &str, xml_path: &str, left: bool, split: Option<i32>) -> Result<()> {
    use timeline_compare::{compare, incomparable, snapshot, Attack};
    let midi_snapshot = midi::comparison_snapshot(midi_path, left, split)?;
    let input = mxl::read(xml_path).map_err(|_| incomparable("cannot read MusicXML/MXL input"))?;
    let doc = parse_xml(&input).map_err(|_| incomparable("invalid MusicXML input"))?;
    for n in doc.descendants().filter(|n| n.is_element()) {
        let reason = match n.tag_name().name() {
            "tie" | "tied" => Some("MusicXML tie"),
            "grace" => Some("MusicXML grace note"),
            "pedal" => Some("MusicXML pedal"),
            _ if ["damper-pedal", "sostenuto-pedal", "soft-pedal"]
                .iter()
                .any(|a| n.attribute(*a).is_some()) =>
            {
                Some("MusicXML pedal")
            }
            _ if is_hand_mark(n) => Some("existing learned-hand metadata"),
            _ => None,
        };
        if let Some(reason) = reason {
            return Err(incomparable(reason));
        }
    }
    let mut clock = bem::Clock::default();
    let hands = extract_score_with_clock_policy(&doc, left, &mut clock, split, None, true)
        .map_err(|e| match e.as_str() {
            "conflicting tempos within part" => incomparable("conflicting MusicXML tempos"),
            _ => incomparable("native MusicXML parser rejected input"),
        })?;
    clock.divisions = clock.divisions.max(1);
    let mut attacks = Vec::new();
    for (h, group) in hands.iter().enumerate() {
        for event in group {
            if event.fixed.is_some() {
                return Err(incomparable(
                    "MusicXML finger pins have no paired MIDI constraint",
                ));
            }
            let n = event.note;
            attacks.push(Attack {
                on: n.on,
                off: n.off,
                pitch: if h == 1 { 124 - n.p } else { n.p },
                left: h == 1,
            });
        }
    }
    println!("{}", compare(&midi_snapshot, &snapshot(&clock, attacks)?)?);
    Ok(())
}

// Explicit two-part convention: first part right, second part left.
fn extract_two<'a, 'b>(
    doc: &'a Document<'b>,
    clock: &mut bem::Clock,
) -> Result<[Vec<Event<'a, 'b>>; 2]> {
    let root = doc.root_element();
    if !root.has_tag_name("score-partwise")
        || doc
            .descendants()
            .any(|n| n.is_element() && n.tag_name().namespace().is_some())
    {
        return Err("two-part input requires unnamespaced score-partwise".into());
    }
    let parts: Vec<_> = root.children().filter(|p| p.has_tag_name("part")).collect();
    if parts.len() != 2 {
        return Err("--two-parts requires exactly two parts".into());
    }
    let mut result = [vec![], vec![]];
    let mut resolution = None;
    let mut expected_boundaries = None;
    for (i, part) in parts.into_iter().enumerate() {
        for n in part
            .descendants()
            .filter(|n| n.has_tag_name("staff") || n.has_tag_name("staves"))
        {
            if n.text().map(str::trim) != Some("1") {
                return Err("--two-parts requires single-staff parts".into());
            }
        }
        let mut local = bem::Clock {
            override_bpm: clock.override_bpm,
            ..Default::default()
        };
        let mut boundaries = Vec::new();
        let mut hands = read_part(
            part,
            i == 1,
            &mut local,
            None,
            Some(&mut boundaries),
            true,
            None,
        )?;
        if let Some(expected) = &expected_boundaries {
            if expected != &boundaries {
                return Err("two-part measure boundaries must match".into());
            }
        } else {
            expected_boundaries = Some(boundaries);
        }
        let d = local.divisions.max(1);
        if resolution.replace(d).is_some_and(|old| old != d) {
            return Err("two-part divisions must match".into());
        }
        for (tick, bpm) in local.changes {
            if clock
                .changes
                .insert(tick, bpm)
                .is_some_and(|old| old != bpm)
            {
                return Err("conflicting part tempos".into());
            }
        }
        result[i] = std::mem::take(&mut hands[i]);
        result[i].sort_by_key(|e| (e.note.on, e.note.p));
    }
    clock.divisions = resolution.unwrap_or(1);
    if result.iter().all(Vec::is_empty) {
        return Err("no notes".into());
    }
    Ok(result)
}

#[test]
fn two_parts_explicit() {
    let xml = r#"<score-partwise><part id="R"><measure><attributes><divisions>4</divisions></attributes><note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration></note></measure></part><part id="L"><measure><attributes><divisions>4</divisions></attributes><note><pitch><step>C</step><octave>2</octave></pitch><duration>4</duration></note></measure></part></score-partwise>"#;
    assert!(annotate(xml, false, None).is_err());
    let model = Model {
        two_parts: true,
        ..Default::default()
    };
    let (out, count) = generate_quiet(xml, false, None, model).unwrap();
    assert_eq!(count, 2);
    let doc = parse_xml(&out).unwrap();
    let hands = extract_two(&doc, &mut bem::Clock::default()).unwrap();
    assert_eq!(hands[0][0].note.p, 72);
    assert_eq!(hands[1][0].note.p, 88);
    assert!(hands.iter().all(|h| h.len() == 1 && h[0].fixed.is_some()));
    let bad = xml.replacen("<divisions>4", "<divisions>8", 1);
    assert!(generate_quiet(
        &bad,
        false,
        None,
        Model {
            two_parts: true,
            ..Default::default()
        }
    )
    .is_err());
}

#[test]
fn two_parts_measure_alignment() {
    fn part(id: &str, first: i32, second: i32) -> String {
        format!(
            r#"<part id="{id}"><measure implicit="yes"><attributes><divisions>4</divisions></attributes><note><pitch><step>C</step><octave>4</octave></pitch><duration>{first}</duration></note></measure><measure><note><rest/><duration>{second}</duration></note></measure></part>"#
        )
    }
    for (a, b, ok) in [(1, 4, true), (2, 3, false), (1, 3, false)] {
        let xml = format!(
            "<score-partwise>{}{}</score-partwise>",
            part("R", 1, 4),
            part("L", a, b)
        );
        let doc = parse_xml(&xml).unwrap();
        assert_eq!(extract_two(&doc, &mut bem::Clock::default()).is_ok(), ok);
    }
    let xml = format!(
        "<score-partwise>{}{}</score-partwise>",
        part("R", 1, 4),
        part("L", 1, 4).replace(
            "<measure><note><rest/><duration>4</duration></note></measure>",
            ""
        )
    );
    assert!(extract_two(&parse_xml(&xml).unwrap(), &mut bem::Clock::default()).is_err());
}

#[cfg(test)]
fn annotate(input: &str, left: bool, width: Option<usize>) -> Result<(String, usize)> {
    generate_quiet(input, left, width, Model::default())
}

#[derive(Default)]
struct Model {
    #[cfg(target_arch = "wasm32")]
    browser_playback: bool,
    two_parts: bool,
    classic: bool,
    split: Option<i32>,
    bpm: Option<f64>,
    weights: Option<bem::Features>,
    context_model: Option<bem::context::ContextWeights>,
    // Opt-in: move conflicting later voices to the other hand for staff-based
    // splits. Default preserves the original fixed-hand assignment.
    repair_staff_overlaps: bool,
    // Fall back to penalized fingerings where the hard limits allow none.
    relaxed: bool,
    // Learned hand of each note, instead of the staff or a fixed key.
    hands: Option<bem::hands::Hands>,
    // Explicit opt-in; never use a hidden fallback in the ordinary inference path.
    learned_repair_budget: Option<u64>,
    // Learned finger-history costs added to BEM-1.
    history: Option<&'static bem::history::Learned>,
    // Opt-in: normalize common malformed MIDI (#181). Default rejects it.
    repair_midi: bool,
    release_on_block: bool,
    // Opt-in: release notes still held at the same hand's next attack (#316).
    release_legato: bool,
    // MIDI with --auto-hands: where every search is blocked by held keys, let go of
    // the held notes that block an attack, as a performer would (#333).
    release_blocked: bool,
    hand_candidates: Option<usize>,
    candidate_details: bool,
    repeat_weight: Option<i64>,
    repair_score: bool,
    finger_scale: Option<i64>,
    // Caps the joint search's transitions below its usual budget. No CLI
    // option sets it; tests use it to reach a real resource stop.
    joint_budget: Option<usize>,
    adaptive_refine: bool,
    browser_adaptive_budget: Option<usize>,
    // Opt-in cost for using a finger again before it has recovered (#224).
    recovery: Option<bem::Recovery>,
}

// One recovery time for every finger, or five separated by commas, thumb first.
fn recovery_times(text: &str) -> Result<[i64; 5]> {
    let error = || "--recovery-ms は 1〜2000 の整数を1つか、コンマで区切って5つです".to_string();
    let values = text
        .split(',')
        .map(|v| v.parse::<i64>().ok().filter(|t| (1..=2000).contains(t)))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(error)?;
    match values[..] {
        [t] => Ok([t; 5]),
        [a, b, c, d, e] => Ok([a, b, c, d, e]),
        _ => Err(error()),
    }
}
// A fixed staff split can put two voices of one staff in the same hand. If
// their intervals overlap beyond the playable span, move the later voice to
// the other hand. This is deliberately limited to staff-based splits.
fn hard_hand_conflict(a: &Note, b: &Note) -> bool {
    a.on < b.off && b.on < a.off && ((a.p == b.p && a.on != b.on) || (a.p - b.p).abs() > 15)
}

fn voice_number(event: &Event<'_, '_>) -> Option<u64> {
    event.voice.as_deref()?.parse().ok()
}

// Only pairwise hard conflicts are detected: same key with different onsets,
// or intervals wider than 15 semitones. Finger-specific spans, more than five
// simultaneous distinct keys, and pinned fingers are not modelled here; the
// destination check rejects moves that would create an overloaded simultaneous
// chord, but it cannot guarantee solver feasibility. Voice labels must parse
// as numbers; non-numeric labels are ignored. Empty hands disable repair.
// Edge construction is O(n^2) in the number of events per hand.
fn conflict_edges(events: &[Event<'_, '_>]) -> Vec<(usize, usize)> {
    let mut edges = Vec::new();
    for i in 0..events.len() {
        for j in i + 1..events.len() {
            if events[j].note.on >= events[i].note.off {
                break;
            }
            if hard_hand_conflict(&events[i].note, &events[j].note) {
                edges.push((i, j));
            }
        }
    }
    edges
}

fn repair_hand(hand: usize, hands: &mut [Vec<Event<'_, '_>>; 2]) -> usize {
    let other = 1 - hand;
    let Some(primary) = hands[hand].iter().filter_map(voice_number).min() else {
        return 0;
    };
    let mut moved = 0;
    loop {
        let edges = conflict_edges(&hands[hand]);
        if edges.is_empty() {
            return moved;
        }
        let mut degrees = HashMap::new();
        for &(i, j) in &edges {
            *degrees.entry(i).or_insert(0) += 1;
            *degrees.entry(j).or_insert(0) += 1;
        }
        let mut candidates: Vec<_> = degrees
            .into_iter()
            .filter_map(|(index, degree)| {
                let event = &hands[hand][index];
                // Never reinterpret a pinned finger or move only one segment of a tie.
                if event.fixed.is_some()
                    || event.moved
                    || child(event.xml, "staff").is_none()
                    || event
                        .xml
                        .descendants()
                        .any(|n| n.has_tag_name("tie") || n.has_tag_name("tied"))
                {
                    return None;
                }
                let voice = voice_number(event)?;
                (voice > primary).then_some((index, degree, voice))
            })
            .collect();
        candidates.sort_by_key(|&(index, degree, voice)| {
            (
                Reverse(degree),
                Reverse(voice),
                hands[hand][index].note.on,
                index,
            )
        });
        let Some(index) = candidates.into_iter().find_map(|(index, _, _)| {
            let note = Note {
                p: 124 - hands[hand][index].note.p,
                ..hands[hand][index].note
            };
            // Destination must not create a hard conflict or an overloaded
            // simultaneous chord (a hand has at most five fingers).
            // Maximum simultaneous distinct keys, not total intersecting events.
            let overlaps: Vec<_> = hands[other]
                .iter()
                .filter(|e| e.note.on < note.off && note.on < e.note.off)
                .collect();
            for tick in
                std::iter::once(note.on).chain(overlaps.iter().map(|e| e.note.on.max(note.on)))
            {
                let mut keys = std::collections::BTreeSet::from([note.p]);
                for e in &overlaps {
                    if e.note.on <= tick && tick < e.note.off {
                        keys.insert(e.note.p);
                    }
                }
                if keys.len() > 5 {
                    return None;
                }
            }
            (!hands[other]
                .iter()
                .any(|event| hard_hand_conflict(&note, &event.note)))
            .then_some(index)
        }) else {
            return moved;
        };
        let mut event = hands[hand].remove(index);
        event.note.p = 124 - event.note.p;
        event.moved = true;
        hands[other].push(event);
        hands[hand].sort_by_key(|event| (event.note.on, event.note.p));
        hands[other].sort_by_key(|event| (event.note.on, event.note.p));
        moved += 1;
    }
}

fn repair_fixed_staff_overlaps(hands: &mut [Vec<Event<'_, '_>>; 2]) -> usize {
    if hands[0].is_empty() || hands[1].is_empty() {
        return 0;
    }
    repair_hand(0, hands) + repair_hand(1, hands)
}

/// Whether the learned model gives each note to the left hand. Notes of one key
/// struck at once are one attack and stay together.
fn learned_hands(
    notes: &[Note],
    model: &bem::hands::Hands,
    clock: &bem::Clock,
) -> Result<Vec<bool>> {
    let mut order: Vec<_> = (0..notes.len()).collect();
    order.sort_by_key(|&i| (notes[i].on, notes[i].p));
    let mut attacks: Vec<Note> = Vec::new();
    let mut place = vec![0; notes.len()];
    for i in order {
        let n = notes[i];
        match attacks.last_mut().filter(|a| (a.on, a.p) == (n.on, n.p)) {
            Some(a) => a.off = a.off.max(n.off),
            None => attacks.push(n),
        }
        place[i] = attacks.len() - 1;
    }
    let left = model.assign(&attacks, clock)?;
    Ok(place.into_iter().map(|j| left[j]).collect())
}

/// Replace the hands read from the staves by those of the learned model.
fn reassign(
    hands: &mut [Vec<Event<'_, '_>>; 2],
    model: &bem::hands::Hands,
    clock: &bem::Clock,
) -> Result<()> {
    let mut events: Vec<_> = std::mem::take(&mut hands[0]);
    events.extend(std::mem::take(&mut hands[1]).into_iter().map(|mut e| {
        e.note.p = 124 - e.note.p;
        e
    }));
    let notes: Vec<_> = events.iter().map(|e| e.note).collect();
    for (mut event, left) in events.into_iter().zip(learned_hands(&notes, model, clock)?) {
        if left {
            event.note.p = 124 - event.note.p;
        }
        hands[usize::from(left)].push(event);
    }
    for events in hands {
        events.sort_by_key(|e| (e.note.on, e.note.p));
    }
    Ok(())
}

// Derive source IDs before hand reassignment; a staff is not a hand lock.
// Preserve alias identity and digit pins for the existing edit/scatter path.
fn reassign_with_repair(
    hands: &mut [Vec<Event<'_, '_>>; 2],
    model: &bem::hands::Hands,
    history: Option<&bem::history::Learned>,
    clock: &bem::Clock,
    weights: bem::Features,
    transitions: u64,
) -> Result<([Vec<usize>; 2], learned_repair::Diagnostic)> {
    let mut events = std::mem::take(&mut hands[0]);
    events.extend(std::mem::take(&mut hands[1]).into_iter().map(|mut e| {
        e.note.p = 124 - e.note.p;
        e
    }));
    let inputs = events
        .iter()
        .map(|e| learned_repair::Input {
            note: e.note,
            pin: e.fixed,
        })
        .collect::<Vec<_>>();
    let (choices, diagnostic) =
        learned_repair::solve(&inputs, model, history, clock, weights, transitions)?;
    if choices.len() != events.len() {
        return Err("hand repair event count mismatch".into());
    }
    let mut groups = [Vec::new(), Vec::new()];
    for (mut event, choice) in events.into_iter().zip(choices) {
        if choice.left {
            event.note.p = 124 - event.note.p;
        }
        groups[usize::from(choice.left)].push((event, choice.finger));
    }
    let mut fingers = [Vec::new(), Vec::new()];
    for (hand, group) in groups.iter_mut().enumerate() {
        group.sort_by_key(|(e, _)| (e.note.on, e.note.p));
        for (event, finger) in group.drain(..) {
            hands[hand].push(event);
            fingers[hand].push(finger);
        }
    }
    Ok((fingers, diagnostic))
}

// Collapse only simultaneous attacks on the same key within one assigned hand.
/// Collapsed notes, their finger pins, and each source note's index into them.
type Normalized = (Vec<Note>, Vec<Option<usize>>, Vec<usize>);

fn normalize_attacks(events: &[Event<'_, '_>]) -> Result<Normalized> {
    let mut notes: Vec<Note> = Vec::new();
    let mut pins: Vec<Option<usize>> = Vec::new();
    let mut mapping = Vec::new();
    for e in events {
        if let Some(last) = notes
            .last_mut()
            .filter(|n| n.on == e.note.on && n.p == e.note.p)
        {
            last.off = last.off.max(e.note.off);
            let pin = pins.last_mut().unwrap();
            if pin.is_some() && e.fixed.is_some() && *pin != e.fixed {
                return Err("conflicting fingerings on simultaneous same-key notes".into());
            }
            *pin = pin.or(e.fixed);
        } else {
            notes.push(e.note);
            pins.push(e.fixed);
        }
        mapping.push(notes.len() - 1);
    }
    Ok((notes, pins, mapping))
}

// Used by bench/real_driver.rs, which is injected into temporary benchmark builds.
#[allow(dead_code)]
pub(crate) struct BenchmarkPiece {
    pub clock: bem::Clock,
    pub notes: [Vec<Note>; 2],
    pub pins: [Vec<Option<usize>>; 2],
}

#[allow(dead_code)]
pub(crate) fn benchmark_prepare(path: &str, two_parts: bool) -> Result<BenchmarkPiece> {
    let input = mxl::read(path)?;
    let doc = parse_xml(&input)?;
    let mut clock = bem::Clock::default();
    let hands = if two_parts {
        extract_two(&doc, &mut clock)?
    } else {
        extract(&doc, false, &mut clock, None)?
    };
    clock.divisions = clock.divisions.max(1);
    let mut notes = [Vec::new(), Vec::new()];
    let mut pins = [Vec::new(), Vec::new()];
    for hand in 0..2 {
        let (hand_notes, hand_pins, _) = normalize_attacks(&hands[hand])?;
        notes[hand] = hand_notes;
        pins[hand] = hand_pins;
    }
    Ok(BenchmarkPiece { clock, notes, pins })
}

#[test]
fn fixed_staff_repair_moves_conflicting_later_voice_for_bem1_and_bem2() {
    let xml = r#"<score-partwise><part><measure><attributes><divisions>4</divisions><staves>2</staves></attributes><note><pitch><step>F</step><alter>1</alter><octave>4</octave></pitch><duration>1</duration><voice>1</voice><type>16th</type><staff>1</staff></note><backup><duration>1</duration></backup><note><pitch><step>B</step><octave>5</octave></pitch><duration>4</duration><voice>2</voice><type>quarter</type><staff>1</staff></note><note><pitch><step>C</step><octave>3</octave></pitch><duration>1</duration><voice>5</voice><type>16th</type><staff>2</staff></note></measure></part></score-partwise>"#;
    let doc = parse_xml(xml).unwrap();
    let mut hands = extract(&doc, false, &mut bem::Clock::default(), None).unwrap();
    assert_eq!(hands[0].len(), 2);
    assert_eq!(hands[1].len(), 1);
    assert_eq!(repair_fixed_staff_overlaps(&mut hands), 1);
    assert_eq!(hands[0].len(), 1);
    assert_eq!(hands[1].len(), 2);
    assert_eq!(hands[1][0].note.p, 41);

    let model1 = Model {
        repair_staff_overlaps: true,
        ..Default::default()
    };
    let model2 = Model {
        context_model: Some([bem::DEFAULT; 4]),
        repair_staff_overlaps: true,
        ..Default::default()
    };
    let (out1, count1) = generate_quiet(xml, false, None, model1).unwrap();
    let (out2, count2) = generate_quiet(xml, false, None, model2).unwrap();
    assert_eq!(count1, 3);
    assert_eq!(count2, 3);
    assert_eq!(out1, out2);
    // The moved voice-2 note is now reported on staff 2.
    let parsed = parse_xml(&out1).unwrap();
    let moved = parsed
        .descendants()
        .find(|n| n.has_tag_name("note") && child(*n, "voice").and_then(|v| v.text()) == Some("2"))
        .unwrap();
    assert_eq!(child(moved, "staff").and_then(|v| v.text()), Some("2"));
    assert!(generate_quiet(&out1, false, None, Model::default()).is_ok());
    assert!(generate_quiet(xml, false, None, Model::default()).is_err());
    let pinned = xml.replace(
        "<voice>2</voice>",
        "<voice>2</voice><notations><technical><fingering>2</fingering></technical></notations>",
    );
    assert!(generate_quiet(
        &pinned,
        false,
        None,
        Model {
            repair_staff_overlaps: true,
            ..Default::default()
        }
    )
    .is_err());
    let tied = xml.replace("<voice>2</voice>", "<tie type=\"start\"/><voice>2</voice>").replace("</measure>", "<backup><duration>1</duration></backup><note><pitch><step>B</step><octave>5</octave></pitch><duration>1</duration><tie type=\"stop\"/><voice>2</voice><staff>1</staff></note></measure>");
    let doc = parse_xml(&tied).unwrap();
    let mut hands = extract(&doc, false, &mut bem::Clock::default(), None).unwrap();
    assert_eq!(repair_fixed_staff_overlaps(&mut hands), 0);
    assert!(generate_quiet(
        &tied,
        false,
        None,
        Model {
            repair_staff_overlaps: true,
            ..Default::default()
        }
    )
    .is_err());
}

#[test]
fn staff_repair_preserves_feasible_input() {
    // A single voice on each staff has no hard conflict; repair must not move
    // anything and output must be identical with the flag on or off.
    let xml = r#"<score-partwise><part><measure><attributes><divisions>4</divisions><staves>2</staves></attributes><note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note><note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><voice>1</voice><staff>2</staff></note></measure></part></score-partwise>"#;
    let doc = parse_xml(xml).unwrap();
    let mut hands = extract(&doc, false, &mut bem::Clock::default(), None).unwrap();
    assert_eq!(repair_fixed_staff_overlaps(&mut hands), 0);
    let off = Model::default();
    let on = Model {
        repair_staff_overlaps: true,
        ..Default::default()
    };
    let (a, _) = generate_quiet(xml, false, None, off).unwrap();
    let (b, _) = generate_quiet(xml, false, None, on).unwrap();
    assert_eq!(a, b);
}

#[test]
fn staff_repair_is_opt_in_by_default() {
    // Default preserves the fixed-hand assignment: scarlatti-style conflicts
    // are not repaired unless the flag is set.
    let xml = r#"<score-partwise><part><measure><attributes><divisions>4</divisions><staves>2</staves></attributes><note><pitch><step>F</step><alter>1</alter><octave>4</octave></pitch><duration>1</duration><voice>1</voice><type>16th</type><staff>1</staff></note><backup><duration>1</duration></backup><note><pitch><step>B</step><octave>5</octave></pitch><duration>4</duration><voice>2</voice><type>quarter</type><staff>1</staff></note><note><pitch><step>C</step><octave>3</octave></pitch><duration>1</duration><voice>5</voice><type>16th</type><staff>2</staff></note></measure></part></score-partwise>"#;
    let doc = parse_xml(xml).unwrap();
    let mut hands = extract(&doc, false, &mut bem::Clock::default(), None).unwrap();
    // The repair function itself still works when called directly.
    assert_eq!(repair_fixed_staff_overlaps(&mut hands), 1);
}

#[test]
fn simultaneous_same_key_normalization() {
    let xml = r#"<score-partwise><part><measure><attributes><divisions>4</divisions></attributes><note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><notations><technical><fingering>2</fingering></technical></notations></note><backup><duration>2</duration></backup><note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration></note></measure></part></score-partwise>"#;
    let doc = parse_xml(xml).unwrap();
    let hands = extract(&doc, false, &mut bem::Clock::default(), None).unwrap();
    let (notes, pins, map) = normalize_attacks(&hands[0]).unwrap();
    assert_eq!(notes.len(), 1);
    assert_eq!(notes[0].off, 4);
    assert_eq!(pins, vec![Some(1)]);
    assert_eq!(map, vec![0, 0]);
    let (out, count) = annotate(xml, false, None).unwrap();
    assert_eq!(count, 1);
    let parsed = parse_xml(&out).unwrap();
    assert_eq!(
        parsed
            .descendants()
            .filter(|n| n.has_tag_name("fingering") && n.text() == Some("2"))
            .count(),
        2
    );
    let bad = xml.replace("<duration>4</duration></note>","<duration>4</duration><notations><technical><fingering>3</fingering></technical></notations></note>");
    assert!(annotate(&bad, false, None).is_err());
}

// Starts the XML comment that lists broken limits inside a MusicXML output.
const RELAXATION_MARK: &str = "bcno-apf-relaxation-v1";

/// `"span_model":"balliauw-small",` for a table other than the default, which
/// outputs leave unnamed as before.
fn span_model_field() -> String {
    let model = bem::span_model();
    if model == bem::SpanModel::default() {
        String::new()
    } else {
        format!(r#""span_model":"{}","#, model.name())
    }
}

/// The JSON field for how far a grip goes past the practical span, named by
/// the unit of the span table in use.
fn excess_field() -> &'static str {
    if bem::span_model().in_keys() {
        "excess_keys"
    } else {
        "excess_semitones"
    }
}

/// The unit of `excess_field` in notices.
fn excess_unit() -> &'static str {
    if bem::span_model().in_keys() {
        "鍵（14鍵単位）"
    } else {
        "半音"
    }
}

// Stream the existing noncryptographic file identifier. These are the bytes
// reread at report time, not a snapshot guarantee for concurrent modification.
fn report_fingerprint(mut reader: impl std::io::Read) -> Result<String> {
    let mut buffer = [0u8; 64 * 1024];
    let mut hash = 0xcbf29ce484222325u64;
    loop {
        let n = match reader.read(&mut buffer) {
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e.to_string()),
        };
        if n == 0 {
            break;
        }
        for &b in &buffer[..n] {
            hash = (hash ^ u64::from(b)).wrapping_mul(0x100000001b3);
        }
    }
    Ok(format!("fnv1a64:{hash:016x}"))
}
fn report_file_fingerprint(path: &str) -> Result<String> {
    report_fingerprint(fs::File::open(path).map_err(|e| e.to_string())?)
}

#[cfg(test)]
mod relaxation_fingerprint_tests {
    use super::*;
    use std::io::{self, Cursor, Read};

    struct Chunked {
        inner: Cursor<Vec<u8>>,
        interrupt: bool,
        error_after_first: bool,
        read_once: bool,
    }
    impl Read for Chunked {
        fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
            if self.interrupt {
                self.interrupt = false;
                return Err(io::ErrorKind::Interrupted.into());
            }
            if self.error_after_first && self.read_once {
                return Err(io::Error::other("synthetic read error"));
            }
            self.read_once = true;
            let n = out.len().min(71);
            self.inner.read(&mut out[..n])
        }
    }
    #[test]
    fn report_fingerprint_matches_old_fold_and_propagates_read_errors() {
        assert_eq!(
            report_fingerprint(Cursor::new(b"hello")).unwrap(),
            "fnv1a64:a430d84680aabd0b"
        );
        for len in [0, 1, 65535, 65536, 65537, 131089] {
            let bytes: Vec<u8> = (0..len).map(|x| (x % 251) as u8).collect();
            let hash = bytes.iter().fold(0xcbf29ce484222325u64, |h, &b| {
                (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
            });
            let expected = format!("fnv1a64:{hash:016x}");
            assert_eq!(report_fingerprint(Cursor::new(&bytes)).unwrap(), expected);
            assert_eq!(
                report_fingerprint(Chunked {
                    inner: Cursor::new(bytes),
                    interrupt: true,
                    error_after_first: false,
                    read_once: false,
                })
                .unwrap(),
                expected
            );
        }
        let result = report_fingerprint(Chunked {
            inner: Cursor::new(vec![42; 100]),
            interrupt: false,
            error_after_first: true,
            read_once: false,
        });
        assert_eq!(result.unwrap_err(), "synthetic read error");
    }
}

/// Every place where the output breaks the hand limits, in written pitches.
#[derive(Default)]
struct RelaxationReport {
    #[cfg(target_arch = "wasm32")]
    playback: Option<Vec<(Note, usize, usize)>>,
    #[cfg(target_arch = "wasm32")]
    playback_clock: Option<bem::Clock>,
    #[cfg(target_arch = "wasm32")]
    playback_releases: std::collections::BTreeMap<(usize, usize), i32>,
    divisions: i32,
    released: Vec<String>,
    stretched: Vec<String>,
    learned_repair: Option<learned_repair::Diagnostic>,
    // Printed after the score is written.
    graces: Option<String>,
    ties: Option<String>,
}
impl RelaxationReport {
    fn add(
        &mut self,
        hand: usize,
        notes: &[Note],
        path: &[usize],
        relaxed: &[bem::Relaxed],
        events: &[Event<'_, '_>],
    ) {
        if relaxed.is_empty() {
            return;
        }
        let name = ["right", "left"][hand];
        let pitch = |i: usize| {
            if hand == 1 {
                124 - notes[i].p
            } else {
                notes[i].p
            }
        };
        let (mut early, mut excess_total) = (0, 0);
        for item in relaxed {
            match *item {
                bem::Relaxed::Released { note, tick } => {
                    early += 1;
                    #[cfg(target_arch = "wasm32")]
                    if self.playback.is_some() {
                        self.playback_releases.insert((hand, note), tick);
                    }

                    let n = notes[note];
                    self.released.push(format!(
                        r#"{{"hand":"{name}","pitch":{},"finger":{},"onset_tick":{},"written_end_tick":{},"release_tick":{tick}}}"#,
                        pitch(note), path[note] + 1, n.on, n.off
                    ));
                }
                bem::Relaxed::Stretched { low, high, excess } => {
                    excess_total += excess;
                    // Reflection swaps low and high in the left hand.
                    let (low, high) = if hand == 1 { (high, low) } else { (low, high) };
                    self.stretched.push(format!(
                        r#"{{"hand":"{name}","onset_tick":{},"pitches":[{},{}],"fingers":[{},{}],"{}":{excess}}}"#,
                        notes[low].on, pitch(low), pitch(high), path[low] + 1, path[high] + 1, excess_field()
                    ));
                }
            }
        }
        // A forced release runs from the held note's onset to the attack that
        // needs its finger; show both measures when they differ.
        let releases = relaxed.iter().filter_map(|item| match *item {
            bem::Relaxed::Released { note, tick } => Some((notes[note].on, tick)),
            bem::Relaxed::Stretched { .. } => None,
        });
        let stretches = relaxed.iter().filter_map(|item| match *item {
            bem::Relaxed::Stretched { low, .. } => Some((notes[low].on, notes[low].on)),
            bem::Relaxed::Released { .. } => None,
        });
        eprintln!(
            "注意: {}は手の制約を満たす運指がないため、制約を緩めました（早めに離す音 {early}{}、開きの超過 {excess_total}{}{}）",
            ["右手", "左手"][hand],
            measures(events, releases, 10),
            excess_unit(),
            measures(events, stretches, 10)
        );
    }

    fn is_empty(&self) -> bool {
        self.released.is_empty() && self.stretched.is_empty()
    }

    fn fields(&self) -> String {
        format!(
            r#"{}"ticks_per_quarter":{},"released":[{}],"stretched":[{}]"#,
            span_model_field(),
            self.divisions,
            self.released.join(","),
            self.stretched.join(",")
        )
    }

    /// Call right after creating `output`: if the report cannot be written, the
    /// output is removed again, so neither file is left without the other.
    fn write(&self, file: &str, input: &str, output: &str) -> Result<()> {
        self.try_write(file, input, output).map_err(|e| {
            let kept = match fs::remove_file(output) {
                Ok(()) => String::new(),
                Err(e) => format!("; {output} was written and could not be removed: {e}"),
            };
            format!("--relaxation-report {file}: {e}{kept}")
        })
    }

    fn try_write(&self, file: &str, input: &str, output: &str) -> Result<()> {
        let json = format!(
            "{{\"schema\":\"relaxation-report-v1\",\"input\":\"{}\",\"output\":\"{}\",{}}}\n",
            report_file_fingerprint(input)?,
            report_file_fingerprint(output)?,
            self.fields()
        );
        write_new_atomic(file, json.as_bytes())
    }
}

#[cfg(test)]
fn generate_quiet(
    input: &str,
    left: bool,
    width: Option<usize>,
    model: Model,
) -> Result<(String, usize)> {
    generate(input, left, width, model, &mut Default::default())
}

fn generate(
    input: &str,
    left: bool,
    width: Option<usize>,
    model: Model,
    report: &mut RelaxationReport,
) -> Result<(String, usize)> {
    let doc = parse_xml(input)?;
    report.graces = grace_notice(&graces(&doc));
    if doc.descendants().any(|n| {
        n.has_tag_name("other-technical")
            && n.text().is_some_and(|t| t.trim().starts_with(HAND_PIN))
    }) {
        return Err("手の指定（bcno-apf:hand-pin）は --auto-hands でのみ使えます".into());
    }
    let mut clock = bem::Clock {
        override_bpm: if model.classic { Some(120.) } else { model.bpm },
        ..Default::default()
    };
    let mut hands = if model.two_parts {
        extract_two(&doc, &mut clock)?
    } else {
        extract(&doc, left, &mut clock, model.split)?
    };
    report.ties = unended_tie_notice(&unended_ties(&hands));
    if model.repair_staff_overlaps
        && !model.classic
        && !left
        && model.split.is_none()
        && !model.two_parts
    {
        repair_fixed_staff_overlaps(&mut hands);
    }
    // MusicXML without an explicit divisions element defaults to 1 quarter note/unit.
    clock.divisions = clock.divisions.max(1);
    report.divisions = clock.divisions;
    #[cfg(target_arch = "wasm32")]
    if report.playback.is_some() {
        report.playback_clock = Some(clock.clone());
    }
    if model.learned_repair_budget.is_some() {
        learned_repair::mode(model.hands.is_some(), !model.relaxed, width)?;
    }
    let mut repaired_fingers = None;
    if let Some(learned) = &model.hands {
        if doc.descendants().any(is_hand_mark) {
            return Err("existing BCNO hand metadata: use original score".into());
        }
        if let Some(budget) = model.learned_repair_budget {
            let (fingers, diagnostic) = reassign_with_repair(
                &mut hands,
                learned,
                model.history,
                &clock,
                model.weights.unwrap_or(bem::DEFAULT),
                budget,
            )?;
            repaired_fingers = Some(fingers);
            report.learned_repair = Some(diagnostic);
        } else {
            reassign(&mut hands, learned, &clock)?;
        }
    }
    let mut edits = Vec::new();
    let mut fingering_count = 0usize;
    let parts = [normalize_attacks(&hands[0])?, normalize_attacks(&hands[1])?];
    let joint_probs = match model.history {
        Some(h @ bem::history::Learned::Joint(_)) => Some(bem::joint_fixed_probabilities(
            h,
            [&parts[0].0, &parts[1].0],
            &clock,
        )?),
        _ => None,
    };
    for (hand, events) in hands.iter().enumerate() {
        let (notes, fixed, mapping) = &parts[hand];
        let path = if let Some(fingers) = &repaired_fingers {
            Some(learned_repair::normalized_path(notes.len(), mapping, &fingers[hand])?)
        } else if model.classic {
            super::search(notes, width, Some(fixed))
                .filter(|s| super::check(notes, &s.path, true) == Some(s.cost))
                .map(|s| s.path)
        } else if let Some(weights) = model.context_model {
            bem::context::solve_with(notes, fixed, &clock, width, weights, model.relaxed)
                .map(|plan| {
                    report.add(hand, notes, &plan.path, &plan.relaxed, events);
                    Some(plan.path)
                })
                .map_err(|e| {
                    located(
                        hand,
                        events,
                        e.tick(),
                        format!(
                            "hand={}: BEM-2: {e} (left-hand model pitches are reflected: MIDI=124-p)",
                            ["right", "left"][hand]
                        ),
                    )
                })?
        } else {
            let weights = model.weights.unwrap_or(bem::DEFAULT);
            match model.recovery {
                Some(recovery) => bem::solve_recovery_located(
                    notes,
                    fixed,
                    &clock,
                    width,
                    weights,
                    model.relaxed,
                    recovery,
                ),
                None if joint_probs.is_some() => bem::solve_joint_fixed(notes,fixed,&clock,width,weights,model.relaxed,&joint_probs.as_ref().unwrap()[hand]),
                None => bem::solve_history_located(
                    notes,
                    fixed,
                    &clock,
                    width,
                    weights,
                    model.relaxed,
                    model.history.map(|h| (h, &parts[1 - hand].0[..])),
                ),
            }
            .map(|s| {
                report.add(hand, notes, &s.path, &s.relaxed, events);
                Some(s.path)
            })
            .map_err(|e| {
                located(
                    hand,
                    events,
                    e.tick,
                    format!(
                        "hand={}: {e} (left-hand model pitches are reflected: MIDI=124-p)",
                        ["right", "left"][hand]
                    ),
                )
            })?
        }
        .ok_or_else(|| {
            // Only the classic search reports failure without a position.
            let at = classic_failure_place(events, notes, fixed, width);
            format!(
                "{}の運指が見つかりません{at}。音の重なり、指番号、探索幅を確認してください",
                ["右手", "左手"][hand]
            )
        })?;
        #[cfg(target_arch = "wasm32")]
        if let Some(playback) = &mut report.playback {
            for (index, (n, &finger)) in notes.iter().zip(&path).enumerate() {
                let mut n = *n;
                if let Some(&tick) = report.playback_releases.get(&(hand, index)) {
                    n.off = n.off.min(tick);
                }
                if hand == 1 {
                    n.p = 124 - n.p;
                }
                playback.push((n, hand, finger));
            }
        }
        let mark = match model.hands {
            Some(_) => hand_mark(hand),
            None => String::new(),
        };
        for (e, index) in events.iter().zip(mapping) {
            let f = path[*index];
            if let Some(pin) = e.fixed {
                if pin != f {
                    return Err("指定された指番号と一致しません".into());
                }
                if e.xml.descendants().any(|v| {
                    v.has_tag_name("fingering")
                        && v.parent().is_some_and(|a| a.has_tag_name("technical"))
                }) {
                    if e.moved {
                        edits.push(staff_edit(e.xml, input, hand + 1)?);
                    }
                    if !mark.is_empty() {
                        edits.push(technical_edit(e.xml, input, &mark)?);
                    }
                    continue;
                }
            }
            let fingering = format!("<fingering>{}</fingering>{mark}", f + 1);
            edits.push(technical_edit(e.xml, input, &fingering)?);
            fingering_count += 1;
            if e.moved {
                edits.push(staff_edit(e.xml, input, hand + 1)?);
            }
        }
    }
    if !model.classic {
        // The score itself always records broken limits, replacing older records.
        for node in doc.root().children().filter(|n| n.is_comment()) {
            if node.text().is_some_and(|t| t.starts_with(RELAXATION_MARK)) {
                edits.push((node.range().start, node.range().end, String::new()));
            }
        }
        if !report.is_empty() {
            let at = doc.root_element().range().start;
            let mark = format!("<!--{RELAXATION_MARK} {{{}}} -->", report.fields());
            edits.push((at, at, mark));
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
    Ok((output, fingering_count))
}

/// The score's own spelling of a note, such as `C#4` or `Bb2`.
fn spelled(note: Node) -> Option<String> {
    let p = child(note, "pitch")?;
    let step = field(p, "step").ok()?;
    let octave = field(p, "octave").ok()?;
    let alter = field(p, "alter")
        .ok()
        .map_or(Some(0), |a| a.parse::<i8>().ok())?;
    let sign = if alter < 0 { "b" } else { "#" };
    Some(format!(
        "{step}{}{octave}",
        sign.repeat(usize::from(alter.unsigned_abs()))
    ))
}

/// The measure holding the latest attack at or before `tick`, and that
/// attack's onset. Failures and forced releases happen at attacks.
fn measure_at<'a, 'b>(events: &[Event<'a, 'b>], tick: i32) -> Option<(Node<'a, 'b>, i32)> {
    let first = events
        .iter()
        .filter(|e| e.note.on <= tick)
        .max_by_key(|e| e.note.on)?;
    let measure = first.xml.ancestors().find(|n| n.has_tag_name("measure"))?;
    Some((measure, first.note.on))
}

/// How a measure is shown: its `number` attribute as printed, else its
/// position in the part. A number printed on several measures of the part
/// (repeats, restarts) also gets the position, so distinct measures differ.
fn measure_label(measure: Node) -> String {
    fn printed<'a>(m: Node<'a, '_>) -> Option<&'a str> {
        m.attribute("number")
            .map(str::trim)
            .filter(|n| !n.is_empty())
    }
    let position = measure
        .prev_siblings() // starts with the measure itself
        .filter(|n| n.has_tag_name("measure"))
        .count();
    let Some(number) = printed(measure) else {
        return position.to_string();
    };
    let repeated = measure.parent().is_some_and(|part| {
        part.children()
            .filter(|m| m.has_tag_name("measure") && printed(*m) == Some(number))
            .nth(1)
            .is_some()
    });
    if repeated {
        format!("{number}（{position}番目の小節）")
    } else {
        number.to_string()
    }
}

/// Notes of the score found for a notice: how many, in how many measures,
/// and the labels of the first few of those measures.
#[derive(Debug, Default, PartialEq)]
struct Found {
    notes: usize,
    measures: usize,
    // Labels of the first measures, in score order.
    shown: Vec<String>,
}

const SHOWN_GRACE_MEASURES: usize = 8;

impl Found {
    /// Counts `here` notes in `measure`, which must come after every measure
    /// counted so far.
    fn add(&mut self, measure: Node, here: usize) {
        if here > 0 {
            self.notes += here;
            self.measures += 1;
            if self.shown.len() < SHOWN_GRACE_MEASURES {
                self.shown.push(measure_label(measure));
            }
        }
    }

    /// "1, 3 ほか2小節": the shown measures, then how many more there are.
    fn measure_list(&self) -> String {
        let mut list = self.shown.join(", ");
        if self.measures > self.shown.len() {
            list.push_str(&format!(" ほか{}小節", self.measures - self.shown.len()));
        }
        list
    }
}

/// Grace notes of the score, which are left without fingering.
/// One pass over the measures; labels only for the first few.
fn graces(doc: &Document) -> Found {
    let mut found = Found::default();
    for measure in doc.descendants().filter(|m| m.has_tag_name("measure")) {
        let here = measure
            .children()
            .filter(|n| n.has_tag_name("note") && child(*n, "grace").is_some())
            .count();
        found.add(measure, here);
    }
    found
}

/// The note printed after a run on a score with grace notes.
fn grace_notice(graces: &Found) -> Option<String> {
    (graces.notes > 0).then(|| {
        format!(
            "注意: 装飾音{}個には指番号を付けていません（小節 {}）",
            graces.notes,
            graces.measure_list()
        )
    })
}

/// Ties that the score starts and never ends, by the measure of the note
/// that starts each one.
fn unended_ties(hands: &[Vec<Event<'_, '_>>]) -> Found {
    let mut starts: Vec<_> = hands
        .iter()
        .flatten()
        .filter_map(|e| e.unended_tie)
        .filter_map(|n| n.ancestors().find(|m| m.has_tag_name("measure")))
        .collect();
    starts.sort_by_key(|m| m.range().start);
    let mut found = Found::default();
    for run in starts.chunk_by(|a, b| a == b) {
        found.add(run[0], run.len());
    }
    found
}

/// The note printed after a run on a score with unended ties.
fn unended_tie_notice(ties: &Found) -> Option<String> {
    (ties.notes > 0).then(|| {
        format!(
            "注意: 終わりのないタイが{}個あったので、その音はタイなしで読みました（小節 {}）",
            ties.notes,
            ties.measure_list()
        )
    })
}

/// Measure and notes (low to high) of the attack at `tick`, for error messages.
fn place(events: &[Event<'_, '_>], tick: i32) -> Option<String> {
    place_in(&[events], tick)
}

/// Like `place`, over several hands: the attack is the latest onset at or
/// before `tick` in any of them, and its notes come from all of them.
fn place_in(lists: &[&[Event<'_, '_>]], tick: i32) -> Option<String> {
    let (measure, on) = lists
        .iter()
        .filter_map(|events| measure_at(events, tick))
        .max_by_key(|(_, on)| *on)?;
    let mut names: Vec<(i32, String)> = lists
        .iter()
        .flat_map(|events| events.iter())
        .filter(|e| e.note.on == on)
        .filter_map(|e| Some((pitch(e.xml).ok()?, spelled(e.xml)?)))
        .collect();
    names.sort();
    names.dedup();
    let names: Vec<String> = names.into_iter().map(|(_, name)| name).collect();
    let number = measure_label(measure);
    Some(if names.is_empty() {
        format!("小節 {number}")
    } else {
        format!("小節 {number} の {}", names.join(", "))
    })
}

/// Distinct later onsets of finger overlaps, in order: where each one begins.
fn overlap_ticks(overlaps: &[(i32, i32)]) -> Vec<i32> {
    let mut ticks: Vec<i32> = overlaps.iter().map(|&(_, later)| later).collect();
    ticks.sort_unstable();
    ticks.dedup();
    ticks
}

/// The note printed when the hands overlap by finger; `place` is empty for MIDI.
fn overlap_notice(count: usize, place: &str) -> Option<String> {
    (count > 0).then(|| {
        format!(
            "注意: 鍵の上下は正しいが、指で見ると左右の手が重なる組が{count}組あります{place}（JSON の finger_overlap_pairs）"
        )
    })
}

/// Puts the measure and notes in front of a joint (`--auto-hands`) failure.
fn joint_located(hands: &[Vec<Event<'_, '_>>], error: bem::SolveError) -> String {
    let detail = &error.message;
    let lists: Vec<&[Event]> = hands.iter().map(Vec::as_slice).collect();
    let Some(place) = error.tick.and_then(|tick| place_in(&lists, tick)) else {
        return detail.clone();
    };
    let hint = match (error.unsplittable, error.pinned) {
        (true, false) => "左右どちらにどう分けても、この打鍵は手の制約を満たせません。",
        (true, true) => {
            "手の指定（bcno-apf:hand-pin）を守る分け方では、この打鍵は手の制約を満たせません。"
        }
        _ => "",
    };
    format!("両手: {place} で止まりました。{hint}詳細: {detail}")
}

/// Each attack's onset and measure, sorted by onset, so that many lookups
/// (one per relaxed note) stay `O(log n)` each.
struct MeasureIndex<'a, 'b> {
    onsets: Vec<(i32, Node<'a, 'b>)>,
}

impl<'a, 'b> MeasureIndex<'a, 'b> {
    /// Over one or several hands, as `place_in` looks across them.
    fn of(lists: &[&[Event<'a, 'b>]]) -> Self {
        let mut onsets: Vec<(i32, Node<'a, 'b>)> = lists
            .iter()
            .flat_map(|events| events.iter())
            .filter_map(|e| {
                let measure = e.xml.ancestors().find(|n| n.has_tag_name("measure"))?;
                Some((e.note.on, measure))
            })
            .collect();
        // Stable: among equal onsets the last event wins, as in `measure_at`.
        onsets.sort_by_key(|(on, _)| *on);
        Self { onsets }
    }

    /// Same answer as `measure_at` on the indexed events.
    fn at(&self, tick: i32) -> Option<Node<'a, 'b>> {
        let end = self.onsets.partition_point(|(on, _)| *on <= tick);
        end.checked_sub(1).map(|i| self.onsets[i].1)
    }
}

/// Distinct measures (by XML node, in score order) of the given tick ranges,
/// each shown as `A` or `A→B` when a range crosses measures. At most `limit`.
fn measures(
    events: &[Event<'_, '_>],
    ranges: impl IntoIterator<Item = (i32, i32)>,
    limit: usize,
) -> String {
    measures_in(&[events], ranges, limit)
}

/// Like `measures`, over several hands.
fn measures_in(
    lists: &[&[Event<'_, '_>]],
    ranges: impl IntoIterator<Item = (i32, i32)>,
    limit: usize,
) -> String {
    let index = MeasureIndex::of(lists);
    let mut seen = std::collections::HashSet::new();
    let mut found = Vec::new();
    for (from, to) in ranges {
        if let (Some(a), Some(b)) = (index.at(from), index.at(to)) {
            let key = (a.range().start, b.range().start);
            if seen.insert(key) {
                found.push((key, a, b));
            }
        }
    }
    found.sort_by_key(|(key, _, _)| *key);
    let rest = found.len().saturating_sub(limit);
    let labels: Vec<String> = found
        .into_iter()
        .take(limit)
        .map(|(_, a, b)| {
            if a == b {
                measure_label(a)
            } else {
                format!("{}→{}", measure_label(a), measure_label(b))
            }
        })
        .collect();
    match rest {
        _ if labels.is_empty() => String::new(),
        0 => format!("：小節 {}", labels.join(", ")),
        _ => format!("：小節 {} ほか {rest} 箇所", labels.join(", ")),
    }
}

/// Puts the measure and notes of the attack at `tick` (where the solver
/// stopped) in front of its technical detail.
fn located(hand: usize, events: &[Event<'_, '_>], tick: Option<i32>, detail: String) -> String {
    match tick.and_then(|tick| place(events, tick)) {
        Some(place) => format!(
            "{}: {place} で止まりました。詳細: {detail}",
            ["右手", "左手"][hand]
        ),
        None => detail,
    }
}

/// Prefix notes the classic diagnostic may search in total, as a multiple
/// of the score length: at most about this many extra full searches.
const CLASSIC_DIAGNOSTIC_BUDGET: usize = 4;

/// Onsets between which the classic search first fails, found by bisecting
/// prefixes after the full search failed. Equal onsets pin the attack; a
/// wider range means the diagnostic budget ran out first. Exact search makes
/// failure monotone in the prefix; with a beam it is the first failing
/// prefix found, not a proof that the score is unplayable.
fn classic_failure_range(
    notes: &[Note],
    fixed: &[Option<usize>],
    width: Option<usize>,
) -> Option<(i32, i32)> {
    let budget = CLASSIC_DIAGNOSTIC_BUDGET.saturating_mul(notes.len());
    classic_failure_range_within(notes, fixed, width, budget)
}

fn classic_failure_range_within(
    notes: &[Note],
    fixed: &[Option<usize>],
    width: Option<usize>,
    mut budget: usize,
) -> Option<(i32, i32)> {
    let solves = |k: usize| {
        super::search(&notes[..k], width, Some(&fixed[..k]))
            .is_some_and(|s| super::check(&notes[..k], &s.path, true) == Some(s.cost))
    };
    // Invariant: prefix `low` solves (the empty prefix trivially), `high` fails.
    let (mut low, mut high) = (0, notes.len());
    while high - low > 1 {
        let mid = low + (high - low) / 2;
        let Some(left) = budget.checked_sub(mid) else {
            break;
        };
        budget = left;
        if solves(mid) {
            low = mid
        } else {
            high = mid
        }
    }
    (high > 0).then(|| (notes[low.min(high - 1)].on, notes[high - 1].on))
}

/// The classic failure's position for the error message, with the beam
/// caveat when a beam was used.
fn classic_failure_place(
    events: &[Event<'_, '_>],
    notes: &[Note],
    fixed: &[Option<usize>],
    width: Option<usize>,
) -> String {
    let Some((from, to)) = classic_failure_range(notes, fixed, width) else {
        return String::new();
    };
    let at = if from == to {
        place(events, to)
    } else {
        // The budget ran out first: give the measures that bound the attack.
        match (measure_at(events, from), measure_at(events, to)) {
            (Some((a, _)), Some((b, _))) if a == b => {
                Some(format!("小節 {} のどこか", measure_label(a)))
            }
            (Some((a, _)), Some((b, _))) => Some(format!(
                "小節 {}〜{} のどこか",
                measure_label(a),
                measure_label(b)
            )),
            _ => None,
        }
    };
    let Some(at) = at else {
        return String::new();
    };
    match width {
        None => format!("（{at} で解けなくなります）"),
        Some(w) => format!(
            "（探索幅 {w} では {at} で解けなくなります。幅を広げるか外すと解ける場合があります）"
        ),
    }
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
fn bpm(v: &str) -> Result<f64> {
    v.trim()
        .parse()
        .ok()
        .filter(|t| (1.0..=1000.).contains(t))
        .ok_or_else(|| "テンポは1〜1000 BPMで指定してください".into())
}
fn load_weights(file: &str) -> Result<bem::Features> {
    let text = fs::read_to_string(file).map_err(|e| e.to_string())?;
    let mut fields = text.split_whitespace();
    if fields.next() != Some("BEM-1-semitone-v2") {
        return Err("Expected BEM-1-semitone-v2 weights; retrain legacy weights".into());
    }
    let mut w = [0; 9];
    for v in &mut w {
        *v = fields
            .next()
            .and_then(|s| s.parse().ok())
            .filter(|x| (0..=1000).contains(x))
            .ok_or("重みは0〜1000の整数9個です")?
    }
    if fields.next().is_some() || w == [0; 9] {
        return Err("重みが不正です".into());
    }
    Ok(w)
}

fn read_model(file: &str, limit: usize) -> Result<Vec<u8>> {
    use std::io::Read;
    let input = fs::File::open(file).map_err(|e| format!("{file}: {e}"))?;
    // One allocation for the usual file; pipes and the like report no length.
    let size = input.metadata().map_or(0, |m| m.len());
    let mut bytes = Vec::with_capacity(size.min(limit as u64) as usize + 1);
    input
        .take(limit as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("{file}: {e}"))?;
    if bytes.len() > limit {
        return Err(format!("{file}: model exceeds {limit} bytes"));
    }
    Ok(bytes)
}

fn read_text_model(file: &str, limit: usize) -> Result<String> {
    String::from_utf8(read_model(file, limit)?).map_err(|e| format!("{file}: {e}"))
}

/// Write a text model with networks in the binary form.
fn pack_model(input: &str, output: &str) -> Result<()> {
    let text = read_text_model(input, bem::history::MAX_BYTES)?;
    let packed = bem::history::pack_model(&text)
        .ok_or_else(|| format!("{input}: テキスト形式のニューラルネットではありません"))?;
    write_new_atomic(output, &packed)?;
    println!("{} バイト → {} バイト: {output}", text.len(), packed.len());
    Ok(())
}

fn load_history(file: &str) -> Result<&'static bem::history::Learned> {
    let bytes = read_model(file, bem::history::MAX_BYTES)?;
    let model = bem::history::Learned::decode(&bytes)
        .ok_or_else(|| format!("{file}: invalid history model"))?;
    // One model per process, kept until exit.
    Ok(Box::leak(Box::new(model)))
}

fn load_hands(file: &str) -> Result<bem::hands::Hands> {
    let bytes = read_model(file, bem::history::MAX_BYTES)?;
    bem::hands::Hands::decode(&bytes).ok_or_else(|| format!("{file}: invalid hand model"))
}

// Bounds training time; memory is bounded by the largest single score.
const MAX_HISTORY_NOTES: usize = 10_000_000;

fn train_history(args: &[String]) -> Result<()> {
    let (output, inputs) = args.split_first().ok_or(HELP)?;
    let files = if inputs.first().map(String::as_str) == Some("--score-list") {
        if inputs.len() != 2 {
            return Err("--score-list requires exactly one file".into());
        }
        read_score_list(&inputs[1])?
    } else {
        inputs.to_vec()
    };
    if files.is_empty() || files.iter().any(|f| f.starts_with("--")) {
        return Err(HELP.into());
    }
    let mut counts = bem::history::Counts::default();
    let (mut total, mut labelled) = (0, 0);
    for file in &files {
        let input = mxl::read(file).map_err(|e| format!("{file}: {e}"))?;
        let doc = parse_xml(&input).map_err(|e| format!("{file}: {e}"))?;
        let hands = extract(&doc, false, &mut bem::Clock::default(), None)
            .map_err(|e| format!("{file}: {e}"))?;
        for events in &hands {
            let (notes, fingers, _) =
                normalize_attacks(events).map_err(|e| format!("{file}: {e}"))?;
            total += notes.len();
            labelled += fingers.iter().flatten().count();
            if total > MAX_HISTORY_NOTES {
                return Err(format!(
                    "train-history: more than {MAX_HISTORY_NOTES} notes"
                ));
            }
            counts
                .add(&notes, &fingers)
                .ok_or_else(|| format!("{file}: invalid fingering"))?;
        }
    }
    let model = counts
        .fit()
        .ok_or("train-history: no two consecutive notes have fingerings")?;
    write_new_atomic(output, model.encode().as_bytes())?;
    println!("教師譜 {} 件、指番号 {labelled} 個 → {output}", files.len());
    Ok(())
}

// One score path per line, relative to the list.
fn read_score_list(file: &str) -> Result<Vec<String>> {
    let list = std::path::Path::new(file);
    let base = list.parent().ok_or("invalid score list path")?;
    let text = fs::read_to_string(list).map_err(|e| e.to_string())?;
    let mut files = Vec::new();
    for line in text.lines() {
        if line.is_empty() || line.trim() != line {
            return Err("empty or padded score-list entry".into());
        }
        let path = base.join(line);
        files.push(path.to_str().ok_or("non-UTF8 score path")?.to_string());
    }
    if files.is_empty() {
        return Err("empty score list".into());
    }
    Ok(files)
}

fn load_context_model(file: &str) -> Result<bem::context::ContextWeights> {
    let text = read_text_model(file, bem::context::MODEL_MAX_BYTES)?;
    bem::context::decode_model(&text).map_err(|e| format!("{file}: {e}"))
}

fn train_crf(args: &[String]) -> Result<()> {
    let (output, inputs) = args.split_first().ok_or(HELP)?;
    let mut data = Vec::new();
    let (mut nodes, mut edges) = (bem::crf::MAX_NODES, bem::crf::MAX_EDGES);
    for group in inputs.split(|s| s == "--next") {
        let first = group.first().ok_or(HELP)?;
        let mut piece = None;
        let mut refs = std::collections::BTreeSet::new();
        for file in group {
            let input = mxl::read(file)?;
            let doc = parse_xml(&input)?;
            let mut clock = bem::Clock::default();
            let events = extract(&doc, false, &mut clock, None)?;
            let notes = events
                .each_ref()
                .map(|hand| hand.iter().map(|e| e.note).collect::<Vec<_>>());
            let pins = events
                .each_ref()
                .map(|hand| hand.iter().map(|e| e.fixed).collect());
            if let Some((ns, c)) = &piece {
                if *ns != notes || *c != clock {
                    return Err(format!("{file}: notes or tempo differ from {first}"));
                }
            } else {
                piece = Some((notes, clock));
            }
            refs.insert(pins);
        }
        let (notes, clock) = piece.ok_or(HELP)?;
        for (ref_index, pins) in refs.iter().enumerate() {
            let single = std::collections::BTreeSet::from([pins.clone()]);
            match bem::crf::Example::new_limited(
                &notes,
                &clock,
                single,
                bem::crf::MAX_NODES,
                bem::crf::MAX_EDGES,
            ) {
                Ok(_) => eprintln!("CRF_REFERENCE {} ref {}: feasible", first, ref_index + 1),
                Err(e) => eprintln!("CRF_REFERENCE {} ref {}: {}", first, ref_index + 1, e),
            }
        }
        let example = bem::crf::Example::new_limited(&notes, &clock, refs, nodes, edges)
            .map_err(|e| format!("{first}: {e}"))?;
        let (n, e) = example.size();
        nodes -= n;
        edges -= e;
        data.push(example);
    }
    let weights = bem::crf::train(&data)?;
    let values = weights.map(|v| v.to_string()).join(" ");
    let mut file = fs::File::create_new(output).map_err(|e| e.to_string())?;
    writeln!(file, "BEM-1-semitone-v2 {values}").map_err(|e| e.to_string())
}

fn publish_with_cleanup(
    temporary: &std::path::Path,
    path: &std::path::Path,
    output: &str,
    cleanup: impl FnOnce(&std::path::Path) -> std::io::Result<()>,
) -> Result<()> {
    // Publication commits when the hard link succeeds: the final path now
    // references the complete, synced file. Removing the temporary name is
    // best effort and must not turn a successful publication into an error.
    if let Err(error) = fs::hard_link(temporary, path) {
        let _ = cleanup(temporary);
        return Err(error.to_string());
    }
    if let Err(error) = cleanup(temporary) {
        eprintln!(
            "warning: published {output}, but could not remove temporary file {}: {error}",
            temporary.display()
        );
    }
    Ok(())
}

fn write_new_atomic(output: &str, bytes: &[u8]) -> Result<()> {
    use std::ffi::OsString;
    use std::path::Path;
    let path = Path::new(output);
    let name = path.file_name().ok_or("出力先が不正です")?;
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|e| e.to_string())?
        .as_nanos();
    let mut attempt = 0u32;
    let (temporary, mut file) = loop {
        let mut temporary_name = OsString::from(".");
        temporary_name.push(name);
        temporary_name.push(format!(".{}.{}.{}.tmp", std::process::id(), stamp, attempt));
        let temporary = parent.join(temporary_name);
        match fs::File::create_new(&temporary) {
            Ok(file) => break (temporary, file),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && attempt < 100 => {
                attempt += 1;
            }
            Err(e) => return Err(e.to_string()),
        }
    };
    let written = (|| -> std::io::Result<()> {
        file.write_all(bytes)?;
        file.sync_all()
    })();
    drop(file);
    if let Err(e) = written {
        let _ = fs::remove_file(&temporary);
        return Err(e.to_string());
    }
    publish_with_cleanup(&temporary, path, output, |path| fs::remove_file(path))
}

fn partial_context_xml(input: &str) -> Result<String> {
    let doc = parse_xml(input)?;
    // Restrict the export to untied notes until tie-chain mapping is verified.
    if doc
        .descendants()
        .any(|n| n.has_tag_name("tie") || n.has_tag_name("tied"))
    {
        return Err("partial export does not support ties".into());
    }
    let mut clock = bem::Clock::default();
    let events = extract(&doc, false, &mut clock, None)?;
    clock.divisions = clock.divisions.max(1);
    let mut notes = [vec![], vec![]];
    let mut pins = [vec![], vec![]];
    let mut edits = Vec::new();
    for hand in 0..2 {
        let (ns, mut ps, mapping) = normalize_attacks(&events[hand])?;
        let (_, path) = bem::context::minimum_label_release_witness(&ns, &ps, &clock, 1_000_000)
            .map_err(|e| format!("partial export hand {}: {e}", hand + 1))?;
        for (e, &i) in events[hand].iter().zip(&mapping) {
            if ps[i].is_some_and(|f| f != path[i]) {
                for mark in e.xml.descendants().filter(|v| {
                    v.has_tag_name("fingering")
                        && v.parent().is_some_and(|a| a.has_tag_name("technical"))
                }) {
                    edits.push(mark.range());
                }
            }
        }
        for (p, f) in ps.iter_mut().zip(path) {
            if p.is_some_and(|v| v != f) {
                *p = None;
            }
        }
        notes[hand] = ns;
        pins[hand] = ps;
    }
    edits.sort_by_key(|r| r.start);
    edits.dedup();
    if edits.windows(2).any(|w| w[0].end > w[1].start) {
        return Err("overlapping release edits".into());
    }
    let mut output = input.to_owned();
    for r in edits.into_iter().rev() {
        output.replace_range(r, "");
    }
    let doc = parse_xml(&output)?;
    let mut new_clock = bem::Clock::default();
    let events = extract(&doc, false, &mut new_clock, None)?;
    new_clock.divisions = new_clock.divisions.max(1);
    if clock != new_clock {
        return Err("partial export changed tempo".into());
    }
    for hand in 0..2 {
        let (ns, ps, _) = normalize_attacks(&events[hand])?;
        if ns != notes[hand] || ps != pins[hand] {
            return Err("partial export changed notes or retained labels".into());
        }
    }
    bem::context::check_score(&bem::context::TrainingScore {
        notes,
        clock,
        references: vec![pins],
    })?;
    Ok(output)
}

fn read_context_scores(inputs: &[String]) -> Result<Vec<bem::context::TrainingScore>> {
    let mut data = Vec::new();
    for group in inputs.split(|s| s == "--next") {
        let first = group.first().ok_or(HELP)?;
        let mut piece: Option<([Vec<Note>; 2], bem::Clock)> = None;
        let mut refs = Vec::new();
        for file in group {
            let input = mxl::read(file)?;
            let doc = parse_xml(&input)?;
            let mut clock = bem::Clock::default();
            let events = extract(&doc, false, &mut clock, None)?;
            clock.divisions = clock.divisions.max(1);
            let mut notes = [vec![], vec![]];
            let mut pins = [vec![], vec![]];
            for hand in 0..2 {
                let (ns, ps, _) =
                    normalize_attacks(&events[hand]).map_err(|e| format!("{file}: {e}"))?;
                notes[hand] = ns;
                pins[hand] = ps;
            }
            if let Some((piece_notes, piece_clock)) = &piece {
                if *piece_notes != notes || *piece_clock != clock {
                    return Err(format!("{file}: notes or tempo differ from {first}"));
                }
            } else {
                piece = Some((notes, clock));
            }
            refs.push(pins);
        }
        let (notes, clock) = piece.ok_or(HELP)?;
        data.push(bem::context::TrainingScore {
            notes,
            clock,
            references: refs,
        });
    }
    Ok(data)
}

fn train_context(args: &[String]) -> Result<()> {
    let (output, inputs) = args.split_first().ok_or(HELP)?;
    if inputs.is_empty() {
        return Err(HELP.into());
    }
    let mut budget = None;
    let mut iterations = None;
    let mut inputs = inputs;
    while let Some(option) = inputs.first().map(String::as_str) {
        let slot = match option {
            "--budget" => &mut budget,
            "--iterations" => &mut iterations,
            _ => break,
        };
        if slot.is_some() {
            return Err(format!("duplicate {option}"));
        }
        let value = inputs
            .get(1)
            .ok_or_else(|| format!("{option} requires a positive integer"))?;
        *slot = Some(
            value
                .parse::<usize>()
                .ok()
                .filter(|v| *v > 0)
                .ok_or_else(|| format!("{option} requires a positive integer"))?,
        );
        inputs = &inputs[2..];
    }
    let budget = budget.unwrap_or(bem::context::DEFAULT_TRAINING_BUDGET);
    let iterations = iterations.unwrap_or(bem::context::DEFAULT_TRAINING_ITERATIONS);
    if inputs.is_empty()
        || inputs
            .iter()
            .any(|v| v == "--budget" || v == "--iterations")
    {
        return Err("missing scores or misplaced training option".into());
    }
    // One independent score per line; avoid OS command-line length limits.
    let expanded;
    let inputs = if inputs.first().map(String::as_str) == Some("--score-list") {
        if inputs.len() != 2 {
            return Err("--score-list requires exactly one file".into());
        }
        let mut files = Vec::new();
        for file in read_score_list(&inputs[1])? {
            if !files.is_empty() {
                files.push("--next".to_string());
            }
            files.push(file);
        }
        expanded = files;
        expanded.as_slice()
    } else {
        inputs
    };
    let data = read_context_scores(inputs)?;
    let outcome = bem::context::train_with_limits(&data, budget, iterations)
        .map_err(|e| format!("train-context: {e}"))?;
    let model =
        bem::context::encode_model(outcome.weights).map_err(|e| format!("train-context: {e}"))?;
    write_new_atomic(output, model.as_bytes())?;
    let rows = outcome
        .weights
        .iter()
        .map(|row| {
            format!(
                "[{}]",
                row.iter().map(i64::to_string).collect::<Vec<_>>().join(",")
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    eprintln!(
        "CONTEXT {{\"model_version\":\"{}\",\"binary\":\"bcno-apf\",\"binary_version\":\"{}\",\"binary_commit\":\"{}\",\"data_id\":\"{}\",\"scores\":{},\"training_budget\":{},\"iteration_limit\":{},\"initial_objective\":{},\"final_objective\":{},\"quantized_objective\":{},\"updates\":{},\"stop\":\"{}\",\"projected_residual\":{},\"resources\":{{\"transitions\":{},\"states\":{},\"peak_states\":{}}},\"quantized_resources\":{{\"transitions\":{},\"states\":{},\"peak_states\":{}}},\"weights\":[{}]}}",
        bem::context::MODEL_FORMAT,
        env!("CARGO_PKG_VERSION"),
        env!("BCNO_GIT_COMMIT"),
        outcome.data_id,
        outcome.scores,
        budget,
        iterations,
        outcome.initial_objective,
        outcome.final_objective,
        outcome.quantized_objective,
        outcome.updates,
        outcome.stop.as_str(),
        outcome.projected_residual,
        outcome.resources.transitions,
        outcome.resources.states,
        outcome.resources.peak_states,
        outcome.quantized_resources.transitions,
        outcome.quantized_resources.states,
        outcome.quantized_resources.peak_states,
        rows
    );
    Ok(())
}

// Projected structured perceptron. Gold paths must satisfy the same hard constraints.
fn train(args: &[String]) -> Result<()> {
    if args.len() < 2 {
        return Err(HELP.into());
    }
    let mut data = Vec::new();
    for file in &args[1..] {
        let input = mxl::read(file)?;
        let doc = parse_xml(&input)?;
        let mut clock = bem::Clock::default();
        let hands = extract(&doc, false, &mut clock, None)?;
        let mut samples = vec![];
        for events in hands.iter().filter(|e| !e.is_empty()) {
            let ns: Vec<_> = events.iter().map(|e| e.note).collect();
            let pins: Vec<_> = events.iter().map(|e| e.fixed).collect();
            if pins.iter().any(Option::is_none) {
                return Err(format!("{file}: 学習には全音の指番号が必要です"));
            }
            let gold = bem::solve(&ns, &pins, &clock, None, bem::DEFAULT)
                .ok_or_else(|| format!("{file}: 教師運指が可動域制約に違反しています"))?;
            samples.push((ns, gold.features));
        }
        data.push((clock, samples));
    }
    let mut weights = bem::DEFAULT.map(|v| v * 10);
    let mut updates = 0;
    for _ in 0..5 {
        for (clock, samples) in &data {
            for (ns, gold) in samples {
                let pred = bem::solve(ns, &vec![None; ns.len()], clock, None, weights)
                    .ok_or("学習時の探索に失敗しました")?;
                if pred.features != *gold {
                    let before = weights;
                    for i in 0..9 {
                        weights[i] = (weights[i] + (pred.features[i] - gold[i]).clamp(-10, 10))
                            .clamp(0, 1000);
                    }
                    if weights == [0; 9] {
                        weights = before
                    }
                    if weights != before {
                        updates += 1
                    }
                }
            }
        }
    }
    let values = weights.map(|v| v.to_string()).join(" ");
    let mut file = fs::File::create_new(&args[0]).map_err(|e| e.to_string())?;
    writeln!(file, "BEM-1-semitone-v2 {values}").map_err(|e| e.to_string())?;
    println!("教師譜 {} 件、重み更新 {updates} 回", data.len());
    Ok(())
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
    fn learned_repair_keeps_existing_score_and_marks_for_strict_baseline() {
        // This is the exact existing tie/second-voice fixture. Its ordinary
        // all-right strict assignment is feasible (unlike SCORE).
        let xml = tied_voice_fixture();
        let hm = || learned_repair::test_model();
        // Preserve the original negative observation: this existing fixture
        // cannot be solved with the ordinary all-right strict assignment.
        assert!(generate_quiet(
            SCORE,
            false,
            None,
            Model {
                hands: Some(hm()),
                relaxed: false,
                ..Default::default()
            }
        )
        .is_err());
        assert!(generate_quiet(
            SCORE,
            false,
            None,
            Model {
                hands: Some(hm()),
                learned_repair_budget: Some(1),
                relaxed: false,
                ..Default::default()
            }
        )
        .is_err());
        let original = generate_quiet(
            &xml,
            false,
            None,
            Model {
                hands: Some(hm()),
                relaxed: false,
                ..Default::default()
            },
        )
        .unwrap();
        let mut report = RelaxationReport::default();
        let repaired = generate(
            &xml,
            false,
            None,
            Model {
                hands: Some(hm()),
                learned_repair_budget: Some(1_000_000),
                relaxed: false,
                ..Default::default()
            },
            &mut report,
        )
        .unwrap();
        assert_eq!(original, repaired);
        assert!(report
            .learned_repair
            .unwrap()
            .line()
            .contains(r#""status":"preserved""#));
        assert!(report.is_empty());
        assert!(generate_quiet(
            &xml,
            false,
            None,
            Model {
                hands: Some(hm()),
                learned_repair_budget: Some(1),
                relaxed: false,
                ..Default::default()
            }
        )
        .is_err());
        assert!(
            generate_quiet(
                &repaired.0,
                false,
                None,
                Model {
                    hands: Some(hm()),
                    learned_repair_budget: Some(1_000_000),
                    relaxed: false,
                    ..Default::default()
                }
            )
            .is_err(),
            "existing learned hand markers must not be silently reused"
        );
    }
    #[test]
    fn learned_repair_changes_only_metadata_on_existing_tie_fixture() {
        // Reuse the existing fixture unchanged except fixed fingering metadata:
        // the held first attack and later attack are pinned to the same finger.
        let metadata = "<notations><technical><fingering>1</fingering></technical></notations>";
        let mut xml = tied_voice_fixture();
        let start = xml.find(r#"<tie type="start"/>"#).unwrap() + r#"<tie type="start"/>"#.len();
        xml.insert_str(start, metadata);
        let end = xml.rfind("</note>").unwrap();
        xml.insert_str(end, metadata);
        let hm = || learned_repair::test_model();
        assert!(generate_quiet(
            &xml,
            false,
            None,
            Model {
                hands: Some(hm()),
                relaxed: false,
                ..Default::default()
            }
        )
        .is_err());
        let mut report = RelaxationReport::default();
        let (out, count) = generate(
            &xml,
            false,
            None,
            Model {
                hands: Some(hm()),
                learned_repair_budget: Some(1_000_000),
                relaxed: false,
                ..Default::default()
            },
            &mut report,
        )
        .unwrap();
        assert_eq!(count, 0); // both original finger pins are retained
        assert!(report
            .learned_repair
            .unwrap()
            .line()
            .contains(r#""status":"repaired_optimal""#));
        assert!(report.is_empty());
        assert_eq!(marks(&out), "11");
        assert_eq!(out.matches("bcno-apf:hand=left").count(), 1);
        assert_eq!(out.matches("bcno-apf:hand=right").count(), 1);
        // Only hand markers may differ because both fingers were already set.
        assert_eq!(
            out.replace(&hand_mark(0), "").replace(&hand_mark(1), ""),
            xml
        );
        let exact = report.learned_repair.unwrap().used_transitions();
        let exact_result = generate_quiet(
            &xml,
            false,
            None,
            Model {
                hands: Some(hm()),
                learned_repair_budget: Some(exact),
                relaxed: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(exact_result, (out, count));
        assert!(generate_quiet(
            &xml,
            false,
            None,
            Model {
                hands: Some(hm()),
                learned_repair_budget: Some(exact - 1),
                relaxed: false,
                ..Default::default()
            }
        )
        .is_err());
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
    fn grace(step: &str, extra: &str) -> String {
        format!("<note><grace/>{extra}<pitch><step>{step}</step><octave>4</octave></pitch></note>")
    }
    #[test]
    fn grace_notes_are_skipped_and_reported() {
        // A grace chord before C4, and a single grace between E4 and a chord.
        let xml = simple(
            &(grace("D", "")
                + &grace("F", "<chord/>")
                + &note("C", "")
                + &note("E", "")
                + &grace("A", "")
                + &note("G", "")
                + &note("B", "<chord/>")),
        );
        let (out, count) = annotate(&xml, false, None).unwrap();
        // Only the notes with a duration get a fingering; the graces stay as written.
        assert_eq!(count, 4);
        assert_eq!(marks(&out).len(), 4);
        let doc = parse_xml(&out).unwrap();
        let graces_out: Vec<_> = doc
            .descendants()
            .filter(|n| n.has_tag_name("note") && child(*n, "grace").is_some())
            .collect();
        assert_eq!(graces_out.len(), 3);
        assert!(graces_out
            .iter()
            .all(|n| !n.descendants().any(|d| d.has_tag_name("fingering"))));
        // The notes keep their times: graces take none.
        let hands = extract(&doc, false, &mut bem::Clock::default(), None).unwrap();
        let ons: Vec<_> = hands[0].iter().map(|e| (e.note.p, e.note.on)).collect();
        assert_eq!(ons, [(60, 0), (64, 1), (67, 2), (71, 2)]);
        let found = graces(&doc);
        assert_eq!(
            (found.notes, found.measures, found.shown),
            (3, 1, vec!["1".to_string()])
        );
        assert_eq!(
            grace_notice(&graces(&parse_xml(&xml).unwrap())).as_deref(),
            Some("注意: 装飾音3個には指番号を付けていません（小節 1）")
        );
        assert_eq!(
            grace_notice(&graces(&parse_xml(&simple(&note("C", ""))).unwrap())),
            None
        );
    }
    #[test]
    fn grace_fingerings_stay_and_bind_nothing() {
        let fingered = "<notations><technical><fingering>2</fingering></technical></notations>";
        let xml = simple(&(grace("D", fingered) + &note("C", "")));
        let (out, count) = annotate(&xml, false, None).unwrap();
        assert_eq!(count, 1);
        let doc = parse_xml(&out).unwrap();
        let fingers = |grace: bool| -> Vec<String> {
            doc.descendants()
                .filter(|n| n.has_tag_name("note") && child(*n, "grace").is_some() == grace)
                .flat_map(|n| n.descendants().filter(|d| d.has_tag_name("fingering")))
                .map(|d| d.text().unwrap().to_string())
                .collect()
        };
        // The grace keeps its printed 2 alone; the C4 gets one finger of its own.
        assert_eq!(fingers(true), ["2"]);
        assert_eq!(fingers(false).len(), 1);
        let hands = extract(&doc, false, &mut bem::Clock::default(), None).unwrap();
        assert_eq!(hands[0].len(), 1);
        assert_eq!(hands[0][0].note.p, 60);
    }
    #[test]
    fn grace_tied_to_its_main_note_is_an_error() {
        let xml =
            simple(&(grace("C", "<tie type=\"start\"/>") + &note("C", "<tie type=\"stop\"/>")));
        assert_eq!(
            annotate(&xml, false, None).unwrap_err(),
            "小節 1 の C4: タイの開始音がありません"
        );
    }
    #[test]
    fn grace_notice_names_at_most_eight_measures() {
        // Measures 3 and 4 share a printed number, so their labels differ.
        let bar = |n: usize| {
            let number = if n == 4 { 3 } else { n };
            format!(
                r#"<measure number="{number}"><note><grace/><pitch><step>D</step><octave>4</octave></pitch></note><note><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration></note></measure>"#
            )
        };
        let xml = format!(
            "<score-partwise><part>{}</part></score-partwise>",
            (1..=10).map(bar).collect::<String>()
        );
        let found = graces(&parse_xml(&xml).unwrap());
        assert_eq!((found.notes, found.measures), (10, 10));
        assert_eq!(
            grace_notice(&found).as_deref(),
            Some("注意: 装飾音10個には指番号を付けていません（小節 1, 2, 3（3番目の小節）, 3（4番目の小節）, 5, 6, 7, 8 ほか2小節）")
        );
    }
    #[test]
    fn explicit_pitch_split() {
        let xml = simple(
            &(note("C", "").replace("<octave>4", "<octave>1")
                + &note("D", "<chord/>").replace("<octave>4", "<octave>5")),
        );
        assert!(annotate(&xml, false, None).is_err());
        let model = Model {
            split: Some(60),
            ..Default::default()
        };
        let (out, count) = generate_quiet(&xml, false, None, model).unwrap();
        assert_eq!(count, 2);
        let doc = parse_xml(&out).unwrap();
        let hands = extract(&doc, false, &mut bem::Clock::default(), Some(60)).unwrap();
        assert_eq!(hands[0][0].note.p, 74);
        assert_eq!(hands[1][0].note.p, 100);
        assert!(hands.iter().all(|h| h.len() == 1 && h[0].fixed.is_some()));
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
    fn tied_voice_fixture() -> String {
        simple(
            &(note("C", r#"<tie type="start"/>"#)
                + "</measure><measure>"
                + &note("C", r#"<tie type="stop"/>"#)
                + "<backup><duration>1</duration></backup>"
                + &note("E", "")),
        )
    }
    #[test]
    fn paired_clock_conflict_does_not_change_legacy_single_part() {
        // Use existing tie/voice fixture unchanged; add only tempo metadata.
        let xml = tied_voice_fixture().replacen(
            "<measure>",
            r#"<measure><direction><sound tempo="120"/></direction><direction><sound tempo="90"/></direction>"#,
            1,
        );
        let doc = parse_xml(&xml).unwrap();
        let mut old = bem::Clock::default();
        extract(&doc, false, &mut old, None).unwrap();
        assert_eq!(old.changes.get(&0), Some(&90.));
        let mut strict = bem::Clock::default();
        assert_eq!(
            extract_score_with_clock_policy(&doc, false, &mut strict, None, None, true)
                .err()
                .as_deref(),
            Some("conflicting tempos within part")
        );
    }

    #[test]
    fn tie_across_bar_and_second_voice() {
        let xml = tied_voice_fixture();
        let (out, count) = annotate(&xml, false, None).unwrap();
        assert_eq!(count, 2);
        assert_eq!(marks(&out), "13");
        assert!(annotate(&xml.replace("<step>E", "<step>C"), false, None).is_err());
    }
    #[test]
    fn rejects_namespaced_elements_before_editing() {
        for xml in [
            simple(&note(
                "C",
                r#"<notations><m:technical xmlns:m="urn:test"/></notations>"#,
            )),
            simple(&note("C", "")).replacen(
                "<score-partwise",
                r#"<score-partwise xmlns="urn:test""#,
                1,
            ),
        ] {
            assert!(annotate(&xml, false, None)
                .unwrap_err()
                .contains("名前空間"));
        }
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
        let notes: Vec<_> = doc
            .descendants()
            .filter(|v| v.has_tag_name("note"))
            .collect();
        assert_eq!(notes.len(), 4);
        for note in notes {
            let notations: Vec<_> = note
                .children()
                .filter(|v| v.has_tag_name("notations"))
                .collect();
            assert_eq!(notations.len(), 1);
            let technical: Vec<_> = notations[0]
                .children()
                .filter(|v| v.has_tag_name("technical"))
                .collect();
            assert_eq!(technical.len(), 1);
            assert_eq!(
                technical[0]
                    .children()
                    .filter(|v| v.has_tag_name("fingering"))
                    .count(),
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
            simple(&note("C", r#"<tie type="stop"/>"#)),
        ] {
            assert!(annotate(&xml, false, None).is_err());
        }
        // A tie that never ends is read as untied, not refused.
        let unended = simple(&note("C", r#"<tie type="start"/>"#));
        assert_eq!(annotate(&unended, false, None).unwrap().1, 1);
    }
    #[test]
    fn order_independent_chord() {
        let root = note("C", "");
        let third = note("E", "").replace("<note>", "<note><chord/>");
        let fifth = note("G", "").replace("<note>", "<note><chord/>");
        for (chord, expected) in [
            (format!("{root}{third}{fifth}"), "135"),
            (format!("{root}{fifth}{third}"), "153"),
        ] {
            let (xml, _) = annotate(&simple(&chord), false, Some(1)).unwrap();
            assert_eq!(marks(&xml), expected);
        }
    }

    #[test]
    fn context_model_atomic_publication() {
        let dir = std::env::temp_dir().join(format!(
            "bcno-atomic-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&dir).unwrap();
        let output = dir.join("model.bem2");
        let output_text = output.to_str().unwrap();
        write_new_atomic(output_text, b"first").unwrap();
        assert_eq!(fs::read(&output).unwrap(), b"first");
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
        assert!(write_new_atomic(output_text, b"second").is_err());
        assert_eq!(fs::read(&output).unwrap(), b"first");
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
        let missing = dir.join("missing").join("model.bem2");
        assert!(write_new_atomic(missing.to_str().unwrap(), b"x").is_err());
        assert!(!dir.join("missing").exists());
        let target_dir = dir.join("target");
        fs::create_dir(&target_dir).unwrap();
        assert!(write_new_atomic(target_dir.to_str().unwrap(), b"x").is_err());
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 2);
        let temporary = dir.join("leftover.tmp");
        let published = dir.join("published.bem2");
        fs::write(&temporary, b"published").unwrap();
        publish_with_cleanup(&temporary, &published, published.to_str().unwrap(), |_| {
            Err(std::io::Error::other("cleanup failed"))
        })
        .unwrap();
        assert_eq!(fs::read(&published).unwrap(), b"published");
        assert!(temporary.exists());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn context_model_matches_bem1_for_constant_weights() {
        let model = Model {
            context_model: Some([bem::DEFAULT; 4]),
            ..Default::default()
        };
        assert_eq!(
            generate_quiet(SCORE, false, None, model).unwrap(),
            annotate(SCORE, false, None).unwrap()
        );
        let model = Model {
            context_model: Some([bem::DEFAULT; 4]),
            ..Default::default()
        };
        assert_eq!(
            generate_quiet(SCORE, false, Some(8), model).unwrap(),
            annotate(SCORE, false, Some(8)).unwrap()
        );
        let xml = simple(&(note("C", "") + &note("D", "")));
        let model = Model {
            context_model: Some([bem::DEFAULT; 4]),
            ..Default::default()
        };
        assert_eq!(
            generate_quiet(&xml, true, None, model).unwrap(),
            annotate(&xml, true, None).unwrap()
        );
    }

    #[test]
    fn rapid_repetition_and_override() {
        let xml = simple(&format!(
            r#"<attributes><divisions>4</divisions></attributes><direction><sound tempo="120"/></direction>{}"#,
            note("C", "").repeat(4)
        ));
        let fast = marks(&annotate(&xml, false, None).unwrap().0);
        assert!(fast.as_bytes().windows(2).all(|w| w[0] != w[1]));
        for m in [
            Model {
                classic: true,
                ..Default::default()
            },
            Model {
                bpm: Some(60.),
                ..Default::default()
            },
        ] {
            assert_eq!(
                marks(&generate_quiet(&xml, false, None, m).unwrap().0),
                "1111"
            );
        }
    }
}

/// A key struck again while the other attack on it still sounds. One key
/// cannot be held by both hands, so the joint search stops here unless
/// `--allow-reattack` releases the earlier attack.
fn overlapping_key(n: Note) -> bem::SolveError {
    const NAMES: [&str; 12] = [
        "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
    ];
    let name = format!(
        "{}{}",
        NAMES[n.p.rem_euclid(12) as usize],
        n.p.div_euclid(12) - 1
    );
    bem::SolveError {
        message: format!(
            "同じ鍵 {name}（MIDI {}、tick {}）を、前の音が鳴っている間にもう一度弾いています。鍵を押さえたまま弾き直すことはできません。--allow-reattack を付けると、前の音をこの時刻で離して弾き直します",
            n.p, n.on
        ),
        tick: Some(n.on),
        ..bem::SolveError::default()
    }
}

// Physical attacks for opt-in joint hand assignment. Mapping follows input order.
// Reattack shortening is explicit; original notation is never edited here.
fn normalize_joint(
    notes: &[Note],
    pins: &[Option<usize>],
    reattack: bool,
) -> std::result::Result<Normalized, bem::SolveError> {
    if notes.len() != pins.len()
        || notes
            .iter()
            .any(|n| n.on < 0 || n.off <= n.on || !(21..=108).contains(&n.p))
        || pins.iter().flatten().any(|&f| f >= 5)
    {
        return Err("invalid joint attacks".into());
    }
    let mut ids: Vec<_> = (0..notes.len()).collect();
    ids.sort_by_key(|&i| (notes[i].p, notes[i].on, notes[i].off, i));
    let mut merged: Vec<Note> = vec![];
    let mut fixed: Vec<Option<usize>> = vec![];
    let mut mapping = vec![0; notes.len()];
    for i in ids {
        let n = notes[i];
        if let Some(last) = merged.last_mut().filter(|v| v.p == n.p && v.on == n.on) {
            let f = fixed.last_mut().unwrap();
            if f.is_some() && pins[i].is_some() && *f != pins[i] {
                return Err("conflicting joint fingering pins".into());
            }
            *f = f.or(pins[i]);
            last.off = last.off.max(n.off);
        } else {
            if let Some(last) = merged.last_mut().filter(|v| v.p == n.p && v.off > n.on) {
                if !reattack {
                    return Err(overlapping_key(n));
                }
                last.off = n.on;
            }
            merged.push(n);
            fixed.push(pins[i]);
        }
        mapping[i] = merged.len() - 1;
    }
    Ok((merged, fixed, mapping))
}
#[test]
fn release_legato_releases_each_hand_at_its_next_attack() {
    let note = |p, on, off| Note { p, on, off };
    // Right hand: 64 is held 30 ticks into 65; 65 ends where the left hand's 50
    // starts, as a written hold would, and is kept. Left hand: 48 is held into
    // 50, past the right hand's 64 and 65, and is released at 50.
    let mut notes = vec![
        note(48, 0, 500),
        note(50, 480, 960),
        note(64, 0, 270),
        note(65, 240, 480),
        note(67, 480, 720),
    ];
    let path = [(1, 4), (1, 3), (0, 0), (0, 1), (0, 2)];
    let releases = release_legato(&mut notes, &path);
    let text: Vec<_> = releases.iter().map(LegatoRelease::json).collect();
    assert_eq!(
        text,
        [
            r#"{"pitch":64,"onset_tick":0,"previous_end_tick":270,"release_tick":240}"#,
            r#"{"pitch":48,"onset_tick":0,"previous_end_tick":500,"release_tick":480}"#,
        ]
    );
    let ends: Vec<_> = notes.iter().map(|n| n.off).collect();
    assert_eq!(ends, [480, 960, 240, 480, 720]);
    assert!(legato_releases_hold(&notes, &path, &releases));
    // A note that --release-on-block let go earlier still holds; a later end does not.
    let mut earlier = notes.clone();
    earlier[2].off = 200;
    assert!(legato_releases_hold(&earlier, &path, &releases));
    earlier[2].off = 250;
    assert!(!legato_releases_hold(&earlier, &path, &releases));
    // The same releases do not hold once 65 moves to the left hand.
    let moved = [(1, 4), (1, 3), (0, 0), (1, 2), (0, 2)];
    assert!(!legato_releases_hold(&notes, &moved, &releases));
    // Nothing is held past the hand's next attack any more.
    assert!(release_legato(&mut notes, &path).is_empty());
}

#[test]
fn release_legato_handles_the_longest_input() {
    // 4096 notes, the joint search's limit, each held into the next of its hand.
    let mut notes = vec![];
    let mut path = vec![];
    for i in 0..4096 {
        let hand = i % 2;
        let on = (i / 2) as i32 * 240;
        notes.push(Note {
            p: if hand == 0 { 72 } else { 48 } + (i / 2 % 5) as i32,
            on,
            off: on + 300,
        });
        path.push((hand, i / 2 % 5));
    }
    let releases = release_legato(&mut notes, &path);
    assert_eq!(releases.len(), 4094);
    assert!(legato_releases_hold(&notes, &path, &releases));
}

#[cfg(test)]
fn fake_search(path: &[(usize, usize)]) -> JointSearch {
    JointSearch {
        joint_cache: None,
        paths: vec![(0, path.to_vec())],
        width: 16,
        attempts: vec![16],
        diverse_beam: None,
        compared: None,
        releases: vec![],
        blocked: None,
    }
}

#[test]
fn legato_rounds_settle_reassign_pin_and_fail() {
    let note = |p, on, off| Note { p, on, off };
    let notes = vec![
        note(48, 0, 500),
        note(50, 480, 960),
        note(64, 0, 270),
        note(65, 240, 480),
        note(67, 480, 720),
    ];
    let a = [(1, 4), (1, 3), (0, 0), (0, 1), (0, 2)];
    // 65 in the left hand: 48 is then released at 65, and 64 is kept.
    let b = [(1, 4), (1, 3), (0, 0), (1, 1), (0, 2)];
    let pairs = |o: &LegatoOutcome| -> Vec<(usize, i32)> {
        o.releases.iter().map(|r| (r.note, r.release)).collect()
    };

    // The second search keeps the hands: one search, its releases stand.
    let o = legato_rounds(&notes, &a, |_, pins| {
        assert!(pins.is_none());
        Ok(fake_search(&a))
    });
    assert_eq!((o.searches, o.pinned, o.failed.is_none()), (1, false, true));
    assert_eq!(pairs(&o), [(2, 240), (0, 480)]);
    let (released, _) = o.solved.unwrap();
    assert_eq!(released[0].off, 480);
    assert_eq!(released[2].off, 240);

    // The hands keep changing: after two searches the third pins them.
    let mut calls = 0;
    let o = legato_rounds(&notes, &a, |_, pins| {
        calls += 1;
        match calls {
            1 => {
                assert!(pins.is_none());
                Ok(fake_search(&b))
            }
            2 => {
                assert!(pins.is_none());
                Ok(fake_search(&a))
            }
            _ => {
                let want: Vec<_> = a.iter().map(|&(h, _)| Some(h)).collect();
                assert_eq!(pins, Some(&want[..]));
                Ok(fake_search(&a))
            }
        }
    });
    assert_eq!((o.searches, o.pinned), (3, true));
    assert_eq!(pairs(&o), [(2, 240), (0, 480)]);
    assert!(o.solved.is_some());

    // The new hands need no release: the first search stands.
    let short = vec![note(60, 0, 300), note(62, 240, 480), note(40, 0, 240)];
    let first = [(0, 0), (0, 1), (1, 4)];
    let apart = [(0, 0), (1, 1), (1, 4)];
    let o = legato_rounds(&short, &first, |_, _| Ok(fake_search(&apart)));
    assert_eq!(o.searches, 1);
    assert!(o.solved.is_none() && o.releases.is_empty() && o.failed.is_none());

    // A failed search keeps the first one and says why.
    let o = legato_rounds(&notes, &a, |_, _| {
        Err(bem::SolveError {
            message: "stopped".into(),
            ..Default::default()
        })
    });
    assert_eq!(o.failed.as_deref(), Some("stopped"));
    assert!(o.solved.is_none() && o.releases.is_empty());

    // A search that lets a released note go earlier still, as --release-on-block
    // does at a blocked attack: the note ends before its release, which holds.
    let o = legato_rounds(&notes, &a, |released, _| {
        released[2].off = 200;
        Ok(fake_search(&a))
    });
    let (released, again) = o.solved.unwrap();
    let release = &o.releases[0];
    assert_eq!(
        (release.note, release.release, released[2].off),
        (2, 240, 200)
    );
    assert!(legato_releases_hold(
        &released,
        &again.paths[0].1,
        &o.releases
    ));

    // Nothing held past a hand's next attack: no search at all.
    let o = legato_rounds(&short, &apart, |_, _| unreachable!());
    assert_eq!(o.searches, 0);
}

// Two hands: a right-hand five-note line played legato, each note held 60 ticks
// into the next, over left-hand half notes as written.
#[cfg(test)]
fn legato_two_hands() -> Vec<Note> {
    let mut notes: Vec<Note> = [
        60, 62, 64, 65, 67, 65, 64, 62, 60, 62, 64, 65, 67, 65, 64, 62,
    ]
    .iter()
    .enumerate()
    .map(|(i, &p)| Note {
        p,
        on: i as i32 * 240,
        off: i as i32 * 240 + 300,
    })
    .collect();
    notes.extend((0..4).map(|i| Note {
        p: [48, 43, 45, 41][i],
        on: i as i32 * 960,
        off: i as i32 * 960 + 960,
    }));
    notes
}

#[cfg(test)]
fn legato_plan(notes: &[Note], model: &Model) -> JointPlan {
    let clock = bem::Clock {
        divisions: 480,
        ..Default::default()
    };
    solve_joint(
        notes,
        &vec![None; notes.len()],
        &[],
        &clock,
        model,
        16,
        false,
        20,
        true,
    )
    .map_err(|e| e.message)
    .unwrap()
}

#[test]
fn release_legato_reports_releases_that_hold_for_the_selected_hands() {
    let counts = {
        let line: Vec<Note> = [60, 62, 64, 65, 67, 65, 64, 62, 60]
            .iter()
            .enumerate()
            .map(|(i, &p)| Note {
                p,
                on: i as i32,
                off: i as i32 + 1,
            })
            .collect();
        let mut counts = bem::history::Counts::default();
        counts
            .add(&line, &[0, 1, 2, 3, 4, 3, 2, 1, 0].map(Some))
            .unwrap();
        counts
    };
    let learned: &'static bem::history::Learned = Box::leak(Box::new(
        bem::history::Learned::History(counts.fit().unwrap()),
    ));
    // A short synthetic score played 77 ticks legato, where the second search
    // moves notes to the other hand.
    let moved: Vec<Note> = [
        (74, 0, 557),
        (53, 0, 1037),
        (60, 0, 1037),
        (62, 0, 1037),
        (67, 480, 797),
        (77, 720, 1037),
        (65, 960, 1277),
        (57, 960, 1440),
        (74, 1200, 1517),
        (67, 1440, 1997),
        (57, 1440, 2957),
        (71, 1920, 2477),
        (79, 2400, 2957),
    ]
    .iter()
    .map(|&(p, on, off)| Note { p, on, off })
    .collect();
    for (notes, moves) in [(legato_two_hands(), false), (moved, true)] {
        for history in [None, Some(learned)] {
            let plain = legato_plan(
                &notes,
                &Model {
                    history,
                    ..Model::default()
                },
            );
            let released = legato_plan(
                &notes,
                &Model {
                    history,
                    release_legato: true,
                    ..Model::default()
                },
            );
            let hands = |plan: &JointPlan| plan.path.iter().map(|&(h, _)| h).collect::<Vec<_>>();
            let fields = &released.fields;
            if moves && history.is_none() {
                assert_ne!(hands(&plain), hands(&released));
                assert!(
                    fields.contains(r#""legato_searches":2,"legato_hands_pinned":false"#),
                    "{fields}"
                );
            }
            assert!(
                fields.contains(r#""legato_retry_failed":false"#),
                "{fields}"
            );
            // The releases are those that the selected hands give.
            let again = release_legato(&mut plain.physical.clone(), &released.path);
            assert!(legato_releases_hold(
                &released.physical,
                &released.path,
                &again
            ));
            let count = fields.matches(r#""release_tick""#).count();
            assert_eq!(count, again.len(), "{fields}");
            assert!(count > 0, "{fields}");
            // Each reported release is at the next attack of the note's own hand.
            for r in &again {
                assert_eq!(released.physical[r.note].off, r.release);
                assert_eq!(
                    next_in_hand(&released.physical, &released.path, r.note),
                    Some(r.release)
                );
                assert!(fields.contains(&r.json()), "{fields}");
            }
        }
    }
}

#[test]
fn joint_normalization_contract() {
    let notes = [
        Note {
            p: 62,
            on: 3,
            off: 5,
        },
        Note {
            p: 62,
            on: 0,
            off: 4,
        },
        Note {
            p: 62,
            on: 0,
            off: 6,
        },
        Note {
            p: 65,
            on: 0,
            off: 4,
        },
    ];
    let pins = [None, Some(1), None, None];
    assert!(normalize_joint(&notes, &pins, false).is_err());
    let (n, f, m) = normalize_joint(&notes, &pins, true).unwrap();
    assert_eq!(m, vec![1, 0, 0, 2]);
    assert_eq!(f, vec![Some(1), None, None]);
    assert_eq!(n[0].off, 3);
    assert_eq!(n[1].off, 5);
    assert_eq!(n[2].off, 4);
    assert!(normalize_joint(&notes, &[None, Some(1), Some(2), None], true).is_err());
    assert_eq!(notes[2].off, 6);
}

#[cfg(test)]
fn joint_json(input: &str, model: Model, width: usize, reattack: bool) -> Result<String> {
    joint_output(input, model, width, reattack, false, 0, false)
}
/// Plays one chord, `group` in order, as a roll from its onset: `step` ticks
/// apart when the roll fits in `room`; otherwise neighbours share a tick,
/// spread over the room (returns true). Every note but the last is let go at
/// the next later onset of the roll. Shared by notated rolls and MIDI chords
/// that no split of the hands can play at once.
fn stagger(notes: &mut [Note], group: &[usize], step: i32, room: i32) -> Result<bool> {
    let on = notes[group[0]].on;
    let last = (group.len() as i64 - 1) * step as i64;
    // The onset of each note, as a tick after the chord: evenly
    // spaced by `step` when the roll fits in its shortest note;
    // otherwise neighbours share a tick, spread over the room.
    // Both kinds stay below `room`, which fits in an i32.
    let squeezed = last >= room as i64;
    let offsets: Vec<i32> = if !squeezed {
        (0..group.len()).map(|pos| step * pos as i32).collect()
    } else {
        (0..group.len())
            .map(|pos| (pos as i64 * room as i64 / group.len() as i64) as i32)
            .collect()
    };
    // The next later onset after each note, found in one pass
    // from the end: every note but the last is let go there.
    let mut next = vec![None; offsets.len()];
    for pos in (0..offsets.len().saturating_sub(1)).rev() {
        next[pos] = if offsets[pos + 1] > offsets[pos] {
            Some(offsets[pos + 1])
        } else {
            next[pos + 1]
        };
    }
    for (pos, &i) in group.iter().enumerate() {
        notes[i].on = on.checked_add(offsets[pos]).ok_or("曲が長すぎます")?;
        if let Some(next) = next[pos] {
            notes[i].off = notes[i].off.min(on + next);
        }
    }
    Ok(squeezed)
}
// A notated roll is one MusicXML chord. Only its physical realization is
// staggered. Scope the mark to its chord, not other voices at the same tick.
fn roll_chords(
    nodes: &[Node],
    notes: &mut [Note],
    divisions: i32,
    report: &mut ScoreRepairs,
) -> Result<()> {
    let mut ids: Vec<_> = (0..nodes.len()).collect();
    ids.sort_by_key(|&i| nodes[i].range().start);
    let mut start = 0;
    while start < ids.len() {
        let mut end = start + 1;
        while end < ids.len()
            && child(nodes[ids[end]], "chord").is_some()
            && notes[ids[start]].on == notes[ids[end]].on
        {
            end += 1;
        }
        let group = &mut ids[start..end];
        if group.len() > 1 {
            if let Some(mark) = group
                .iter()
                .flat_map(|&i| nodes[i].descendants())
                .find(|m| m.has_tag_name("arpeggiate"))
            {
                group.sort_by_key(|&i| notes[i].p);
                if mark.attribute("direction") == Some("down") {
                    group.reverse();
                }
                let on = notes[group[0]].on;
                // Ticks from the chord to the end of its shortest note.
                let room = group.iter().map(|&i| notes[i].off - on).min().unwrap_or(1);
                if stagger(notes, group, (divisions / 24).max(1), room)? {
                    report.squeezed.push(on);
                }
                report.rolls.push(on);
            }
        }
        start = end;
    }
    Ok(())
}

fn joint_output(
    input: &str,
    model: Model,
    width: usize,
    reattack: bool,
    xml_output: bool,
    cross_weight: i64,
    adaptive: bool,
) -> Result<String> {
    let doc = parse_xml(input)?;
    let mut clock = bem::Clock {
        override_bpm: model.bpm,
        ..Default::default()
    };
    let mut repairs = ScoreRepairs::default();
    let hands = if model.two_parts {
        extract_two(&doc, &mut clock)?
    } else {
        extract_score(
            &doc,
            false,
            &mut clock,
            None,
            model.repair_score.then_some(&mut repairs),
        )?
    };
    let ties = unended_ties(&hands);
    let mut notes = vec![];
    let mut pins = vec![];
    let mut hand_pins = vec![];
    let mut offsets = vec![];
    let mut nodes = vec![];
    for (h, events) in hands.iter().enumerate() {
        for e in events {
            let mut n = e.note;
            if h == 1 {
                n.p = 124 - n.p;
            }
            notes.push(n);
            pins.push(e.fixed);
            hand_pins.push(hand_pin(e.xml)?);
            offsets.push(e.xml.range().start);
            nodes.push(e.xml);
        }
    }
    check_hand_pin_marks(&doc, &nodes)?;
    if hand_pins.iter().all(Option::is_none) {
        // No pins: keep the search's unpinned path.
        hand_pins.clear();
    } else {
        // Check same-key pins at the notated onsets, before a repair can
        // stagger a chord's onsets.
        let (merged, _, map) = normalize_joint(&notes, &pins, true).map_err(|e| e.message)?;
        physical_hand_pins(&hand_pins, &map, merged.len()).map_err(|e| e.message)?;
    }
    let mut played = None;
    if model.repair_score {
        let mut adjusted = notes.clone();
        roll_chords(&nodes, &mut adjusted, clock.divisions, &mut repairs)?;
        played = Some(adjusted);
    }
    let JointPlan {
        physical,
        map,
        path,
        mut fields,
        details,
        overlaps,
    } = solve_joint(
        played.as_deref().unwrap_or(&notes),
        &pins,
        &hand_pins,
        &clock,
        &model,
        width,
        reattack,
        cross_weight,
        adaptive,
    )
    .map_err(|e| joint_located(&hands, e))?;
    let mut counts = format!(
        r#""split_ties":{},"rolled_chords":{}"#,
        repairs.gaps.len(),
        repairs.rolls.len()
    );
    if !repairs.squeezed.is_empty() {
        counts.push_str(&format!(r#","squeezed_rolls":{}"#, repairs.squeezed.len()));
    }
    if model.repair_score {
        let gaps = repairs
            .gaps
            .iter()
            .map(|&(off, on)| format!("[{off},{on}]"))
            .collect::<Vec<_>>()
            .join(",");
        fields.push_str(&format!(
            r#","score_repairs":{{{counts},"tie_gaps":[{gaps}],"roll_ticks":{:?}}}"#,
            repairs.rolls
        ));
        eprintln!("score repairs: {counts}");
    }
    let skipped = graces(&doc);
    if skipped.notes > 0 {
        fields.push_str(&format!(r#","grace_notes_skipped":{}"#, skipped.notes));
    }
    if ties.notes > 0 {
        fields.push_str(&format!(r#","unended_ties":{}"#, ties.notes));
    }
    let place = if overlaps.is_empty() {
        String::new()
    } else {
        let lists: Vec<&[Event]> = hands.iter().map(Vec::as_slice).collect();
        measures_in(
            &lists,
            overlap_ticks(&overlaps).into_iter().map(|t| (t, t)),
            8,
        )
    };
    for notice in [
        grace_notice(&skipped),
        unended_tie_notice(&ties),
        overlap_notice(overlaps.len(), &place),
    ]
    .into_iter()
    .flatten()
    {
        eprintln!("{notice}");
    }
    if xml_output {
        let mut edits = vec![];
        if !repairs.remove.is_empty() || !repairs.rolls.is_empty() {
            let pos = doc.root_element().range().start;
            edits.push((
                pos,
                pos,
                format!("<!-- bcno-apf-score-repairs {counts} -->"),
            ));
            edits.extend(
                repairs
                    .remove
                    .into_iter()
                    .map(|r| (r.start, r.end, String::new())),
            );
        }
        for (i, &j) in map.iter().enumerate() {
            let (h, f) = path[j];
            let node = nodes[i];
            if node.descendants().any(is_hand_mark) {
                return Err("existing BCNO hand metadata: use original score".into());
            }
            let has_finger = node.descendants().any(|v| {
                v.has_tag_name("fingering")
                    && v.parent().is_some_and(|a| a.has_tag_name("technical"))
            });
            let finger = if has_finger {
                String::new()
            } else {
                format!("<fingering>{}</fingering>", f + 1)
            };
            let content = finger + &hand_mark(h);
            edits.push(technical_edit(node, input, &content)?);
        }
        edits.sort_unstable_by_key(|e| e.0);
        let mut out = String::new();
        let mut last = 0;
        for (start, end, replacement) in edits {
            if start < last || end < start {
                return Err("overlapping XML edits".into());
            }
            out.push_str(&input[last..start]);
            out.push_str(&replacement);
            last = end;
        }
        out.push_str(&input[last..]);
        parse_xml(&out)?;
        #[cfg(target_arch = "wasm32")]
        if model.browser_playback {
            return Ok(playback_envelope(
                &out,
                &clock,
                physical
                    .iter()
                    .copied()
                    .zip(path.iter().copied())
                    .map(|(n, (h, f))| (n, h, f)),
            ));
        }
        return Ok(out);
    }
    let mut rows = vec![];
    for (i, &j) in map.iter().enumerate() {
        let (h, f) = path[j];
        let n = notes[i];
        let mut extra = candidate_field(&details, j);
        if model.repair_score {
            extra.push_str(&format!(r#","physical_onset_tick":{}"#, physical[j].on));
        }
        rows.push((offsets[i],format!(r#"{{"xml_byte_offset":{},"pitch":{},"onset_tick":{},"end_tick":{},"physical_end_tick":{},"hand":"{}","finger":{}{}}}"#,offsets[i],n.p,n.on,n.off,physical[j].off,["right","left"][h],f+1,extra)));
    }
    rows.sort_by_key(|r| r.0);
    let rows = rows.into_iter().map(|r| r.1).collect::<Vec<_>>().join(",");
    Ok(format!(r#"{{{fields},"notes":[{rows}]}}"#))
}

struct JointPlan {
    physical: Vec<Note>,
    map: Vec<usize>,
    path: Vec<(usize, usize)>,
    fields: String,
    details: CandidateDetails,
    // Onsets (earlier, later attack) of left and right notes whose hands overlap
    // by finger though their keys are in order (#313).
    overlaps: Vec<(i32, i32)>,
}

#[derive(Default)]
struct CandidateDetails {
    primary: Vec<Vec<i8>>,
    alternatives: Vec<Vec<i8>>,
}

fn candidate_field(details: &CandidateDetails, j: usize) -> String {
    if details.primary.is_empty() {
        return String::new();
    }
    let fingers: Vec<_> = details.primary.iter().map(|path| path[j]).collect();
    let mut fields = format!(r#","candidate_fingers":{fingers:?}"#);
    if !details.alternatives.is_empty() {
        let alt: Vec<_> = details.alternatives.iter().map(|path| path[j]).collect();
        fields.push_str(&format!(r#","alternative_fingers":{alt:?}"#));
    }
    fields
}

/// Hand pins of the merged physical attacks: a merged attack takes the pin of
/// any of its source notes, and sources pinned to different hands conflict.
fn physical_hand_pins(
    hands: &[Option<usize>],
    map: &[usize],
    len: usize,
) -> std::result::Result<Vec<Option<usize>>, bem::SolveError> {
    let mut pins = vec![None; if hands.is_empty() { 0 } else { len }];
    for (&hand, &j) in hands.iter().zip(map) {
        let Some(hand) = hand else { continue };
        match pins[j] {
            Some(old) if old != hand => {
                return Err(
                    "同じ時刻の同じ鍵に、左右別々の手が指定されています（bcno-apf:hand-pin）"
                        .into(),
                );
            }
            _ => pins[j] = Some(hand),
        }
    }
    Ok(pins)
}

// Held notes let go where they blocked an attack, and the widths tried to do so.
struct Blocked {
    releases: Vec<String>,
    beams: Vec<usize>,
}

// Result of one joint search: its candidates, the width that solved it, and how it got there.
struct JointSearch {
    joint_cache: Option<bem::joint::JointCache>,
    paths: Vec<bem::joint::Candidate>,
    width: usize,
    attempts: Vec<usize>,
    diverse_beam: Option<usize>,
    // --adaptive-beam: the wider beam searched again after a solve, and whether
    // it was cheaper (and used), not cheaper, or stopped (#313).
    compared: Option<(usize, &'static str)>,
    releases: Vec<String>,
    // Held notes let go where they blocked an attack, when every search had
    // stopped and the search that may let them go solved it.
    blocked: Option<Blocked>,
}

#[allow(clippy::too_many_arguments)]
fn search_joint(
    physical: &mut [Note],
    fixed: &[Option<usize>],
    hand_pins: &[Option<usize>],
    clock: &bem::Clock,
    model: &Model,
    width: usize,
    cross_weight: i64,
    adaptive: bool,
) -> std::result::Result<JointSearch, bem::SolveError> {
    let mut releases = Vec::new();
    let mut cached_notes = Vec::new();
    let mut joint_cache = None;
    let mut guided = |notes: &[Note], limits: bem::joint::JointLimits| {
        if cached_notes.as_slice() != notes {
            joint_cache = model
                .history
                .map(|h| bem::joint::joint_cache(h, notes, clock))
                .transpose()
                .map_err(|_| bem::joint::Failure::Invalid)?
                .flatten();
            cached_notes = notes.to_vec();
        }
        let costs = joint_cache
            .as_ref()
            .map(|c| c.search_costs())
            .unwrap_or_default();
        bem::joint::joint_candidates_guided(
            notes,
            fixed,
            hand_pins,
            clock,
            model.weights.unwrap_or(bem::DEFAULT),
            cross_weight,
            limits,
            &costs,
        )
    };
    // A beam that runs out once more keeps one state per set of held keys.
    // --release-on-block retries by releasing the held notes instead.
    let widths = if model.release_on_block {
        vec![(width, false), (width, false)]
    } else if adaptive {
        vec![
            (16, false),
            (32, false),
            (64, false),
            (128, false),
            (16, true),
        ]
    } else {
        vec![(width, false), (width, true)]
    };
    let last = widths.len() - 1;
    let mut attempts = vec![];
    let mut diverse_beam = None;
    let mut result = None;
    // Opt-in heuristic: skip wider beams after a resource stop.
    // Wider beams may still succeed; this is not a monotonicity guarantee.
    let mut limited: Option<(usize, bem::joint::Failure)> = None;
    let mut stopped: Vec<String> = Vec::new();
    for (step, (w, diverse)) in widths.into_iter().enumerate() {
        if limited.is_some() && !diverse {
            continue;
        }
        if diverse {
            diverse_beam = Some(w);
        } else {
            attempts.push(w);
        }
        let limits = bem::joint::JointLimits {
            width: w,
            // The adaptive retry with kept holdings gets a fixed width's budget.
            budget: model.joint_budget.unwrap_or(if adaptive && !diverse {
                model.browser_adaptive_budget.unwrap_or(5_000_000)
            } else if model.release_on_block {
                10_000_000
            } else {
                20_000_000
            }),
            candidates: model.hand_candidates.unwrap_or(1),
            diverse,
        };
        match guided(physical, limits) {
            Ok(paths) => {
                result = Some((paths, w));
                break;
            }
            Err(e @ bem::joint::Failure::BeamExhausted { tick, .. })
                if model.release_on_block && attempts.len() == 1 =>
            {
                // Only retry a blocked attack, never a resource or validation failure.
                for n in physical.iter_mut() {
                    if n.on < tick && tick < n.off {
                        releases.push(format!(r#"{{"pitch":{},"onset_tick":{},"previous_end_tick":{},"release_tick":{tick}}}"#,n.p,n.on,n.off));
                        n.off = tick;
                    }
                }
                if releases.is_empty() {
                    return Err(bem::SolveError {
                        message: format!("joint search: {e:?}; attempted beams {attempts:?}"),
                        tick: e.tick(),
                        ..bem::SolveError::default()
                    });
                }
            }
            Err(bem::joint::Failure::BeamExhausted { .. })
                if !model.release_on_block && step < last =>
            {
                continue
            }
            Err(
                e @ (bem::joint::Failure::TransitionLimit { .. }
                | bem::joint::Failure::StateLimit { .. }
                | bem::joint::Failure::TraceLimit { .. }),
            ) if adaptive && model.adaptive_refine && !diverse && step < last => {
                limited = Some((w, e));
                continue;
            }
            // Relaxed, a resource stop at one width goes on to the next width
            // and the retry that keeps each way to hold the keys, as a beam
            // that runs out does, instead of ending the search (#362). No
            // width is skipped.
            Err(
                e @ (bem::joint::Failure::TransitionLimit { .. }
                | bem::joint::Failure::StateLimit { .. }
                | bem::joint::Failure::TraceLimit { .. }),
            ) if adaptive && model.relaxed && !diverse && step < last => {
                stopped.push(format!("{w} at {e:?}"));
                continue;
            }
            Err(e) => {
                let mut diverse = diverse_beam.map_or(String::new(), |w| {
                    format!(", then {w} keeping each way to hold the keys")
                });
                if let Some((w, limit)) = &limited {
                    diverse = format!(" ({w} stopped at {limit:?}){diverse}");
                }
                if !stopped.is_empty() {
                    diverse = format!(" (stopped: {}){diverse}", stopped.join(", "));
                }
                if !(matches!(e, bem::joint::Failure::BeamExhausted { .. })
                    && model.release_blocked)
                {
                    return Err(bem::SolveError {
                        message: format!(
                            "joint search: {e:?}; attempted beams {attempts:?}{diverse}"
                        ),
                        tick: e.tick(),
                        ..bem::SolveError::default()
                    });
                }
                let mut tried = vec![];
                match search_releasing(
                    physical,
                    fixed,
                    hand_pins,
                    clock,
                    model,
                    width,
                    cross_weight,
                    adaptive,
                    &mut tried,
                ) {
                    Ok((paths, w, blocked)) => {
                        // The width that kept each way to hold the keys did not solve it.
                        return Ok(JointSearch {
                            joint_cache: None,
                            paths,
                            width: w,
                            attempts,
                            diverse_beam: None,
                            compared: None,
                            releases,
                            blocked: Some(Blocked {
                                releases: blocked,
                                beams: tried,
                            }),
                        });
                    }
                    // The search that lets go of held notes stopped too: report where.
                    Err(last) => {
                        return Err(bem::SolveError {
                            message: format!(
                                "joint search: {e:?}; attempted beams {attempts:?}{diverse}, then {tried:?} letting go of held notes that block: {last:?}"
                            ),
                            tick: last.tick().or(e.tick()),
                            ..bem::SolveError::default()
                        });
                    }
                }
            }
        }
    }
    let (mut paths, mut width) = result.ok_or("joint search exhausted")?;
    // --adaptive-beam stops at the first beam that solves, which can keep a
    // costlier path than a wider beam finds (#313): search once more at the
    // widest beam and keep the cheaper of the two.
    let mut compared = None;
    if adaptive && model.adaptive_refine && diverse_beam.is_none() && width < ADAPTIVE_COMPARE_BEAM
    {
        let limits = bem::joint::JointLimits {
            width: ADAPTIVE_COMPARE_BEAM,
            budget: model.joint_budget.unwrap_or(20_000_000),
            candidates: model.hand_candidates.unwrap_or(1),
            diverse: false,
        };
        let outcome = match guided(physical, limits) {
            Ok(wider) if wider[0].0 < paths[0].0 => {
                paths = wider;
                width = ADAPTIVE_COMPARE_BEAM;
                "cheaper"
            }
            Ok(_) => "not_cheaper",
            Err(_) => "stopped",
        };
        compared = Some((ADAPTIVE_COMPARE_BEAM, outcome));
    }
    Ok(JointSearch {
        joint_cache,
        paths,
        width,
        attempts,
        diverse_beam,
        compared,
        releases,
        blocked: None,
    })
}

// The beam that --adaptive-beam searches again with after a narrower one solved.
const ADAPTIVE_COMPARE_BEAM: usize = 128;

// Widths of the search that lets go of held notes: 16 and then 64 for the
// adaptive search, a fixed width only itself.
fn releasing_widths(width: usize, adaptive: bool) -> Vec<usize> {
    if adaptive {
        vec![16, 64]
    } else {
        vec![width]
    }
}

// The last resort of a MIDI joint search that every width left blocked: let go of
// a held note where it blocks an attack of its hand, at a penalty for each, with
// the fixed width's budget at each width. Only BeamExhausted moves on to the next
// width; any other stop is returned at once. `tried` gets each width begun. On
// success, the released notes end at those attacks in `physical`.
#[allow(clippy::too_many_arguments)]
fn search_releasing(
    physical: &mut [Note],
    fixed: &[Option<usize>],
    hand_pins: &[Option<usize>],
    clock: &bem::Clock,
    model: &Model,
    width: usize,
    cross_weight: i64,
    adaptive: bool,
    tried: &mut Vec<usize>,
) -> std::result::Result<(Vec<bem::joint::Candidate>, usize, Vec<String>), bem::joint::Failure> {
    let mut last = bem::joint::Failure::Invalid;
    for w in releasing_widths(width, adaptive) {
        tried.push(w);
        let limits = bem::joint::JointLimits {
            width: w,
            budget: model.joint_budget.unwrap_or(20_000_000),
            candidates: model.hand_candidates.unwrap_or(1),
            diverse: false,
        };
        match bem::joint::joint_candidates_releasing(
            physical,
            fixed,
            hand_pins,
            clock,
            model.weights.unwrap_or(bem::DEFAULT),
            cross_weight,
            limits,
        ) {
            Ok((paths, found)) => {
                let mut text = vec![];
                for (i, at) in found {
                    let n = &mut physical[i];
                    text.push(format!(
                        r#"{{"pitch":{},"onset_tick":{},"previous_end_tick":{},"release_tick":{at}}}"#,
                        n.p, n.on, n.off
                    ));
                    n.off = at;
                }
                return Ok((paths, w, text));
            }
            // Only a blocked beam is worth a wider one; a resource or
            // validation stop ends the search, as every other retry does.
            Err(e @ bem::joint::Failure::BeamExhausted { .. }) => last = e,
            Err(e) => return Err(e),
        }
    }
    Err(last)
}

// Searches with --release-legato that may move notes to the other hand after the
// first; one more, with the hands pinned, follows if they do not settle.
const LEGATO_ROUNDS: usize = 2;

// A note released at the next attack of its hand: its index among the physical
// notes, and its end before.
struct LegatoRelease {
    note: usize,
    pitch: i32,
    onset: i32,
    end: i32,
    release: i32,
}
impl LegatoRelease {
    fn json(&self) -> String {
        format!(
            r#"{{"pitch":{},"onset_tick":{},"previous_end_tick":{},"release_tick":{}}}"#,
            self.pitch, self.onset, self.end, self.release
        )
    }
}

// Onsets of each hand's attacks under `path`, in order, without repeats.
fn hand_onsets(physical: &[Note], path: &[(usize, usize)]) -> [Vec<i32>; 2] {
    let mut onsets = [vec![], vec![]];
    for (n, &(h, _)) in physical.iter().zip(path) {
        onsets[h].push(n.on);
    }
    for list in &mut onsets {
        list.sort_unstable();
        list.dedup();
    }
    onsets
}

// The first of `onsets` after `on`, if any.
fn next_after(onsets: &[i32], on: i32) -> Option<i32> {
    onsets.get(onsets.partition_point(|&t| t <= on)).copied()
}

// Onset of the next attack after `note` in its hand under `path`, if any.
#[cfg(test)]
fn next_in_hand(physical: &[Note], path: &[(usize, usize)], note: usize) -> Option<i32> {
    next_after(
        &hand_onsets(physical, path)[path[note].0],
        physical[note].on,
    )
}

// A performed note is often still held when the same hand plays its next note
// (legato). Held keys block fingerings that pass a finger under or over them, so
// with --release-legato a note that one hand still holds at that hand's next
// attack is released there. A note that ends exactly where some note starts is
// kept: that is how written holds look in MIDI made from a score. `path` gives
// the hand of each physical note.
fn release_legato(physical: &mut [Note], path: &[(usize, usize)]) -> Vec<LegatoRelease> {
    let mut starts: Vec<i32> = physical.iter().map(|n| n.on).collect();
    starts.sort_unstable();
    starts.dedup();
    let onsets = hand_onsets(physical, path);
    let mut releases = Vec::new();
    for (hand, onsets) in onsets.iter().enumerate() {
        for (i, n) in physical.iter_mut().enumerate() {
            if path[i].0 != hand {
                continue;
            }
            let next = next_after(onsets, n.on);
            if let Some(next) = next.filter(|&t| n.off > t && starts.binary_search(&n.off).is_err())
            {
                releases.push(LegatoRelease {
                    note: i,
                    pitch: n.p,
                    onset: n.on,
                    end: n.off,
                    release: next,
                });
                n.off = next;
            }
        }
    }
    releases
}

// Whether every release is at the next attack of its note's hand in the
// selected `path`, and the note ends there or, where --release-on-block let it
// go earlier still, before.
fn legato_releases_hold(
    physical: &[Note],
    path: &[(usize, usize)],
    releases: &[LegatoRelease],
) -> bool {
    if releases.is_empty() {
        return true;
    }
    let onsets = hand_onsets(physical, path);
    releases.iter().all(|r| {
        let n = physical[r.note];
        n.p == r.pitch
            && n.on == r.onset
            && n.off <= r.release
            && next_after(&onsets[path[r.note].0], n.on) == Some(r.release)
    })
}

// What --release-legato did after the first search: the notes and search to use
// in its place (None keeps the first), the releases they rest on, how many more
// searches ran, whether the last pinned every hand, and why a search failed.
#[derive(Default)]
struct LegatoOutcome {
    solved: Option<(Vec<Note>, JointSearch)>,
    releases: Vec<LegatoRelease>,
    searches: usize,
    pinned: bool,
    failed: Option<String>,
}

// Release by the hands of the last search and solve again, letting notes change
// hands, until the hands found give the same releases. If they do not settle in
// LEGATO_ROUNDS searches, solve once more with every note pinned to the hands
// that the releases were taken from. Each search starts from the notes as read
// (`original`), so --release-on-block works anew in each. If the hands of a
// search need no release, or a search fails, the first search stands.
// `solve` is called with the hand pins to use, or None for the usual ones.
fn legato_rounds(
    original: &[Note],
    first: &[(usize, usize)],
    mut solve: impl FnMut(
        &mut [Note],
        Option<&[Option<usize>]>,
    ) -> std::result::Result<JointSearch, bem::SolveError>,
) -> LegatoOutcome {
    let mut outcome = LegatoOutcome::default();
    let mut hands = first.to_vec();
    for round in 0..=LEGATO_ROUNDS {
        let mut released = original.to_vec();
        let found = release_legato(&mut released, &hands);
        if found.is_empty() {
            break;
        }
        outcome.searches += 1;
        outcome.pinned = round == LEGATO_ROUNDS;
        let pins: Vec<_> = hands.iter().map(|&(h, _)| Some(h)).collect();
        match solve(&mut released, outcome.pinned.then_some(&pins[..])) {
            Ok(again) => {
                let next = again.paths[0].1.clone();
                let again_found = release_legato(&mut original.to_vec(), &next);
                let same = again_found.len() == found.len()
                    && again_found
                        .iter()
                        .zip(&found)
                        .all(|(a, b)| a.note == b.note && a.release == b.release);
                if same || outcome.pinned {
                    outcome.solved = Some((released, again));
                    outcome.releases = found;
                    break;
                }
                hands = next;
            }
            Err(e) => {
                outcome.failed = Some(e.message);
                break;
            }
        }
    }
    outcome
}

#[allow(clippy::too_many_arguments)]
fn solve_joint(
    notes: &[Note],
    pins: &[Option<usize>],
    hands: &[Option<usize>],
    clock: &bem::Clock,
    model: &Model,
    width: usize,
    reattack: bool,
    cross_weight: i64,
    adaptive: bool,
) -> std::result::Result<JointPlan, bem::SolveError> {
    let (mut physical, fixed, map) = normalize_joint(notes, pins, reattack)?;
    let hand_pins = physical_hand_pins(hands, &map, physical.len())?;
    bem::joint::preflight_attacks_with_hands(
        &physical,
        &fixed,
        &hand_pins,
        clock,
        model.weights.unwrap_or(bem::DEFAULT),
    )
    .map_err(|e| bem::SolveError {
        message: format!("joint preflight: {e:?}"),
        tick: e.tick(),
        unsplittable: matches!(e, bem::joint::Failure::IntrinsicAttack { .. }),
        pinned: e.tick().is_some_and(|tick| {
            physical
                .iter()
                .zip(&hand_pins)
                .any(|(n, pin)| n.on == tick && pin.is_some())
        }),
    })?;
    let original = model.release_legato.then(|| physical.clone());
    let mut search = search_joint(
        &mut physical,
        &fixed,
        &hand_pins,
        clock,
        model,
        width,
        cross_weight,
        adaptive,
    )?;
    let mut legato = LegatoOutcome::default();
    if let Some(original) = original {
        legato = legato_rounds(&original, &search.paths[0].1, |notes, pins| {
            search_joint(
                notes,
                &fixed,
                pins.unwrap_or(&hand_pins),
                clock,
                model,
                width,
                cross_weight,
                adaptive,
            )
        });
        if let Some(message) = &legato.failed {
            eprintln!(
                "注意: レガートの重なりを離した解き直しに失敗したため、離さずに解いた結果を出力します（{message}）"
            );
        }
        if let Some((notes, again)) = legato.solved.take() {
            physical = notes;
            search = again;
        }
    }
    let JointSearch {
        joint_cache,
        paths,
        width,
        attempts,
        diverse_beam,
        compared,
        releases,
        blocked,
    } = search;
    let mut fields = String::new();
    let mut scores = Vec::new();
    let mut details = CandidateDetails::default();
    let mut switches = Vec::new();
    let mut best = None;
    let joint_cache = match joint_cache {
        Some(c) => Some(c),
        None => model
            .history
            .map(|h| bem::joint::joint_cache(h, &physical, clock))
            .transpose()?
            .flatten(),
    };
    for (rank, (seed_cost, mut path)) in paths.into_iter().enumerate() {
        let inversions =
            bem::joint::inverted_pairs(&physical, &path).ok_or("invalid joint diagnostic")?;
        let penalty = cross_weight * inversions as i64;
        let (base, total) = if let Some(learned) = model.history {
            let alternative = if model.candidate_details
                && matches!(learned, bem::history::Learned::Recurrent(_))
            {
                details.alternatives.push(vec![0; path.len()]);
                details.alternatives.last_mut().map(Vec::as_mut_slice)
            } else {
                None
            };
            bem::joint::refinger(
                &physical,
                &fixed,
                &mut path,
                clock,
                model.weights.unwrap_or(bem::DEFAULT),
                bem::joint::ScaledHistory {
                    learned,
                    scale: model.finger_scale.unwrap_or(bem::history::WEIGHT_FACTOR),
                },
                alternative,
                joint_cache.as_ref(),
            )?
        } else {
            (seed_cost - penalty, 0)
        };
        if model.candidate_details {
            details.primary.push(
                path.iter()
                    .map(|&(h, f)| (f as i8 + 1) * if h == 0 { 1 } else { -1 })
                    .collect(),
            );
        }
        // The per-hand learned solve includes scaled BEM but no inter-hand penalty.
        // normalize_joint orders physical attacks by key, then onset.
        let mut repeat_cost = 0;
        if let Some(weight) = model.repeat_weight {
            let count = physical
                .windows(2)
                .enumerate()
                .filter(|(i, w)| {
                    w[0].p == w[1].p
                        && i64::from(w[1].on - w[0].off) <= 4 * i64::from(clock.divisions)
                        && path[*i].0 != path[*i + 1].0
                })
                .count();
            switches.push(count);
            repeat_cost = weight * count as i64;
        }
        let hand_cost = joint_cache.as_ref().map_or(0, |c| c.hand_cost(&path));
        let score = total + penalty * bem::history::WEIGHT_FACTOR + repeat_cost + hand_cost;
        if scores.iter().all(|&previous| score < previous) {
            best = Some((path, seed_cost, base, total, rank, inversions, penalty));
        }
        scores.push(score);
    }
    let (path, seed_cost, base, total, rank, inversions, penalty) =
        best.ok_or("empty joint beam")?;
    if model.release_legato && !legato_releases_hold(&physical, &path, &legato.releases) {
        return Err("internal: a legato release does not match the selected hands".into());
    }
    if model.history.is_some() {
        fields = format!(r#""assignment_cost":{seed_cost},"refingering_cost":{total},"#);
    }
    if let Some(weight) = model.repeat_weight {
        fields.push_str(&format!(
            r#""repeat_hand_weight":{weight},"repeat_hand_switches":{switches:?},"#
        ));
    }
    if let Some(scale) = model.finger_scale {
        fields.push_str(&format!(r#""finger_bem_scale":{scale},"#));
    }
    if let Some(limit) = model.hand_candidates {
        fields.push_str(&format!(r#""hand_candidate_limit":{limit},"hand_candidate_scores":{scores:?},"selected_hand_candidate":{},"#,rank+1));
    }
    if model.release_on_block {
        if !releases.is_empty() {
            eprintln!(
                "注意: 自動割り当ての再試行で{}音を早めに離しました",
                releases.len()
            );
        }
        fields.push_str(&format!(r#""early_releases":[{}],"#, releases.join(",")));
    }
    if model.release_legato {
        if !legato.releases.is_empty() {
            eprintln!(
                "注意: レガートの重なりとして{}音を同じ手の次の打鍵で離し、解き直しました",
                legato.releases.len()
            );
        }
        let text: Vec<_> = legato.releases.iter().map(LegatoRelease::json).collect();
        fields.push_str(&format!(
            r#""legato_releases":[{}],"legato_searches":{},"legato_hands_pinned":{},"legato_retry_failed":{},"#,
            text.join(","),
            legato.searches,
            legato.pinned,
            legato.failed.is_some()
        ));
    }
    if let Some(blocked) = blocked {
        eprintln!(
            "注意: 押さえたままの音が次の打鍵を妨げて探索が止まったため、{}音をその打鍵で離して解きました",
            blocked.releases.len()
        );
        fields.push_str(&format!(
            r#""blocked_releases":[{}],"blocked_release_beams":{:?},"#,
            blocked.releases.join(","),
            blocked.beams
        ));
    }
    let cost = base + penalty;
    let overlaps =
        bem::joint::finger_overlaps(&physical, &path).ok_or("invalid joint diagnostic")?;
    if let Some(w) = diverse_beam {
        fields.push_str(&format!(r#""diverse_beam":{w},"#));
    }
    if let Some((w, outcome)) = compared {
        fields.push_str(&format!(
            r#""compared_beam":{w},"compared_beam_result":"{outcome}","#
        ));
    }
    fields.push_str(&span_model_field());
    fields.push_str(&format!(
        r#""schema":"joint-attack-v1","status":"feasible","beam":{},"attempted_beams":{:?},"reattack":{},"cost":{},"cross_weight":{},"base_bem_cost":{},"divisions":{},"default_bpm":120,"override_bpm":{},"tempo_changes":[{}],"weights":{:?},"physical_attacks":{},"inverted_key_pairs":{},"finger_overlap_pairs":{},"finger_overlap_ticks":{:?}"#,
        width,
        attempts,
        reattack,
        cost,
        cross_weight,
        base,
        clock.divisions,
        clock
            .override_bpm
            .map_or("null".to_string(), |b| b.to_string()),
        clock
            .changes
            .iter()
            .map(|(t, b)| format!("[{t},{b}]"))
            .collect::<Vec<_>>()
            .join(","),
        model.weights.unwrap_or(bem::DEFAULT),
        physical.len(),
        inversions,
        overlaps.len(),
        overlap_ticks(&overlaps),
    ));
    Ok(JointPlan {
        physical,
        map,
        path,
        fields,
        details,
        overlaps,
    })
}
#[test]
fn repair_gapped_tie_only_when_requested() {
    let xml = r#"<score-partwise><part><measure><attributes><divisions>4</divisions></attributes>
    <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><tie type="start"/><notations><tied type="start"/></notations></note>
    <forward><duration>2</duration></forward>
    <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><tie type="stop"/><notations><tied type="stop"/></notations></note>
    </measure></part></score-partwise>"#;
    let repair = || Model {
        repair_score: true,
        ..Default::default()
    };
    assert!(joint_json(xml, Model::default(), 16, false).is_err());
    let json = joint_json(xml, repair(), 16, false).unwrap();
    assert!(json.contains(r#""tie_gaps":[[4,6]]"#));
    let out = joint_output(xml, repair(), 16, false, true, 0, false).unwrap();
    assert!(!out.contains("<tie"));
    assert_eq!(out.matches("<fingering>").count(), 2);
    let contiguous = xml.replace("<forward><duration>2</duration></forward>", "");
    let out = joint_output(&contiguous, repair(), 16, false, true, 0, false).unwrap();
    assert_eq!(out.matches("<tie").count(), 4);
    assert_eq!(out.matches("<fingering>").count(), 1);
}

#[test]
fn a_roll_too_long_for_its_note_is_played_in_fewer_steps() {
    // Seven notes rolled up in an eighth note of 4 ticks: one tick apart they
    // would need 6 ticks, so neighbours share a tick, 2, 2, 2 and 1 at a time.
    let notes: String = ["C3", "E3", "G3", "C4", "E4", "G4", "C5"]
        .iter()
        .enumerate()
        .map(|(i, n)| {
            let chord = if i > 0 { "<chord/>" } else { "" };
            let mark = if i == 0 {
                "<notations><arpeggiate/></notations>"
            } else {
                ""
            };
            format!(
                "<note>{chord}<pitch><step>{}</step><octave>{}</octave></pitch><duration>4</duration><staff>{}</staff>{mark}</note>",
                &n[..1],
                &n[1..],
                if i < 3 { 2 } else { 1 }
            )
        })
        .collect();
    let xml = format!(
        r#"<score-partwise><part><measure><attributes><divisions>8</divisions><staves>2</staves></attributes>{notes}</measure></part></score-partwise>"#
    );
    let model = Model {
        repair_score: true,
        ..Default::default()
    };
    let out = joint_json(&xml, model, 16, false).unwrap();
    let ticks = |key: &str| -> Vec<i32> {
        out.split(key)
            .skip(1)
            .map(|s| {
                s[..s.find(|c: char| !c.is_ascii_digit()).unwrap()]
                    .parse()
                    .unwrap()
            })
            .collect()
    };
    assert_eq!(
        ticks(r#""physical_onset_tick":"#),
        [0, 0, 1, 1, 2, 2, 3],
        "{out}"
    );
    // Each step is let go at the next; the last note keeps its length.
    assert_eq!(
        ticks(r#""physical_end_tick":"#),
        [1, 1, 2, 2, 3, 3, 4],
        "{out}"
    );
    assert!(out.contains(r#""squeezed_rolls":1"#), "{out}");
    // A roll that fits keeps one tick between notes and reports nothing more.
    let fits = joint_json(
        &xml.replace("<duration>4</duration>", "<duration>8</duration>"),
        Model {
            repair_score: true,
            ..Default::default()
        },
        16,
        false,
    )
    .unwrap();
    assert!(!fits.contains("squeezed_rolls"), "{fits}");
}

/// Rolls one chord with `--repair-score`: the notes as (step, octave,
/// duration), with the arpeggio mark on the first. Returns (pitch, onset,
/// end) of each note as played, by pitch, and whether the roll was squeezed.
#[cfg(test)]
fn rolled(notes: &[(&str, i32, i32)], direction: &str) -> (Vec<(i32, i32, i32)>, bool) {
    let body: String = notes
        .iter()
        .enumerate()
        .map(|(i, (step, octave, duration))| {
            let chord = if i > 0 { "<chord/>" } else { "" };
            let mark = if i == 0 {
                format!("<notations><arpeggiate{direction}/></notations>")
            } else {
                String::new()
            };
            format!("<note>{chord}<pitch><step>{step}</step><octave>{octave}</octave></pitch><duration>{duration}</duration>{mark}</note>")
        })
        .collect();
    let xml = format!(
        r#"<score-partwise><part><measure><attributes><divisions>8</divisions></attributes>{body}</measure></part></score-partwise>"#
    );
    let model = Model {
        repair_score: true,
        ..Default::default()
    };
    let out = joint_json(&xml, model, 16, false).unwrap();
    let field = |row: &str, key: &str| -> i32 {
        let v = row.split(key).nth(1).unwrap();
        v[..v.find(|c: char| !c.is_ascii_digit()).unwrap()]
            .parse()
            .unwrap()
    };
    let mut rows: Vec<_> = out
        .split(r#"{"xml_byte_offset":"#)
        .skip(1)
        .map(|row| {
            (
                field(row, r#""pitch":"#),
                field(row, r#""physical_onset_tick":"#),
                field(row, r#""physical_end_tick":"#),
            )
        })
        .collect();
    rows.sort();
    (rows, out.contains(r#""squeezed_rolls":1"#))
}

#[test]
fn a_squeezed_roll_follows_the_direction_and_the_shortest_note() {
    // Rolled down in 2 ticks (the shortest note; the others last 8): the top
    // two notes go at tick 0, the bottom one at tick 1.
    let (rows, squeezed) = rolled(
        &[("C", 4, 8), ("E", 4, 2), ("G", 4, 8)],
        r#" direction="down""#,
    );
    assert!(squeezed);
    assert_eq!(rows, [(60, 1, 8), (64, 0, 1), (67, 0, 1)]);
}

#[test]
fn a_roll_with_one_tick_of_room_is_struck_at_once() {
    let (rows, squeezed) = rolled(&[("C", 4, 1), ("E", 4, 1), ("G", 4, 1)], "");
    assert!(squeezed);
    assert_eq!(rows, [(60, 0, 1), (64, 0, 1), (67, 0, 1)]);
}

#[test]
fn a_roll_squeezes_only_when_its_last_note_reaches_the_end() {
    // One tick apart, three notes end their roll at tick 2: inside 3 ticks
    // the steps stay; in 2 ticks the last would start at the end.
    let (rows, squeezed) = rolled(&[("C", 4, 3), ("E", 4, 3), ("G", 4, 3)], "");
    assert!(!squeezed);
    assert_eq!(rows, [(60, 0, 1), (64, 1, 2), (67, 2, 3)]);
    let (rows, squeezed) = rolled(&[("C", 4, 2), ("E", 4, 2), ("G", 4, 2)], "");
    assert!(squeezed);
    assert_eq!(rows, [(60, 0, 1), (64, 0, 1), (67, 1, 2)]);
}

#[test]
fn repair_only_marked_arpeggios() {
    let xml = r#"<score-partwise><part><measure><attributes><divisions>24</divisions></attributes>
    <note><pitch><step>C</step><octave>2</octave></pitch><duration>24</duration><notations><arpeggiate direction="down"/></notations></note>
    <note><chord/><pitch><step>C</step><octave>4</octave></pitch><duration>24</duration></note>
    <note><chord/><pitch><step>C</step><octave>6</octave></pitch><duration>24</duration></note>
    </measure></part></score-partwise>"#;
    let repair = || Model {
        repair_score: true,
        ..Default::default()
    };
    assert!(joint_json(xml, Model::default(), 16, false).is_err());
    assert!(joint_json(
        &xml.replace(r#"<arpeggiate direction="down"/>"#, ""),
        repair(),
        16,
        false
    )
    .is_err());
    let out = joint_json(xml, repair(), 16, false).unwrap();
    assert!(out.contains(r#""roll_ticks":[0]"#));
    let times = out
        .split(r#""physical_onset_tick":"#)
        .skip(1)
        .map(|s| s.as_bytes()[0])
        .collect::<Vec<_>>();
    assert_eq!(times, b"210");
    let marked = joint_output(xml, repair(), 16, false, true, 0, false).unwrap();
    assert_eq!(marked.matches("<duration>24</duration>").count(), 3);
    assert!(marked.contains("arpeggiate"));
}

#[test]
fn joint_json_wide_chord() {
    let xml = r#"<score-partwise><part><measure><attributes><divisions>4</divisions></attributes><note><pitch><step>C</step><octave>1</octave></pitch><duration>4</duration></note><note><chord/><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration></note></measure></part></score-partwise>"#;
    let out = joint_json(xml, Model::default(), 16, false).unwrap();
    assert!(out.contains(r#""hand":"left""#));
    assert!(out.contains(r#""hand":"right""#));
    assert_eq!(out.matches("xml_byte_offset").count(), 2);
    let marked = joint_output(xml, Model::default(), 16, false, true, 0, false).unwrap();
    assert!(marked.contains("bcno-apf:hand=left") && marked.contains("bcno-apf:hand=right"));
    assert_eq!(marked.matches("<fingering>").count(), 2);
    assert!(joint_output(&marked, Model::default(), 16, false, true, 0, false).is_err());
}

#[test]
fn staff_repair_destination_key_count() {
    let doc = parse_xml("<note><staff>1</staff></note>").unwrap();
    let event = |p, on, off, voice: &str| Event {
        note: Note { p, on, off },
        xml: doc.root_element(),
        fixed: None,
        voice: Some(voice.into()),
        moved: false,
        unended_tie: None,
    };
    for (destination, expected) in [
        (vec![(42, 0, 4), (43, 0, 4), (44, 0, 4), (45, 0, 4)], 1),
        (
            vec![(42, 0, 4), (43, 0, 4), (44, 0, 4), (45, 0, 4), (46, 0, 4)],
            0,
        ),
        (
            vec![
                (42, 0, 1),
                (43, 0, 1),
                (44, 1, 2),
                (45, 1, 2),
                (46, 2, 3),
                (47, 3, 4),
            ],
            1,
        ),
        (
            vec![(42, 0, 4), (42, 0, 4), (43, 0, 4), (44, 0, 4), (45, 0, 4)],
            1,
        ),
    ] {
        let mut hands = [
            vec![event(60, 0, 4, "1"), event(83, 0, 4, "2")],
            destination
                .into_iter()
                .map(|(p, on, off)| event(p, on, off, "1"))
                .collect(),
        ];
        assert_eq!(repair_fixed_staff_overlaps(&mut hands), expected);
        assert_eq!(hands[1].iter().filter(|e| e.moved).count(), expected);
    }
}

#[test]
fn relaxed_fallback_is_shared_by_both_models() {
    let xml = r#"<score-partwise><part id="P"><measure><attributes><divisions>1</divisions></attributes><note><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration></note><note><chord/><pitch><step>F</step><octave>5</octave></pitch><duration>1</duration></note></measure></part></score-partwise>"#;
    for context_model in [None, Some([bem::DEFAULT; 4])] {
        let model = |relaxed| Model {
            context_model,
            relaxed,
            ..Default::default()
        };
        assert!(generate_quiet(xml, false, None, model(false)).is_err());
        let (out, count) = generate_quiet(xml, false, None, model(true)).unwrap();
        assert_eq!(count, 2);
        assert!(out.contains(">1</fingering>") && out.contains(">5</fingering>"));
        let mark = r#"<!--bcno-apf-relaxation-v1 {"ticks_per_quarter":1,"released":[],"stretched":[{"hand":"right","onset_tick":0,"pitches":[60,77],"fingers":[1,5],"excess_semitones":2}]} --><score-partwise>"#;
        assert!(out.starts_with(mark), "{out}");
        // Solving the output again replaces the record instead of adding one.
        assert_eq!(
            generate_quiet(&out, false, None, model(true)).unwrap().0,
            out
        );
        // A narrower chord needs no relaxation, so a stale record is dropped.
        let narrow = out.replace("<step>F</step><octave>5", "<step>G</step><octave>4");
        let (out, _) = generate_quiet(&narrow, false, None, model(true)).unwrap();
        assert!(out.starts_with("<score-partwise>"), "{out}");
    }
}

/// Private, opt-in evaluation. Input is a list of training-only XML paths.
/// Output contains only aggregate counts; never use human evaluation labels here.
#[test]
#[ignore = "manual training-only motion evaluation"]
fn motion_training_sweep() {
    let list = std::env::var("BCNO_MOTION_TRAIN_LIST").expect("training list required");
    let files = std::fs::read_to_string(list).unwrap();
    let variants = [
        (0, 0),
        (1, 1),
        (1, 2),
        (1, 4),
        (1, 8),
        (2, 0),
        (2, 1),
        (2, 2),
        (2, 4),
        (2, 8),
        (3, 0),
        (3, 1),
        (3, 2),
        (3, 4),
        (3, 8),
    ];
    let mut totals = vec![[0u64; 6]; variants.len()];
    let mut windows = 0;
    let mut seen = std::collections::HashSet::new();
    for file in files.lines().filter(|s| !s.trim().is_empty()) {
        assert!(
            seen.insert(std::fs::canonicalize(file).unwrap()),
            "duplicate input"
        );
        let scores = read_context_scores(&[file.to_owned()]).unwrap();
        let score = &scores[0];
        windows += 1;
        for hand in 0..2 {
            let notes = &score.notes[hand];
            if notes.is_empty() {
                continue;
            }
            let labels = &score.references[0][hand];
            assert!(labels.iter().all(Option::is_some));
            assert!(notes.iter().all(|n| (16..=108).contains(&n.p)));
            for (i, &(variant, weight)) in variants.iter().enumerate() {
                let row = &mut totals[i];
                row[0] += notes.len() as u64;
                row[1] += 1;
                let start = std::time::Instant::now();
                let result = bem::motion_evaluate(notes, &score.clock, variant, weight);
                row[5] += start.elapsed().as_nanos() as u64;
                match result {
                    Ok(plan) => {
                        assert_eq!(plan.path.len(), labels.len());
                        row[2] += notes.len() as u64;
                        row[3] += labels
                            .iter()
                            .zip(&plan.path)
                            .filter(|(a, b)| **a == Some(**b))
                            .count() as u64;
                    }
                    Err(bem::SearchFailure::NoFeasibleState { .. }) => row[4] += 1,
                    Err(e) => panic!("unexpected search failure: {e:?}"),
                }
            }
        }
    }
    assert!(windows > 0);
    println!("windows={windows}; columns=notes,hands,solved_notes,matches,infeasible_hands,ns");
    for (variant, row) in variants.iter().zip(totals) {
        println!("{variant:?} {row:?}");
    }
}

#[cfg(test)]
fn wide_chord_score(second_measure: &str) -> String {
    format!(
        r#"<score-partwise><part id="P"><measure number="1"><attributes><divisions>4</divisions></attributes><note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration></note></measure><measure {second_measure}><note><pitch><step>C</step><alter>1</alter><octave>1</octave></pitch><duration>4</duration></note><note><chord/><pitch><step>E</step><alter>-1</alter><octave>5</octave></pitch><duration>4</duration></note></measure></part></score-partwise>"#
    )
}

#[test]
fn strict_failure_names_measure_and_notes() {
    // Score spelling is kept: C#1 and Eb5, listed low to high in both hands.
    for (left, hand) in [(false, "右手"), (true, "左手")] {
        let error = generate_quiet(
            &wide_chord_score(r#"number="12""#),
            left,
            None,
            Model::default(),
        )
        .unwrap_err();
        assert!(
            error.starts_with(&format!(
                "{hand}: 小節 12 の C#1, Eb5 で止まりました。詳細: hand="
            )),
            "{error}"
        );
        assert!(error.contains("tick=4"), "{error}");
    }
    // A beam keeps the same position and the beam hint.
    let error = generate_quiet(
        &wide_chord_score(r#"number="2""#),
        false,
        Some(4),
        Model::default(),
    )
    .unwrap_err();
    assert!(
        error.starts_with("右手: 小節 2 の C#1, Eb5 で止まりました。"),
        "{error}"
    );
    assert!(error.contains("use a wider beam"), "{error}");
}

#[test]
fn context_failure_names_measure() {
    let model = Model {
        context_model: Some([bem::DEFAULT; 4]),
        ..Model::default()
    };
    let error = generate_quiet(&wide_chord_score(r#"number="7""#), false, None, model).unwrap_err();
    assert!(
        error.starts_with("右手: 小節 7 の C#1, Eb5 で止まりました。詳細: hand=right: BEM-2:"),
        "{error}"
    );
}

#[test]
fn classic_failure_names_first_failing_measure() {
    let model = Model {
        classic: true,
        ..Model::default()
    };
    let error = generate_quiet(&wide_chord_score(r#"number="3""#), false, None, model).unwrap_err();
    assert_eq!(
        error,
        "右手の運指が見つかりません（小節 3 の C#1, Eb5 で解けなくなります）。音の重なり、指番号、探索幅を確認してください"
    );
}

#[test]
fn measure_without_number_uses_its_position() {
    let error = generate_quiet(&wide_chord_score(""), false, None, Model::default()).unwrap_err();
    assert!(
        error.starts_with("右手: 小節 2 の C#1, Eb5 で止まりました。"),
        "{error}"
    );
}

#[test]
fn classic_failure_range_bisects_prefixes_within_budget() {
    let n = |p, on| Note { p, on, off: on + 1 };
    // Playable notes, then a chord wider than any hand.
    let mut notes: Vec<Note> = (0..30).map(|i| n(60 + i % 5, i)).collect();
    notes.extend([n(24, 30), n(74, 30)]);
    let pins = vec![None; notes.len()];
    assert_eq!(classic_failure_range(&notes, &pins, None), Some((30, 30)));
    // No budget: only the whole score is known to fail.
    assert_eq!(
        classic_failure_range_within(&notes, &pins, None, 0),
        Some((0, 30))
    );
    // A small budget narrows the range without passing the failing attack.
    let (from, to) = classic_failure_range_within(&notes, &pins, None, 40).unwrap();
    assert!(0 < from && from <= 30 && to == 30, "{from} {to}");
    assert_eq!(classic_failure_range(&[], &[], None), None);
}

#[test]
fn classic_beam_failure_is_not_definitive() {
    let model = Model {
        classic: true,
        ..Model::default()
    };
    let error =
        generate_quiet(&wide_chord_score(r#"number="3""#), false, Some(2), model).unwrap_err();
    assert!(
        error.contains("（探索幅 2 では 小節 3 の C#1, Eb5 で解けなくなります。幅を広げるか外すと解ける場合があります）"),
        "{error}"
    );
}

#[test]
fn overlap_notice_names_count_and_measures() {
    assert_eq!(overlap_notice(0, "：小節 3"), None);
    assert_eq!(
        overlap_notice(2, "：小節 3, 5").as_deref(),
        Some("注意: 鍵の上下は正しいが、指で見ると左右の手が重なる組が2組あります：小節 3, 5（JSON の finger_overlap_pairs）")
    );
    assert_eq!(overlap_ticks(&[(0, 4), (2, 4), (0, 2)]), [2, 4]);
}
#[test]
fn relaxation_notice_lists_measures() {
    let events: Vec<Event> = Vec::new();
    assert_eq!(measures(&events, [(0, 4)], 10), "");
    let xml = wide_chord_score(r#"number="5""#);
    let doc = parse_xml(&xml).unwrap();
    let mut clock = bem::Clock::default();
    let hands = extract(&doc, false, &mut clock, None).unwrap();
    assert_eq!(
        measures(&hands[0], [(4, 4), (0, 0), (4, 4)], 10),
        "：小節 1, 5"
    );
    assert_eq!(
        measures(&hands[0], [(4, 4), (0, 0)], 1),
        "：小節 1 ほか 1 箇所"
    );
}

#[test]
fn forced_release_names_both_measures() {
    // C4 is tied into measure 2, where a five-note chord needs every finger.
    let chord: String = ["D", "E", "F", "G", "A"]
        .iter()
        .enumerate()
        .map(|(i, step)| {
            let chord = if i == 0 { "" } else { "<chord/>" };
            format!("<note>{chord}<pitch><step>{step}</step><octave>4</octave></pitch><duration>4</duration></note>")
        })
        .collect();
    let xml = format!(
        r#"<score-partwise><part id="P"><measure number="1"><attributes><divisions>4</divisions></attributes><note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><tie type="start"/></note></measure><measure number="2"><note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><tie type="stop"/></note><backup><duration>4</duration></backup>{chord}</measure></part></score-partwise>"#
    );
    let doc = parse_xml(&xml).unwrap();
    let mut clock = bem::Clock::default();
    let hands = extract(&doc, false, &mut clock, None).unwrap();
    let (notes, fixed, _) = normalize_attacks(&hands[0]).unwrap();
    clock.divisions = clock.divisions.max(1);
    let plan = bem::solve_history(&notes, &fixed, &clock, None, bem::DEFAULT, true, None).unwrap();
    let releases: Vec<(i32, i32)> = plan
        .relaxed
        .iter()
        .filter_map(|item| match *item {
            bem::Relaxed::Released { note, tick } => Some((notes[note].on, tick)),
            bem::Relaxed::Stretched { .. } => None,
        })
        .collect();
    assert_eq!(releases, [(0, 4)]);
    assert_eq!(measures(&hands[0], releases, 10), "：小節 1→2");
}

#[test]
fn repeated_measure_numbers_stay_distinct() {
    let m = |n: &str| {
        format!(
            r#"<measure number="{n}"><note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration></note></measure>"#
        )
    };
    let xml = format!(
        r#"<score-partwise><part id="P"><measure number="1"><attributes><divisions>4</divisions></attributes><note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration></note></measure>{}{}</part></score-partwise>"#,
        m("2"),
        m("1")
    );
    let doc = parse_xml(&xml).unwrap();
    let mut clock = bem::Clock::default();
    let hands = extract(&doc, false, &mut clock, None).unwrap();
    assert_eq!(
        measures(&hands[0], [(8, 8), (0, 0), (4, 4)], 10),
        "：小節 1（1番目の小節）, 2, 1（3番目の小節）"
    );
}

#[test]
fn joint_failure_names_measure_and_both_hands_notes() {
    // Eleven keys at once: no split over two hands can play them.
    let keys = [
        ("C", 2),
        ("F", 2),
        ("C", 3),
        ("E", 4),
        ("G", 4),
        ("C", 5),
        ("E", 6),
        ("C", 7),
        ("E", 7),
        ("G", 7),
        ("C", 8),
    ];
    let chord: String = keys
        .iter()
        .enumerate()
        .map(|(i, (step, octave))| {
            let chord = if i == 0 { "" } else { "<chord/>" };
            format!("<note>{chord}<pitch><step>{step}</step><octave>{octave}</octave></pitch><duration>4</duration></note>")
        })
        .collect();
    let xml = format!(
        r#"<score-partwise><part id="P"><measure number="1"><attributes><divisions>4</divisions></attributes><note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration></note></measure><measure number="9">{chord}</measure></part></score-partwise>"#
    );
    let error = joint_json(&xml, Model::default(), 16, false).unwrap_err();
    assert!(
        error.starts_with("両手: 小節 9 の C2, F2, C3, E4, G4, C5, E6, C7, E7, G7, C8 で止まりました。左右どちらにどう分けても、この打鍵は手の制約を満たせません。詳細: joint preflight: IntrinsicAttack"),
        "{error}"
    );
}

#[test]
fn joint_overlapping_key_names_measure_and_reattack() {
    // A held C4 is struck again by another voice before it ends.
    let xml = r#"<score-partwise><part id="P"><measure number="1"><attributes><divisions>4</divisions></attributes><note><pitch><step>E</step><octave>4</octave></pitch><duration>16</duration></note></measure><measure number="3"><note><pitch><step>C</step><octave>4</octave></pitch><duration>16</duration></note><backup><duration>16</duration></backup><note><rest/><duration>4</duration><voice>2</voice></note><note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>2</voice></note><note><rest/><duration>8</duration><voice>2</voice></note></measure></part></score-partwise>"#;
    let error = joint_json(xml, Model::default(), 16, false).unwrap_err();
    assert_eq!(
        error,
        "両手: 小節 3 の C4 で止まりました。詳細: 同じ鍵 C4（MIDI 60、tick 20）を、前の音が鳴っている間にもう一度弾いています。鍵を押さえたまま弾き直すことはできません。--allow-reattack を付けると、前の音をこの時刻で離して弾き直します"
    );
    assert!(joint_json(xml, Model::default(), 16, true).is_ok());
}

#[test]
fn measure_index_matches_linear_lookup() {
    // Two voices per measure via backup, a chord, and a measure without a number.
    let xml = r#"<score-partwise><part id="P"><measure number="1"><attributes><divisions>4</divisions></attributes><note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration></note><backup><duration>4</duration></backup><note><pitch><step>E</step><octave>4</octave></pitch><duration>2</duration></note><note><pitch><step>G</step><octave>4</octave></pitch><duration>2</duration></note><note><chord/><pitch><step>B</step><octave>4</octave></pitch><duration>2</duration></note></measure><measure><note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration></note></measure></part></score-partwise>"#;
    let doc = parse_xml(xml).unwrap();
    let mut clock = bem::Clock::default();
    let hands = extract(&doc, false, &mut clock, None).unwrap();
    let index = MeasureIndex::of(&[&hands[0]]);
    for tick in -1..10 {
        assert_eq!(
            index.at(tick),
            measure_at(&hands[0], tick).map(|m| m.0),
            "{tick}"
        );
    }
}

#[test]
fn split_and_two_part_failures_name_the_measure() {
    // --split-midi 60 gives D5 and C8 to the right hand: wider than one hand.
    let xml = r#"<score-partwise><part id="P"><measure number="4"><attributes><divisions>4</divisions></attributes><note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration></note><note><chord/><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration></note><note><chord/><pitch><step>C</step><octave>8</octave></pitch><duration>4</duration></note></measure></part></score-partwise>"#;
    let model = Model {
        split: Some(60),
        ..Model::default()
    };
    let error = generate_quiet(xml, false, None, model).unwrap_err();
    assert!(
        error.starts_with("右手: 小節 4 の D5, C8 で止まりました。"),
        "{error}"
    );
    // --two-parts: the failing chord is in the left-hand part's measure 2.
    let part = |id: &str, second: &str| {
        format!(
            r#"<part id="{id}"><measure number="1"><attributes><divisions>4</divisions></attributes><note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration></note></measure><measure number="2">{second}</measure></part>"#
        )
    };
    let wide = "<note><pitch><step>C</step><octave>1</octave></pitch><duration>4</duration></note><note><chord/><pitch><step>D</step><octave>3</octave></pitch><duration>4</duration></note>";
    let plain =
        "<note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration></note>";
    let xml = format!(
        "<score-partwise>{}{}</score-partwise>",
        part("R", plain),
        part("L", wide)
    );
    let model = Model {
        two_parts: true,
        ..Model::default()
    };
    let error = generate_quiet(&xml, false, None, model).unwrap_err();
    assert!(
        error.starts_with("左手: 小節 2 の C1, D3 で止まりました。"),
        "{error}"
    );
}

#[test]
fn joint_beam_and_resource_failures_name_the_measure() {
    let xml = wide_chord_score(r#"number="6""#);
    let doc = parse_xml(&xml).unwrap();
    let mut clock = bem::Clock::default();
    let hands = extract(&doc, false, &mut clock, None).unwrap();
    // Beam and resource stops carry the attack's tick; the detail is kept.
    for (detail, tick) in [
        (
            "joint search: BeamExhausted { tick: 4, pitches: [25, 75] }; attempted beams [16, 32]",
            4,
        ),
        (
            "joint search: TransitionLimit { tick: 4 }; attempted beams [16]",
            4,
        ),
    ] {
        let error = bem::SolveError {
            message: detail.to_string(),
            tick: Some(tick),
            ..bem::SolveError::default()
        };
        assert_eq!(
            joint_located(&hands, error),
            format!("両手: 小節 6 の C#1, Eb5 で止まりました。詳細: {detail}")
        );
    }
    // No tick: the detail is kept as it is.
    assert_eq!(
        joint_located(&hands, "joint search: Budget".into()),
        "joint search: Budget"
    );
}

#[test]
fn solver_failures_carry_the_attack_tick() {
    let n = |p, on| Note { p, on, off: on + 4 };
    // A chord wider than any hand, at tick 4.
    let notes = [n(60, 0), n(24, 4), n(74, 4)];
    let pins = [None; 3];
    let clock = bem::Clock {
        divisions: 4,
        ..Default::default()
    };
    for width in [None, Some(2)] {
        let Err(error) =
            bem::solve_history_located(&notes, &pins, &clock, width, bem::DEFAULT, false, None)
        else {
            panic!("{width:?}: a chord wider than a hand must fail");
        };
        assert_eq!(error.tick, Some(4), "{width:?}: {}", error.message);
        // The plain API keeps the same message.
        assert_eq!(
            bem::solve_history(&notes, &pins, &clock, width, bem::DEFAULT, false, None).err(),
            Some(error.message)
        );
    }
    let Err(error) =
        bem::context::solve_with(&notes, &pins, &clock, None, [bem::DEFAULT; 4], false)
    else {
        panic!("BEM-2: a chord wider than a hand must fail");
    };
    assert_eq!(error.tick(), Some(4), "{error}");
}

#[test]
fn joint_failure_tick_comes_from_the_search() {
    let n = |p, on| Note { p, on, off: on + 4 };
    // Eleven keys at once: the preflight rejects tick 8 for every hand split.
    let mut notes = vec![n(60, 0)];
    notes.extend([36, 41, 48, 64, 67, 72, 88, 96, 100, 103, 108].map(|p| n(p, 8)));
    let pins = vec![None; notes.len()];
    let clock = bem::Clock {
        divisions: 4,
        ..Default::default()
    };
    let error = match solve_joint(
        &notes,
        &pins,
        &[],
        &clock,
        &Model::default(),
        16,
        false,
        0,
        false,
    ) {
        Err(e) => e,
        Ok(_) => panic!("eleven keys at once must fail"),
    };
    assert_eq!(error.tick, Some(8), "{}", error.message);
    assert!(error.unsplittable);
    assert!(
        error
            .message
            .starts_with("joint preflight: IntrinsicAttack"),
        "{}",
        error.message
    );
}

#[test]
fn joint_hint_and_position_come_only_from_typed_fields() {
    let xml = wide_chord_score(r#"number="6""#);
    let doc = parse_xml(&xml).unwrap();
    let mut clock = bem::Clock::default();
    let hands = extract(&doc, false, &mut clock, None).unwrap();
    // A tick written in the text alone gives no position.
    let fake = "joint search: Budget (tick=4, tick: 4, IntrinsicAttack)";
    assert_eq!(joint_located(&hands, fake.into()), fake);
    // The hint follows the typed flag, not the words in the message.
    let error = |unsplittable| bem::SolveError {
        message: "joint preflight: IntrinsicAttack { tick: 4, pitches: [25, 75] }".into(),
        tick: Some(4),
        unsplittable,
        pinned: false,
    };
    assert!(joint_located(&hands, error(true)).contains("左右どちらにどう分けても"));
    assert!(!joint_located(&hands, error(false)).contains("左右どちらにどう分けても"));
    let error = bem::SolveError {
        message: "hand=right: tick=4".into(),
        tick: None,
        ..bem::SolveError::default()
    };
    let events = &hands[0];
    assert_eq!(
        located(0, events, error.tick, error.message.clone()),
        error.message
    );
}

#[test]
fn joint_beam_exhaustion_reports_its_attack() {
    // A beam of 1 keeps a state that later blocks the key at tick 8; a wide
    // beam finds a split. Found by a seeded random search over small scores.
    let notes: Vec<Note> = [
        (98, 0, 1),
        (56, 2, 4),
        (61, 2, 3),
        (60, 4, 9),
        (70, 4, 5),
        (67, 6, 11),
        (70, 6, 10),
        (72, 6, 9),
        (32, 8, 10),
    ]
    .map(|(p, on, off)| Note { p, on, off })
    .to_vec();
    let pins = vec![None; notes.len()];
    let clock = bem::Clock {
        divisions: 4,
        ..Default::default()
    };
    let model = Model::default();
    assert!(solve_joint(&notes, &pins, &[], &clock, &model, 128, false, 0, false).is_ok());
    let Err(error) = solve_joint(&notes, &pins, &[], &clock, &model, 1, false, 0, false) else {
        panic!("a beam of 1 must run out here");
    };
    assert!(error.message.contains("BeamExhausted"), "{}", error.message);
    assert_eq!(error.tick, Some(8));
    assert!(!error.unsplittable);
}

#[test]
fn joint_transition_limit_names_the_measure() {
    // A real stop: the joint search runs out of transitions in measure 2.
    let xml = r#"<score-partwise><part id="P"><measure number="1"><attributes><divisions>4</divisions></attributes><note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration></note></measure><measure number="2"><note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration></note><note><chord/><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration></note></measure></part></score-partwise>"#;
    let run = |budget| {
        let model = Model {
            joint_budget: Some(budget),
            ..Model::default()
        };
        joint_json(xml, model, 16, false)
    };
    assert!(run(1000).is_ok());
    for (budget, place) in [(5, "小節 1 の C4"), (100, "小節 2 の E4, G4")] {
        let error = run(budget).unwrap_err();
        assert!(
            error.starts_with(&format!(
                "両手: {place} で止まりました。詳細: joint search: TransitionLimit"
            )),
            "{budget}: {error}"
        );
    }
    // An exhausted budget with no beam position has no tick: the detail stays.
    assert_eq!(
        run(0).unwrap_err(),
        "joint search: Budget; attempted beams [16]"
    );
}

#[test]
fn context_limit_stops_carry_their_attack_tick() {
    // Real BEM-2 stops at each of its three limits, on the attack at tick 4.
    let n = |p, on| Note { p, on, off: on + 4 };
    let notes = [n(60, 0), n(64, 4), n(67, 4)];
    let pins = [None; 3];
    let clock = bem::Clock {
        divisions: 4,
        ..Default::default()
    };
    let w = [bem::DEFAULT; 4];
    let roomy = bem::context::InferenceLimits {
        transitions: 1_000_000,
        states: 1_000,
        trace: 1_000,
    };
    assert!(bem::context::solve_limited(&notes, &pins, &clock, None, w, roomy).is_ok());
    // The first attack fits in 5 transitions, 5 states and 5 trace rows.
    for limits in [
        bem::context::InferenceLimits {
            transitions: 5,
            ..roomy
        },
        bem::context::InferenceLimits { states: 5, ..roomy },
        bem::context::InferenceLimits { trace: 5, ..roomy },
    ] {
        let Err(error) = bem::context::solve_limited(&notes, &pins, &clock, None, w, limits) else {
            panic!("{limits:?} must stop the search");
        };
        assert_eq!(error.tick(), Some(4), "{limits:?}: {error}");
    }
}

#[cfg(test)]
fn pinned_note(step: &str, octave: i32, chord: bool, pin: Option<&str>) -> String {
    let chord = if chord { "<chord/>" } else { "" };
    let pin = pin.map_or(String::new(), |hand| {
        format!("<notations><technical><other-technical>{HAND_PIN}{hand}</other-technical></technical></notations>")
    });
    format!("<note>{chord}<pitch><step>{step}</step><octave>{octave}</octave></pitch><duration>4</duration>{pin}</note>")
}

#[cfg(test)]
fn one_measure(notes: &str) -> String {
    format!(
        r#"<score-partwise><part id="P"><measure number="3"><attributes><divisions>4</divisions></attributes>{notes}</measure></part></score-partwise>"#
    )
}

#[cfg(test)]
fn joint_hands(json: &str) -> Vec<(i64, String)> {
    let rows = json.split(r#""notes":["#).nth(1).unwrap();
    rows.split("},{")
        .map(|row| {
            let field = |key: &str| {
                let rest = &row[row.find(&format!(r#""{key}":"#)).unwrap() + key.len() + 3..];
                rest.split([',', '}'])
                    .next()
                    .unwrap()
                    .trim_matches('"')
                    .to_string()
            };
            (field("pitch").parse().unwrap(), field("hand"))
        })
        .collect()
}

#[test]
fn hand_pin_parses_only_the_pin_mark() {
    let doc = |xml: String| xml;
    for (pin, expected) in [
        (None, Ok(None)),
        (Some("left"), Ok(Some(1))),
        (Some("right"), Ok(Some(0))),
    ] {
        let xml = doc(pinned_note("C", 4, false, pin));
        let parsed = parse_xml(&xml).unwrap();
        assert_eq!(hand_pin(parsed.root_element()), expected, "{pin:?}");
    }
    // The output mark is not a pin; a bad value and two pins are errors.
    let output = "<note><notations><technical><other-technical>bcno-apf:hand=left</other-technical></technical></notations></note>";
    assert_eq!(
        hand_pin(parse_xml(output).unwrap().root_element()),
        Ok(None)
    );
    let bad = pinned_note("C", 4, false, Some("both"));
    assert!(hand_pin(parse_xml(&bad).unwrap().root_element()).is_err());
    let two = format!("<note><notations><technical><other-technical>{HAND_PIN}left</other-technical><other-technical>{HAND_PIN}right</other-technical></technical></notations></note>");
    assert!(hand_pin(parse_xml(&two).unwrap().root_element()).is_err());
}

#[test]
fn auto_hands_skips_grace_notes_and_counts_them() {
    let grace = "<note><grace/><pitch><step>D</step><octave>4</octave></pitch><voice>1</voice><staff>1</staff></note>";
    let plain = one_measure(
        &[
            pinned_note("C", 4, false, None),
            pinned_note("E", 4, false, None),
        ]
        .concat(),
    );
    let graced = plain.replacen("<note>", &format!("{grace}<note>"), 1);
    let without = joint_json(&plain, Model::default(), 16, false).unwrap();
    let with = joint_json(&graced, Model::default(), 16, false).unwrap();
    assert!(!without.contains("grace_notes_skipped"));
    assert!(with.contains(r#""grace_notes_skipped":1"#), "{with}");
    // The same hands and fingers for the notes with a duration.
    assert_eq!(joint_hands(&with), joint_hands(&without));
}

/// The right hand holds E4 while the left hand strikes a chord under it, then
/// runs up to E5 with the chord still held. Plain beams of 1 to 128 are filled
/// with ways of holding the chord in the right hand, which cannot reach E5.
#[cfg(test)]
fn held_chord_under_run() -> String {
    let n = |step: &str, alter: i32, octave: i32, duration: i32, staff: i32, chord: bool| {
        let alter = if alter != 0 {
            format!("<alter>{alter}</alter>")
        } else {
            String::new()
        };
        let chord = if chord { "<chord/>" } else { "" };
        format!("<note>{chord}<pitch><step>{step}</step>{alter}<octave>{octave}</octave></pitch><duration>{duration}</duration><voice>{staff}</voice><staff>{staff}</staff></note>")
    };
    let rest = |duration: i32, staff: i32| {
        format!("<note><rest/><duration>{duration}</duration><voice>{staff}</voice><staff>{staff}</staff></note>")
    };
    let right = [
        n("E", 0, 4, 36, 1, false),
        n("D", 1, 4, 3, 1, false),
        n("E", 0, 4, 3, 1, false),
        n("G", 0, 4, 3, 1, false),
        n("C", 0, 5, 3, 1, false),
        n("E", 0, 5, 12, 1, false),
        rest(6, 1),
        n("E", 0, 5, 6, 1, false),
    ]
    .concat();
    let left = [
        rest(24, 2),
        n("E", 0, 3, 26, 2, false),
        n("G", 0, 3, 26, 2, true),
        n("C", 0, 4, 26, 2, true),
        rest(22, 2),
    ]
    .concat();
    format!(
        r#"<score-partwise><part id="P"><measure number="1"><attributes><divisions>24</divisions><staves>2</staves></attributes>{right}<backup><duration>72</duration></backup>{left}</measure></part></score-partwise>"#
    )
}

/// The right hand ends bar 1 on E4 tied into an E4, A4, C5 chord. Only a right
/// thumb or index on the first E4 leaves fingers for A4 and C5; a beam of 16
/// holds E4 with other fingers only.
#[cfg(test)]
fn tie_into_chord() -> String {
    tie_into(false)
}

/// As `tie_into_chord`, with E5 on top of the chord: only the thumb on the
/// first E4 leaves fingers for the rest, and even a beam of 128 loses it.
#[cfg(test)]
fn tie_into_wide_chord() -> String {
    tie_into(true)
}

#[cfg(test)]
fn tie_into(wide: bool) -> String {
    let n = |step: &str, alter: i32, octave: i32, duration: i32, staff: i32, extra: &str| {
        let alter = if alter != 0 {
            format!("<alter>{alter}</alter>")
        } else {
            String::new()
        };
        let chord = if extra == "chord" { "<chord/>" } else { "" };
        let tie = match extra {
            "start" | "stop" => format!(r#"<tie type="{extra}"/>"#),
            _ => String::new(),
        };
        format!("<note>{chord}<pitch><step>{step}</step>{alter}<octave>{octave}</octave></pitch><duration>{duration}</duration>{tie}<voice>{staff}</voice><staff>{staff}</staff></note>")
    };
    let chord = |first: &str| {
        let top = if wide {
            n("E", 0, 5, 4, 1, "chord")
        } else {
            String::new()
        };
        n("E", 0, 4, 4, 1, first)
            + &n("A", 0, 4, 4, 1, "chord")
            + &n("C", 0, 5, 4, 1, "chord")
            + &top
    };
    let octave = |step: &str, alter: i32, duration: i32| {
        n(step, alter, 2, duration, 2, "") + &n(step, alter, 3, duration, 2, "chord")
    };
    let first = n("D", 1, 4, 4, 1, "") + &n("E", 0, 4, 4, 1, "") + &n("E", 0, 4, 4, 1, "start");
    let left = octave("A", 0, 4) + &octave("G", 1, 4) + &octave("G", 1, 4);
    let second = chord("stop") + &chord("") + &chord("");
    let below = octave("A", 0, 8) + &n("C", 0, 3, 4, 2, "");
    format!(
        r#"<score-partwise><part id="P"><measure number="1"><attributes><divisions>4</divisions><staves>2</staves></attributes>{first}<backup><duration>12</duration></backup>{left}</measure><measure number="2">{second}<backup><duration>12</duration></backup>{below}</measure></part></score-partwise>"#
    )
}

#[test]
fn exhausted_beam_retry_keeps_each_finger_on_a_held_key() {
    let json = joint_output(
        &tie_into_chord(),
        Model::default(),
        16,
        false,
        false,
        20,
        false,
    )
    .unwrap();
    assert!(json.contains(r#""diverse_beam":16,"#), "{json}");
    let fingers: Vec<(i64, i64)> = json
        .split(r#""pitch":"#)
        .skip(1)
        .map(|row| {
            let pitch = row[..row.find(',').unwrap()].parse().unwrap();
            let finger = row.split(r#""finger":"#).nth(1).unwrap();
            (pitch, finger[..finger.find('}').unwrap()].parse().unwrap())
        })
        .collect();
    // The tied E4 (the third note) takes the thumb or index; A4 and C5 lie above it.
    let tied = fingers[2];
    assert_eq!(tied.0, 64);
    assert!(tied.1 <= 2, "{fingers:?}");
}

#[test]
fn exhausted_beam_retries_keeping_each_way_to_hold_the_keys() {
    let input = held_chord_under_run();
    let run =
        |width, adaptive| joint_output(&input, Model::default(), width, false, false, 20, adaptive);
    for width in [2, 16] {
        let json = run(width, false).unwrap();
        assert!(
            json.contains(&format!(r#""diverse_beam":{width},"#)),
            "{json}"
        );
        assert!(
            json.contains(&format!(r#""attempted_beams":[{width}]"#)),
            "{json}"
        );
        // The written hands: the run in the right hand, the chord in the left.
        let hands: Vec<_> = joint_hands(&json).into_iter().map(|(_, h)| h).collect();
        assert_eq!(
            hands,
            ["right"; 7]
                .into_iter()
                .chain(["left"; 3])
                .collect::<Vec<_>>()
        );
        assert!(json.contains(r#""inverted_key_pairs":0,"#), "{json}");
        assert!(
            json.contains(r#""finger_overlap_pairs":0,"finger_overlap_ticks":[]"#),
            "{json}"
        );
    }
    // Beams of 1 and 128 find it as they are, so nothing is retried or reported.
    for width in [1, 128] {
        assert!(
            !run(width, false).unwrap().contains("diverse_beam"),
            "{width}"
        );
    }
    // --adaptive-beam widens first and retries only after the widest beam.
    let adaptive = run(16, true).unwrap();
    assert!(
        adaptive.contains(r#""attempted_beams":[16, 32],"#),
        "{adaptive}"
    );
    assert!(!adaptive.contains("diverse_beam"), "{adaptive}");
}

#[test]
fn adaptive_beam_retries_keeping_holdings_after_the_widest_beam() {
    let run = |width, adaptive| {
        joint_output(
            &tie_into_wide_chord(),
            Model::default(),
            width,
            false,
            false,
            20,
            adaptive,
        )
    };
    // A plain beam of 128 loses the thumb on E4, so 128 alone retries too.
    assert!(run(128, false).unwrap().contains(r#""diverse_beam":128,"#));
    // --adaptive-beam widens to 128, then finds it with 16 kept by holdings.
    let json = run(16, true).unwrap();
    assert!(
        json.contains(r#""attempted_beams":[16, 32, 64, 128],"#),
        "{json}"
    );
    assert!(json.contains(r#""diverse_beam":16,"#), "{json}");
}

/// C8 and A0 held by the two hands while C4 is struck: no hand can reach it,
/// though C4 alone is playable.
#[cfg(test)]
const HANDS_HELD_APART: &str = r#"<score-partwise><part id="P"><measure number="1"><attributes><divisions>1</divisions><staves>2</staves></attributes><note><pitch><step>C</step><octave>8</octave></pitch><duration>2</duration><voice>1</voice><staff>1</staff></note><backup><duration>2</duration></backup><note><pitch><step>A</step><octave>0</octave></pitch><duration>2</duration><voice>2</voice><staff>2</staff></note><backup><duration>1</duration></backup><note><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration><voice>3</voice><staff>2</staff></note></measure></part></score-partwise>"#;

// Ten notes of C. P. E. Bach H.186 held 80 ms past their written ends, at 480
// ticks a quarter: at tick 480 neither hand reaches what it must without letting go.
#[cfg(test)]
fn held_into_a_leap() -> Vec<Note> {
    [
        (53, 0, 240),
        (56, 0, 317),
        (85, 0, 137),
        (83, 60, 317),
        (81, 240, 377),
        (53, 240, 557),
        (61, 240, 557),
        (80, 300, 557),
        (85, 480, 677),
        (45, 480, 1037),
    ]
    .map(|(p, on, off)| Note { p, on, off })
    .to_vec()
}

#[test]
fn letting_go_stops_at_a_resource_limit_and_names_the_widths_it_tried() {
    let clock = bem::Clock {
        divisions: 480,
        ..bem::Clock::default()
    };
    let run = |model: &Model, hands: &[Option<usize>], adaptive| {
        let mut notes = held_into_a_leap();
        let mut tried = vec![];
        let result = search_releasing(
            &mut notes,
            &[None; 10],
            hands,
            &clock,
            model,
            16,
            20,
            adaptive,
            &mut tried,
        );
        (result.map(|(_, w, text)| (w, text.len())), tried, notes)
    };
    let free = [None; 10];
    let (found, tried, notes) = run(&Model::default(), &free, true);
    assert_eq!((found, tried), (Ok((16, 2)), vec![16]));
    assert_eq!((notes[5].off, notes[6].off, notes[7].off), (480, 480, 557));
    // Out of transitions at the first width: the next is not tried.
    let short = Model {
        joint_budget: Some(500),
        ..Default::default()
    };
    let (found, tried, notes) = run(&short, &free, true);
    assert!(
        matches!(found, Err(bem::joint::Failure::TransitionLimit { .. })),
        "{found:?}"
    );
    assert_eq!(tried, [16]);
    assert_eq!(notes, held_into_a_leap());
    // Blocked at every width, with 45 and 85 both pinned to the right hand.
    let mut hands = free;
    hands[8] = Some(0);
    hands[9] = Some(0);
    let (found, tried, _) = run(&Model::default(), &hands, true);
    assert_eq!(
        found,
        Err(bem::joint::Failure::BeamExhausted {
            tick: 480,
            pitches: vec![45, 85]
        })
    );
    assert_eq!(tried, [16, 64]);
    let (_, tried, _) = run(&Model::default(), &hands, false);
    assert_eq!(tried, [16]);
}

#[cfg(test)]
fn midi_of(notes: &[Note]) -> Vec<u8> {
    let mut events: Vec<_> = notes
        .iter()
        .flat_map(|n| {
            [
                (n.on, 1, 0x90u8, n.p as u8, 64u8),
                (n.off, 0, 0x80, n.p as u8, 0),
            ]
        })
        .collect();
    events.sort();
    let mut track = vec![];
    let mut last = 0;
    for (at, _, status, p, v) in events {
        let mut delta = (at - last) as u32;
        let mut bytes = vec![(delta & 0x7f) as u8];
        delta >>= 7;
        while delta > 0 {
            bytes.insert(0, (delta & 0x7f) as u8 | 0x80);
            delta >>= 7;
        }
        track.extend(bytes);
        track.extend([status, p, v]);
        last = at;
    }
    track.extend([0, 0xff, 0x2f, 0]);
    let mut file = b"MThd\x00\x00\x00\x06\x00\x00\x00\x01\x01\xe0MTrk".to_vec();
    file.extend((track.len() as u32).to_be_bytes());
    file.extend(track);
    file
}

#[test]
fn a_retry_that_also_runs_out_names_every_beam_it_tried() {
    let run = |adaptive| {
        joint_output(
            HANDS_HELD_APART,
            Model::default(),
            16,
            false,
            false,
            20,
            adaptive,
        )
        .unwrap_err()
    };
    let fixed = run(false);
    assert!(
        fixed.contains("BeamExhausted { tick: 1, pitches: [60] }; attempted beams [16], then 16 keeping each way to hold the keys"),
        "{fixed}"
    );
    let adaptive = run(true);
    assert!(
        adaptive.contains(
            "attempted beams [16, 32, 64, 128], then 16 keeping each way to hold the keys"
        ),
        "{adaptive}"
    );
}

#[test]
fn a_resource_limit_stops_the_search_without_a_retry() {
    let run = |budget, adaptive| {
        let model = Model {
            joint_budget: Some(budget),
            ..Default::default()
        };
        joint_output(
            &tie_into_wide_chord(),
            model,
            16,
            false,
            false,
            20,
            adaptive,
        )
        .unwrap_err()
    };
    // Out of transitions on the first beam: nothing is retried.
    let first = run(40_000, false);
    assert!(
        first.contains("TransitionLimit { tick: 12 }; attempted beams [16]")
            && !first.contains("keeping"),
        "{first}"
    );
    // The plain beam runs out of states, then the retry runs out of transitions.
    let retry = run(60_000, false);
    assert!(
        retry.contains("TransitionLimit { tick: 20 }; attempted beams [16], then 16 keeping each way to hold the keys"),
        "{retry}"
    );
    // --adaptive-beam stops at the beam that ran out of transitions.
    let adaptive = run(80_000, true);
    assert!(
        adaptive.contains("TransitionLimit { tick: 12 }; attempted beams [16, 32]")
            && !adaptive.contains("keeping"),
        "{adaptive}"
    );
}

#[test]
fn adaptive_beam_retries_keeping_holdings_after_a_resource_limit() {
    let run = |budget| {
        let model = Model {
            joint_budget: Some(budget),
            adaptive_refine: true,
            ..Default::default()
        };
        joint_output(&tie_into_chord(), model, 16, false, false, 20, true)
    };
    // Beam 32 runs out of transitions; the wider beams are skipped and the
    // retry at 16 that keeps each way to hold the keys solves it.
    let json = run(50_000).unwrap();
    assert!(
        json.contains(r#""diverse_beam":16,"#)
            && json.contains(r#""beam":16,"attempted_beams":[16, 32],"#)
            && !json.contains("compared_beam"),
        "{json}"
    );
}

#[test]
fn adaptive_beam_keeps_the_cheaper_of_its_first_solve_and_beam_128() {
    let run = |budget: Option<usize>| {
        let model = Model {
            joint_budget: budget,
            adaptive_refine: true,
            ..Default::default()
        };
        joint_output(&held_chord_under_run(), model, 16, false, false, 20, true).unwrap()
    };
    // Beam 32 solves it and beam 128 finds a cheaper path, which is used.
    let wider = run(None);
    assert!(
        wider.contains(r#""compared_beam":128,"compared_beam_result":"cheaper","#)
            && wider.contains(r#""beam":128,"attempted_beams":[16, 32],"#),
        "{wider}"
    );
    // When beam 128 stops, the first solve stands.
    let stopped = run(Some(10_000));
    assert!(
        stopped.contains(r#""compared_beam":128,"compared_beam_result":"stopped","#)
            && stopped.contains(r#""beam":32,"attempted_beams":[16, 32],"#),
        "{stopped}"
    );
    // A score that beam 16 already solves at its best keeps that path.
    let xml = one_measure(&(pinned_note("C", 4, false, None) + &pinned_note("E", 4, false, None)));
    let same = joint_output(
        &xml,
        Model {
            adaptive_refine: true,
            ..Default::default()
        },
        16,
        false,
        false,
        20,
        true,
    )
    .unwrap();
    assert!(
        same.contains(r#""compared_beam":128,"compared_beam_result":"not_cheaper","#)
            && same.contains(r#""beam":16,"#),
        "{same}"
    );
}

#[test]
fn hand_pin_on_a_grace_note_is_an_error() {
    let grace = format!("<note><grace/><pitch><step>D</step><octave>4</octave></pitch><notations><technical><other-technical>{HAND_PIN}left</other-technical></technical></notations></note>");
    let xml = one_measure(&format!("{grace}{}", pinned_note("C", 4, false, None)));
    let error = joint_json(&xml, Model::default(), 16, false).unwrap_err();
    assert!(error.contains("装飾音"), "{error}");
}

#[test]
fn auto_hands_keeps_pinned_hands() {
    // Without a pin the search gives C4 to the right hand; a pin moves it.
    let notes = |pin| {
        one_measure(
            &[
                pinned_note("C", 4, false, pin),
                pinned_note("E", 4, false, None),
                pinned_note("G", 4, false, None),
            ]
            .concat(),
        )
    };
    let free = joint_json(&notes(None), Model::default(), 16, false).unwrap();
    assert_eq!(joint_hands(&free)[0], (60, "right".into()));
    let pinned = joint_json(&notes(Some("left")), Model::default(), 16, false).unwrap();
    assert_eq!(joint_hands(&pinned)[0], (60, "left".into()));
    // Other modes reject the pin instead of ignoring it.
    let error = generate_quiet(&notes(Some("left")), false, None, Model::default()).unwrap_err();
    assert!(error.contains("--auto-hands でのみ"), "{error}");
}

#[test]
fn pinned_hands_that_cannot_play_name_the_pin() {
    // C1 and D5 fit only when split; pinning both to the right hand cannot.
    let chord = |pin| {
        one_measure(
            &[
                pinned_note("C", 1, false, pin),
                pinned_note("D", 5, true, pin),
            ]
            .concat(),
        )
    };
    assert!(joint_json(&chord(None), Model::default(), 16, false).is_ok());
    let error = joint_json(&chord(Some("right")), Model::default(), 16, false).unwrap_err();
    assert!(
        error.starts_with(
            "両手: 小節 3 の C1, D5 で止まりました。手の指定（bcno-apf:hand-pin）を守る分け方では"
        ),
        "{error}"
    );
    // The same key at the same time, pinned to both hands, conflicts.
    let both = one_measure(
        &[
            pinned_note("C", 4, false, Some("left")),
            "<backup><duration>4</duration></backup>".to_string(),
            pinned_note("C", 4, false, Some("right")),
        ]
        .concat(),
    );
    let error = joint_json(&both, Model::default(), 16, false).unwrap_err();
    assert!(error.contains("左右別々の手が指定"), "{error}");
}

#[cfg(test)]
fn tied_pin_score(start_pin: Option<&str>, stop_pin: Option<&str>) -> String {
    let pin = |hand: Option<&str>| {
        hand.map_or(String::new(), |hand| {
            format!("<other-technical>{HAND_PIN}{hand}</other-technical>")
        })
    };
    format!(
        r#"<score-partwise><part id="P"><measure number="1"><attributes><divisions>4</divisions></attributes><note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><tie type="start"/><notations><tied type="start"/><technical>{}</technical></notations></note></measure><measure number="2"><note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><tie type="stop"/><notations><tied type="stop"/><technical>{}</technical></notations></note><note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration></note></measure></part></score-partwise>"#,
        pin(start_pin),
        pin(stop_pin)
    )
}

#[test]
fn hand_pins_off_attacks_are_rejected() {
    // A pin on the first note of a tie applies; on its continuation it would
    // be dropped, so any pin there, valid or not, is an error.
    let ok = joint_json(
        &tied_pin_score(Some("left"), None),
        Model::default(),
        16,
        false,
    )
    .unwrap();
    assert_eq!(joint_hands(&ok)[0], (60, "left".into()));
    for stop in ["left", "right", "both"] {
        let error = joint_json(
            &tied_pin_score(Some("left"), Some(stop)),
            Model::default(),
            16,
            false,
        )
        .unwrap_err();
        assert!(error.contains("bcno-apf:hand-pin"), "{stop}: {error}");
    }
    // A pin on a rest is also an error.
    let rest = one_measure(&format!(
        "<note><rest/><duration>4</duration><notations><technical><other-technical>{HAND_PIN}left</other-technical></technical></notations></note>{}",
        pinned_note("C", 4, false, None)
    ));
    let error = joint_json(&rest, Model::default(), 16, false).unwrap_err();
    assert!(error.contains("打鍵する音に書いて"), "{error}");
}

#[test]
fn conflicting_pins_are_found_before_chord_rolls() {
    // Two voices strike C4 together with opposite pins; one C4 is in a chord
    // rolled downward, which --repair-score delays. The conflict is still
    // found at the notated onset.
    let arpeggio = r#"<notations><arpeggiate direction="down"/></notations>"#;
    let xml = one_measure(&format!(
        "<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration>{arpeggio}<notations><technical><other-technical>{HAND_PIN}left</other-technical></technical></notations></note>{}<backup><duration>4</duration></backup>{}",
        pinned_note("E", 4, true, None),
        pinned_note("C", 4, false, Some("right"))
    ));
    let model = Model {
        repair_score: true,
        ..Model::default()
    };
    let error = joint_json(&xml, model, 16, false).unwrap_err();
    assert!(error.contains("左右別々の手が指定"), "{error}");
}

#[test]
fn pins_hold_with_history_adaptive_and_score_output() {
    let notes = one_measure(
        &[
            pinned_note("C", 4, false, Some("left")),
            pinned_note("E", 4, false, None),
            pinned_note("G", 4, false, None),
            pinned_note("C", 5, false, None),
        ]
        .concat(),
    );
    // Learned refingering keeps the searched hands.
    let line: Vec<Note> = [60, 62, 64, 65, 67, 65, 64, 62, 60]
        .iter()
        .enumerate()
        .map(|(i, &p)| Note {
            p,
            on: i as i32,
            off: i as i32 + 1,
        })
        .collect();
    let mut counts = bem::history::Counts::default();
    counts
        .add(&line, &[0, 1, 2, 3, 4, 3, 2, 1, 0].map(Some))
        .unwrap();
    let learned: &'static bem::history::Learned = Box::leak(Box::new(
        bem::history::Learned::History(counts.fit().unwrap()),
    ));
    let model = Model {
        history: Some(learned),
        ..Model::default()
    };
    let json = joint_json(&notes, model, 16, false).unwrap();
    assert_eq!(joint_hands(&json)[0], (60, "left".into()));
    // The adaptive beam keeps them.
    let json = joint_output(&notes, Model::default(), 16, false, false, 0, true).unwrap();
    assert_eq!(joint_hands(&json)[0], (60, "left".into()));
    // Score output keeps the author's pin beside the hand it wrote.
    let xml = joint_output(&notes, Model::default(), 16, false, true, 0, false).unwrap();
    let first = &xml[..xml.find("</note>").unwrap()];
    assert!(first.contains(&format!("{HAND_PIN}left")), "{first}");
    assert!(first.contains("bcno-apf:hand=left"), "{first}");
    // Running again on that output is refused, as for any marked output.
    assert!(joint_output(&xml, Model::default(), 16, false, true, 0, false).is_err());
}

#[cfg(target_arch = "wasm32")]
fn playback_envelope(
    xml: &str,
    clock: &bem::Clock,
    notes: impl Iterator<Item = (Note, usize, usize)>,
) -> String {
    use std::fmt::Write;
    let mut escaped = String::new();
    for c in xml.chars() {
        match c {
            '"' => escaped.push_str("\\\""),
            '\\' => escaped.push_str("\\\\"),
            c if c <= '\u{1f}' => {
                write!(escaped, "\\u{:04x}", c as u32).unwrap();
            }
            c => escaped.push(c),
        }
    }
    let rows = notes
        .map(|(n, h, f)| {
            format!(
                r#"{{"pitch":{},"onset_tick":{},"physical_end_tick":{},"hand":"{}","finger":{}}}"#,
                n.p,
                n.on,
                n.off,
                ["right", "left"][h],
                f + 1
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    let changes = clock
        .changes
        .iter()
        .map(|(t, b)| format!("[{t},{b}]"))
        .collect::<Vec<_>>()
        .join(",");
    let bpm = clock
        .override_bpm
        .map_or("null".to_owned(), |b| b.to_string());
    format!(
        r#"{{"xml":"{escaped}","plan":{{"schema":"joint-attack-v1","status":"feasible","divisions":{},"default_bpm":120,"override_bpm":{bpm},"tempo_changes":[{changes}],"notes":[{rows}]}}}}"#,
        clock.divisions.max(1)
    )
}

// The browser solves MIDI as the CLI does with --auto-hands and without --strict:
// held notes that block every search are let go (#333).
#[cfg_attr(not(any(test, target_arch = "wasm32")), allow(dead_code))]
fn browser_midi_model(model: Model) -> Model {
    Model {
        release_blocked: true,
        ..model
    }
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn browser_generate(
    input: &[u8],
    format: u32,
    mode: u32,
    history: &'static bem::history::Learned,
) -> Result<String> {
    if input.len() > 4 * 1024 * 1024 {
        return Err("Browser input exceeds 4 MiB".into());
    }
    let playback = mode & 256 != 0;
    let midi_options = mode & (512 | 1024 | 2048);
    let mode = mode & !(256 | 512 | 1024 | 2048);
    if format != 2 && midi_options != 0 {
        return Err("MIDI options require MIDI input".into());
    }
    let model = Model {
        browser_playback: playback,
        history: Some(history),
        relaxed: true,
        two_parts: mode == 2,
        ..Default::default()
    };
    if format == 2 {
        if mode != 1 {
            return Err("MIDI requires automatic hands".into());
        }
        return midi::browser_joint(input, browser_midi_model(model), midi_options);
    }
    let xml = match format {
        0 => std::str::from_utf8(input)
            .map_err(|e| e.to_string())?
            .to_owned(),
        1 => mxl::browser_decode(input)?,
        _ => return Err("Unknown input format".into()),
    };
    if xml.len() > 8 * 1024 * 1024 {
        return Err("Browser XML exceeds 8 MiB".into());
    }
    let doc = parse_xml(&xml)?;
    if doc.descendants().filter(|n| n.has_tag_name("note")).count() > 4096 {
        return Err("Browser limit: 4096 note elements".into());
    }
    match mode {
        0 | 2 => {
            let mut report = RelaxationReport::default();
            if playback {
                report.playback = Some(Vec::new());
            }
            let (xml, _) = generate(&xml, false, Some(16), model, &mut report)?;
            if playback {
                Ok(playback_envelope(
                    &xml,
                    report
                        .playback_clock
                        .as_ref()
                        .ok_or("Missing playback clock")?,
                    report.playback.unwrap_or_default().into_iter(),
                ))
            } else {
                Ok(xml)
            }
        }
        1 => joint_output(&xml, model, 16, false, true, DEFAULT_CROSS_WEIGHT, false),
        _ => Err("Unknown hand mode".into()),
    }
}
