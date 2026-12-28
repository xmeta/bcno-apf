//! MIDI-to-hand-motion prediction (IK) using the SKY-Piano model, and
//! upper-body motion prediction using the MOSA model (`--body`).
//!
//! Model file layout (text, whitespace separated):
//!   SKY-MOTION-1
//!   keyx A B                key centre x(pitch) = A * pitch + B in mm
//!   hand L | hand R         per hand:
//!     contact 5*2           fingertip contact offset (y, z) from the finger base, finger 1..5
//!     mu F, sd F            feature normalization (77)
//!     ymu O, ysd O          target normalization (18 = wrist + 5 finger bases)
//!     w1 H*F, b1 H          layer 1 (row major out x in)
//!     w2 H*H, b2 H          layer 2
//!     w3 O*H, b3 O          layer 3
//!     lens 5*3              finger bone lengths (finger 1..5)
//!     rest 5*3*3            rest offsets from finger base to P, D, F (mm)
//!   end
//!
//! Upper-body model (`--body`, MOSA piano dataset) file layout:
//!   MOSA-BODY-1
//!   keyx A B                key centre x(pitch) = A * pitch + B in mm
//!   mu F, sd F              feature normalization (41)
//!   ymu O, ysd O            target normalization (54 = 18 markers * xyz)
//!   w1 H*F, b1 H, w2 H*H, b2 H, w3 O*H, b3 O
//!   end
//!   Targets are in the keyboard frame defined by the four MOSA piano markers
//!   (same axes as the SKY-Piano keyboard frame used by the hand model).
use super::midi;
use crate::{bem, Note as BemNote};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};

const FPS_DEFAULT: f64 = 120.0;
const FEATS: usize = 77;
const HIDDEN: usize = 256;
const OUT: usize = 18;
const MARKERS: [&str; 21] = [
    "Wrist", "TC", "TM", "TD", "TF", "IM", "IP", "ID", "IF", "MM", "MP", "MD", "MF", "RM", "RP",
    "RD", "RF", "LM", "LP", "LD", "LF",
];
const HELP: &str = "bcno-apf motion INPUT.{mid,midi,xml,musicxml,mxl} OUTPUT.csv [--model FILE] [--body [--body-model FILE] [--body-pose FILE.csv]] [--split-midi N | --left] [--bpm N] [--fps N] [--beam N] [--notes-json FILE]\nbcno-apf motion FINGERING.csv OUTPUT.csv --fingering [--model FILE] [--body [--body-model FILE] [--body-pose FILE.csv]] [--fps N]\n  MIDI または MusicXML/MXL の音符と運指から手と指の IK モーションを予測し、\n  120 Hz の CSV に書きます。出力は keyboard frame の 21 マーカー×両手（x,y,z mm）。\n  出力先は新規ファイル。--model 省略時は同梱の models/sky-motion.model を使います。\n  既定は BEM-1 の両手同時探索（自動の手・指の割り当て）。--split-midi N は閾値で\n  手を固定し、--left は左手単独譜用です。MusicXML/MXL では音符を楽譜から読み、\n  テンポは sound tempo（--bpm で固定）を使います。--fingering は SKY-Piano の\n  fingering.csv(.gz) と同じ列（onset,offset,pitch,hand,finger）を使います。\n  --body を付けると、肩・肘・手首・手・胴・頭の18マーカー（MOSA モデル）も\n  同じ keyboard frame で追記します。--body-model FILE でモデルを差し替えます。\n  --body-pose FILE.csv で奏者の基準姿勢を渡すと、モデルの平均姿勢の代わりに\n  その姿勢を使います。CSV には18マーカーの x,y,z 列が必要で、複数行の平均を使います。
  --body-auto を付けると、MIDI の音符統計から奏者の基準姿勢を自動推定します（実験的）。
  --notes-json FILE を付けると、モーションに使った音符（秒の開始・終了、音高、強さ、手、指）を
  新規の JSON ファイルに書きます。";
const MODEL: &str = include_str!("../../models/sky-motion.model");
const BODY_FEATS: usize = 41;
const BODY_OUT: usize = 54;
const BODY_MARKERS: [&str; 18] = [
    "RFHD", "LFHD", "RBHD", "LBHD", "C7", "T10", "CLAV", "STRN", "RSHO", "RELB", "RWRA", "RWRB",
    "RFIN", "LSHO", "LELB", "LWRA", "LWRB", "LFIN",
];
const BODY_MODEL: &str = include_str!("../../models/mosa-body.model");
const AUTO_POSE_MEAN: [f64; 8] = [
    1075.7316176470588,
    143.7596035001398,
    34.544117647058826,
    88.63970588235294,
    64.14283491374329,
    10.939696206470373,
    0.44633614344883277,
    7.682740431553642,
];
const AUTO_POSE_STD: [f64; 8] = [
    443.2111492549053,
    42.79947911858732,
    5.093057048944785,
    6.935281488538114,
    2.8013534244909173,
    1.6787594254496339,
    0.11158585874806082,
    2.8572672405899353,
];
const AUTO_POSE_COEF: [f64; 432] = [
    -0.13733748151062528,
    0.014842423445862726,
    0.15695398834360877,
    -0.14486985437941483,
    0.1278729321500272,
    0.13833099452240005,
    -0.06741751796878358,
    0.10265087694587532,
    -0.09889859825641537,
    -0.13949894189067324,
    0.18191175846163782,
    -0.14734551325982578,
    -0.30113164745710047,
    -0.23199023232296714,
    0.046958472669185104,
    -0.09905331447973768,
    -0.21991959170407438,
    0.053688241399014056,
    -0.1717656417437597,
    0.07125354273950231,
    -0.16379034902343864,
    -0.2536581538632161,
    -0.13431380850180674,
    -0.021246589027329166,
    -0.16200135533423962,
    -0.14717586036089123,
    -0.12762564390015754,
    -0.13795211882164943,
    -0.09695741429647654,
    -0.12796970770151597,
    0.11406439871850226,
    0.12050992267506405,
    -0.0955596220072883,
    0.19759471233006834,
    0.07233136867143264,
    -0.14482552284243422,
    0.21354027287767366,
    0.1721264658382496,
    0.013090928180817828,
    -0.14887570041392495,
    -0.21933419111874802,
    -0.0892560352315294,
    -0.4377601079182583,
    -0.3877773259894127,
    -0.07646809657226801,
    -1.0119505379310574,
    -0.2035257357211558,
    0.06655152340758423,
    -0.9272816583179271,
    -0.22447348892145097,
    0.023667809191103367,
    -1.0309739611543194,
    -0.04587472785370078,
    0.1337375993074028,
    0.034120694495627366,
    0.07834702147537266,
    -0.09251189602421694,
    0.023956308505320222,
    -0.00940859130515241,
    -0.07473381930794881,
    -0.049368807819421594,
    -0.020934842431973657,
    0.03385473464340775,
    -0.01891166670143252,
    -0.08461674268760146,
    0.06993748405443821,
    0.0876683793430199,
    0.19165437441273805,
    -0.03196783077798278,
    -0.025672515991966842,
    0.21096563797544815,
    -0.04747941420811118,
    0.031897593871605345,
    -0.004706145639749526,
    0.10158907343457486,
    0.08083078583762526,
    0.13370994185752902,
    0.010785927463622912,
    0.01494133914589671,
    0.12767485070541504,
    0.052902665720929165,
    -0.01778661802197526,
    0.09272696827868973,
    0.05539415851437198,
    -0.20304418730587506,
    -0.05907748964016474,
    0.06691071692701836,
    -0.2547442648603987,
    -0.03002127780001808,
    0.09275996354971437,
    -0.26246893552887385,
    -0.07838673139086803,
    0.023174416176932992,
    0.014672697655821004,
    0.2188517376770011,
    0.04359491539919035,
    0.22263621526830968,
    0.26120336411835554,
    0.015287167648845393,
    0.6465853895242211,
    0.05866882090285546,
    -0.028406385908785303,
    0.6012241871207314,
    0.10711983037042953,
    -0.019842750871411116,
    0.7040690828750628,
    -0.04183334841832011,
    -0.06259859865115748,
    0.0948574772391226,
    0.09416653782425327,
    -0.035805765293466386,
    0.0929722168939069,
    0.07164156017407697,
    -0.023968059129797003,
    0.06249693277496445,
    0.08050661255310136,
    -0.021160824196284764,
    0.10240862840818625,
    0.07067110534549753,
    -0.005902560104806158,
    0.07673686270550993,
    0.09499937537647718,
    -0.0015043354517253994,
    0.0521809731840946,
    0.10831339634124315,
    0.006815475731336733,
    0.1139608394712072,
    0.15420255517138906,
    -0.02894535676384903,
    0.09529262692819566,
    0.10367120838896375,
    -0.009015914279827194,
    0.08907443794687574,
    0.06651347442629259,
    -0.0032735924473417865,
    -0.000882611056063396,
    0.1318165812723918,
    0.00987417619312202,
    -0.14550145003671652,
    0.046105800108923296,
    0.05548069293726951,
    -0.15644989543107776,
    0.08494514691007718,
    0.03734814590475544,
    -0.16247107518298504,
    0.07174559738214621,
    0.020632103474973334,
    0.1171798768991837,
    0.198950037591507,
    -0.04844471423377721,
    0.2734925914707056,
    0.3016195048710252,
    -0.09132127808178618,
    0.42144070547835205,
    0.13555785339983284,
    -0.03161775686931229,
    0.43986082366578527,
    0.19314451173571243,
    -0.04966761170631556,
    0.5085223261098433,
    0.13985563019138278,
    -0.005352289658229823,
    -0.0951016556417709,
    -0.04986872243624143,
    0.059267481430758676,
    -0.08760118016483942,
    -0.03635938316024365,
    0.04037866274939659,
    -0.08419549706722756,
    -0.03560411537364637,
    0.0828261845424305,
    -0.08578501732298292,
    -0.02050695467909203,
    0.06925286216719662,
    -0.0771133919181445,
    -0.03429702628337038,
    0.04322703002980282,
    -0.07261050902759177,
    -0.01477298986842498,
    -0.031102121386343582,
    -0.1066886982906824,
    -0.18438965537724453,
    0.13102379477189438,
    -0.06835263606351065,
    -0.0873999401005473,
    0.056236230118602876,
    -0.09758505247830668,
    -0.027357501710530675,
    0.0662173359346368,
    0.05967500866447054,
    -0.12060005999630131,
    0.01836220049300876,
    0.14235350142500372,
    -0.08000092863250542,
    -0.02596558203718318,
    0.13008645529650853,
    -0.09054515807670234,
    -0.043015114596846565,
    0.12959361304450956,
    -0.10018234138354341,
    -0.054777290623075604,
    -0.11127776156299193,
    -0.12135647707131873,
    0.09578922028054104,
    -0.28061523482207157,
    -0.23053252184736409,
    0.09427336353221304,
    -0.3849542899245438,
    -0.12713456011514743,
    0.027167527173933715,
    -0.40762389495759577,
    -0.15795610556055045,
    0.014972106030616245,
    -0.4402702720246371,
    -0.1416199761891296,
    -0.03451878295359027,
    -0.22581717267300228,
    -0.05950369440958565,
    0.01113407101592996,
    -0.2312243323696071,
    -0.04519744722423548,
    -6.867092162222476e-05,
    -0.21887588945990594,
    -0.055809880734258376,
    -0.03326377944234091,
    -0.27697232697256285,
    -0.06395396139767556,
    -0.05640473679927933,
    -0.2644067830667439,
    -0.0915472839964715,
    -0.023769314253518393,
    -0.15246313213806845,
    -0.1297596652057101,
    0.021933578708222913,
    -0.29026407582373104,
    0.03351055165516806,
    -0.0990997589794376,
    -0.2646133314485497,
    -0.04444286746609032,
    -0.04252471225001947,
    -0.2552561095256127,
    0.021805159401166136,
    -0.08768228902199349,
    -0.5279934727470783,
    0.18753048178930165,
    -0.008505553948144798,
    -0.6703089753287264,
    0.09971801232351851,
    -0.05653316026329143,
    -0.6734162581725858,
    0.1252035751872327,
    -0.0009247367356590352,
    -0.678754283163447,
    0.12624452382401177,
    0.03198562586741077,
    -0.250995384984075,
    -0.17420942951721402,
    -0.02536322694973785,
    -0.42510649000491035,
    -0.2028824376812159,
    -0.034594464131151643,
    -0.7048431957232354,
    -0.0042096619208868095,
    0.03776010159804235,
    -0.721104497478457,
    -0.07988826640820419,
    0.03434096500029896,
    -0.7845436983087006,
    0.010753526622771813,
    0.059455172018324176,
    0.07888292799320928,
    0.004803886179055758,
    -0.07542850486891016,
    0.07266161610842187,
    -0.023956153302532836,
    -0.058205909053613725,
    0.10177765852480868,
    -0.0060392148100008505,
    -0.05200685218730859,
    0.06750970260833189,
    -0.046333049491621994,
    -0.04408665905424717,
    0.07032253964992076,
    -0.017385556451306818,
    -0.02373005404068767,
    0.07572048195178932,
    0.06492576120585719,
    -0.011626250202414088,
    0.10873250524822733,
    0.020498519184792334,
    -0.0538401981933281,
    0.08124948977639511,
    0.0363029063298557,
    -0.04272096426835776,
    0.10041635042422979,
    -0.018145458877864437,
    -0.057258172442224115,
    -0.006433895552260795,
    0.13698070404561366,
    -0.009644822500580102,
    -0.11308005577574762,
    0.11401260497728266,
    -0.02780755822178008,
    -0.11378555064011112,
    0.1402353772887632,
    -0.01962607973743799,
    -0.12100533957491266,
    0.14050364941998633,
    -0.010918542450894502,
    0.09659888534319905,
    0.04981678669478659,
    -0.05595003813441675,
    0.25092063883001176,
    0.23488979019412004,
    -0.05608168989784005,
    0.36372462469619815,
    0.15406469888578048,
    -0.03646607568584922,
    0.3837761141077961,
    0.19541798288087023,
    -0.03308495350353023,
    0.41994430679585637,
    0.1831030754335531,
    0.006372145881654388,
    -0.048392577625982675,
    -0.14537723380482295,
    0.037082946698591135,
    -0.05431850351166435,
    -0.11055068255924413,
    0.0397399223195797,
    -0.14707125934119966,
    -0.15685585422416887,
    0.09152681266220057,
    -0.13920690795690813,
    -0.1239852798808232,
    0.09754477349531877,
    -0.13847926480554926,
    -0.09510052048889833,
    0.06376590933917452,
    -0.10204807196761102,
    -0.19610244153567047,
    0.07857530078905033,
    -0.1410486913012408,
    -0.005029593378253816,
    0.020255713080668866,
    -0.11541076861185218,
    -0.13100071705123142,
    0.06049543960984725,
    -0.14048032957280854,
    -0.06097041983557233,
    0.06053837645116486,
    -0.3147944807566635,
    0.003945145041344014,
    0.09875667142913233,
    -0.5039210555798749,
    -0.13940632713676065,
    0.10192651400040768,
    -0.5070545211266244,
    -0.08484081820061315,
    0.08899479608719825,
    -0.5167448155222162,
    -0.1329445674412182,
    0.051857794050103795,
    -0.1314642421809238,
    -0.09075361413677792,
    0.08480439938716403,
    -0.1159880931754513,
    -0.09336813926414923,
    0.08660910450178445,
    -0.14322524546271667,
    -0.09719516322084416,
    0.06862410961712716,
    -0.13816244343799905,
    -0.0911379193584718,
    0.061336778530712024,
    -0.14689574673230418,
    -0.10204033710061432,
    0.011556286732767597,
    0.06122795716082955,
    0.10787380148640278,
    -0.16689610884167053,
    0.07452560545698862,
    -0.008005288501694317,
    -0.16506038767214815,
    0.046628159080128,
    0.03243370318213086,
    0.06833453870967986,
    0.14955370246516414,
    -0.034768595403484676,
    0.10631664158297362,
    0.29520485676513764,
    0.40680610065723755,
    -0.06582742881609097,
    0.08465287751516921,
    0.4168554985750946,
    -0.08858410266358797,
    0.1373671691635197,
    0.03776719655210303,
    0.17166057465278886,
    0.23116875089346103,
    0.3041481746008965,
    0.0015386902991372175,
    0.14948140722497202,
    0.32734405241886577,
    0.11814632452832262,
    0.12582979800983587,
    0.06607304142255818,
    0.15642068994430713,
    -0.13795616612423314,
    -0.19134629936598835,
    0.11371053362185685,
    -0.2486462003518436,
    -0.1535771089233223,
    0.18288970438244603,
    -0.2614755730864954,
    -0.2520111709129552,
    0.02748148267732299,
    0.11352441764315095,
    0.3450963713037632,
    0.07492750568975576,
    0.30471694332276217,
    0.25741712196012023,
    0.0998536870206621,
    0.8522986789724353,
    0.07533280646393167,
    -0.035229596102859986,
    0.7611913729370547,
    0.07885556385356864,
    0.007354345991735724,
    0.8652903347552183,
    -0.11114067813146332,
    -0.11186332267306912,
];
const AUTO_POSE_INTERCEPT: [f64; 54] = [
    -18.349460730433794,
    221.04483868151019,
    492.1847043006961,
    69.19172300088769,
    224.8539470870195,
    495.12415374315714,
    -23.22537058953074,
    398.15303353706787,
    499.3414962655672,
    55.92615573962926,
    406.7701756580497,
    502.06916739450196,
    21.84120249814492,
    453.1845942992974,
    377.255652627665,
    15.70045242991503,
    559.7044889811241,
    174.84690272234448,
    24.509293415579883,
    343.3920556089619,
    278.7072854421849,
    22.862705243944166,
    342.03360113511064,
    83.29373318511712,
    -149.45735207483958,
    411.7301474962218,
    330.5595361523543,
    -236.33566952465958,
    357.0119770125201,
    74.67715480815866,
    -86.10558577723654,
    174.0240690116598,
    45.43794376826423,
    -147.8588593197536,
    150.1189283451802,
    13.732771616860624,
    -80.51882431198112,
    88.3181658862253,
    47.60675397032745,
    204.33551065261005,
    422.26455007874455,
    326.9377827647732,
    268.5227781862012,
    362.8922955836477,
    59.13660323432071,
    134.17590148727922,
    177.52423134713902,
    43.02587790601459,
    194.9972624757863,
    155.83796413895053,
    9.965486797756583,
    135.10004840536268,
    84.48599862814906,
    43.59014563232331,
];

#[derive(Clone, Copy)]
struct Ev {
    on: f64,
    off: f64,
    x: f64,
    vel: f64,
}

#[derive(Default)]
struct Fingers {
    on: Vec<Ev>,
    by_off: Vec<Ev>,
}

#[derive(Default)]
struct HandNotes {
    f: [Fingers; 5],
    all: Vec<Ev>,
}

#[derive(Clone, Copy)]
struct PlayNote {
    hand: usize, // 0 = left, 1 = right
    pitch: i32,
    on: f64,
    off: f64,
    velocity: u8,
    finger: usize, // 0..5, 0 = thumb
}

struct Net {
    n_in: usize,
    n_out: usize,
    mu: Vec<f32>,
    sd: Vec<f32>,
    ymu: Vec<f32>,
    ysd: Vec<f32>,
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
    w3: Vec<f32>,
    b3: Vec<f32>,
}

impl Net {
    fn parse(tk: &mut Tokens, n_in: usize, n_out: usize) -> Result<Net, String> {
        tk.keyword("mu")?;
        let mu = tk.many_f32(n_in, "mu")?;
        tk.keyword("sd")?;
        let sd = tk.many_f32(n_in, "sd")?;
        if sd.iter().any(|v| *v <= 0.0) {
            return Err("model: nonpositive sd".into());
        }
        tk.keyword("ymu")?;
        let ymu = tk.many_f32(n_out, "ymu")?;
        tk.keyword("ysd")?;
        let ysd = tk.many_f32(n_out, "ysd")?;
        tk.keyword("w1")?;
        let w1 = tk.many_f32(HIDDEN * n_in, "w1")?;
        tk.keyword("b1")?;
        let b1 = tk.many_f32(HIDDEN, "b1")?;
        tk.keyword("w2")?;
        let w2 = tk.many_f32(HIDDEN * HIDDEN, "w2")?;
        tk.keyword("b2")?;
        let b2 = tk.many_f32(HIDDEN, "b2")?;
        tk.keyword("w3")?;
        let w3 = tk.many_f32(n_out * HIDDEN, "w3")?;
        tk.keyword("b3")?;
        let b3 = tk.many_f32(n_out, "b3")?;
        Ok(Net {
            n_in,
            n_out,
            mu,
            sd,
            ymu,
            ysd,
            w1,
            b1,
            w2,
            b2,
            w3,
            b3,
        })
    }

    // Two ReLU hidden layers. `raw` has n_in values; `out` receives n_out values.
    fn forward(&self, raw: &[f32], h1: &mut [f32], h2: &mut [f32], out: &mut [f64]) {
        let mut a = [0f32; FEATS]; // n_in <= FEATS for both models
        for i in 0..self.n_in {
            a[i] = (raw[i] - self.mu[i]) / self.sd[i];
        }
        for j in 0..HIDDEN {
            let row = &self.w1[j * self.n_in..(j + 1) * self.n_in];
            let mut s = self.b1[j];
            for i in 0..self.n_in {
                s += row[i] * a[i];
            }
            h1[j] = s.max(0.0);
        }
        for j in 0..HIDDEN {
            let row = &self.w2[j * HIDDEN..(j + 1) * HIDDEN];
            let mut s = self.b2[j];
            for i in 0..HIDDEN {
                s += row[i] * h1[i];
            }
            h2[j] = s.max(0.0);
        }
        for j in 0..self.n_out {
            let row = &self.w3[j * HIDDEN..(j + 1) * HIDDEN];
            let mut s = self.b3[j];
            for i in 0..HIDDEN {
                s += row[i] * h2[i];
            }
            out[j] = f64::from(s) * f64::from(self.ysd[j]) + f64::from(self.ymu[j]);
        }
    }
}

struct HandModel {
    net: Net,
    contact: [[f64; 2]; 5],
    lens: [[f64; 3]; 5],
    rest: [[[f64; 3]; 3]; 5],
}

struct Model {
    keyx_a: f64,
    keyx_b: f64,
    hands: [HandModel; 2],
}

struct Tokens<'a> {
    it: std::str::SplitWhitespace<'a>,
}

impl<'a> Tokens<'a> {
    fn next(&mut self, what: &str) -> Result<&'a str, String> {
        self.it
            .next()
            .ok_or_else(|| format!("model: unexpected end while reading {what}"))
    }
    fn keyword(&mut self, expect: &str) -> Result<(), String> {
        let k = self.next(expect)?;
        if k != expect {
            return Err(format!("model: expected '{expect}', got '{k}'"));
        }
        Ok(())
    }
    fn f64(&mut self, what: &str) -> Result<f64, String> {
        self.next(what)?
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .ok_or_else(|| format!("model: invalid number in {what}"))
    }
    fn f32v(&mut self, what: &str) -> Result<f32, String> {
        Ok(self.f64(what)? as f32)
    }
    fn many_f32(&mut self, n: usize, what: &str) -> Result<Vec<f32>, String> {
        (0..n).map(|_| self.f32v(what)).collect()
    }
}

impl Model {
    fn parse(text: &str) -> Result<Model, String> {
        let mut tk = Tokens {
            it: text.split_whitespace(),
        };
        tk.keyword("SKY-MOTION-1")?;
        tk.keyword("keyx")?;
        let keyx_a = tk.f64("keyx")?;
        let keyx_b = tk.f64("keyx")?;
        let mut hands = [None, None];
        for _ in 0..2 {
            tk.keyword("hand")?;
            let hand = match tk.next("hand")? {
                "L" => 0,
                "R" => 1,
                other => return Err(format!("model: invalid hand '{other}'")),
            };
            if hands[hand].is_some() {
                return Err("model: duplicate hand block".into());
            }
            tk.keyword("contact")?;
            let cv = tk.many_f32(10, "contact")?;
            let mut contact = [[0.0; 2]; 5];
            for f in 0..5 {
                contact[f][0] = f64::from(cv[f * 2]);
                contact[f][1] = f64::from(cv[f * 2 + 1]);
            }
            let net = Net::parse(&mut tk, FEATS, OUT)?;
            tk.keyword("lens")?;
            let lv = tk.many_f32(15, "lens")?;
            let mut lens = [[0.0; 3]; 5];
            for f in 0..5 {
                for b in 0..3 {
                    lens[f][b] = f64::from(lv[f * 3 + b]);
                }
            }
            tk.keyword("rest")?;
            let rv = tk.many_f32(45, "rest")?;
            let mut rest = [[[0.0; 3]; 3]; 5];
            for f in 0..5 {
                for m in 0..3 {
                    for a in 0..3 {
                        rest[f][m][a] = f64::from(rv[f * 9 + m * 3 + a]);
                    }
                }
            }
            hands[hand] = Some(HandModel {
                net,
                contact,
                lens,
                rest,
            });
        }
        tk.keyword("end")?;
        let left = hands[0].take().ok_or("model: missing left hand")?;
        let right = hands[1].take().ok_or("model: missing right hand")?;
        Ok(Model {
            keyx_a,
            keyx_b,
            hands: [left, right],
        })
    }
}

struct BodyModel {
    keyx_a: f64,
    keyx_b: f64,
    net: Net,
}

impl BodyModel {
    fn parse(text: &str) -> Result<BodyModel, String> {
        let mut tk = Tokens {
            it: text.split_whitespace(),
        };
        tk.keyword("MOSA-BODY-1")?;
        tk.keyword("keyx")?;
        let keyx_a = tk.f64("keyx")?;
        let keyx_b = tk.f64("keyx")?;
        let net = Net::parse(&mut tk, BODY_FEATS, BODY_OUT)?;
        tk.keyword("end")?;
        Ok(BodyModel {
            keyx_a,
            keyx_b,
            net,
        })
    }

    // Replace the model mean pose (ymu) with the mean of a CSV that has the
    // 18 body marker columns in x,y,z (the output format of --body).
    fn set_pose_csv(&mut self, text: &str) -> Result<(), String> {
        let mut lines = text.lines().filter(|l| !l.trim().is_empty());
        let head = lines.next().ok_or("pose CSV is empty")?;
        let names: Vec<String> = head
            .trim_start_matches('\u{feff}')
            .split(',')
            .map(|s| s.trim().trim_matches('"').to_ascii_lowercase())
            .collect();
        let mut cols = Vec::with_capacity(BODY_OUT);
        for m in BODY_MARKERS {
            for a in ["x", "y", "z"] {
                let want = format!("{}_{}", m.to_ascii_lowercase(), a);
                let k = names
                    .iter()
                    .position(|n| n == &want)
                    .ok_or_else(|| format!("pose CSV: missing column {want}"))?;
                cols.push(k);
            }
        }
        let mut sum = [0.0f64; BODY_OUT];
        let mut cnt = [0usize; BODY_OUT];
        for (ln, line) in lines.enumerate() {
            let f: Vec<&str> = line.split(',').collect();
            if f.len() < names.len() {
                return Err(format!("pose CSV: line {} has too few columns", ln + 2));
            }
            for j in 0..BODY_OUT {
                let v = f[cols[j]].trim().trim_matches('"');
                if v.is_empty() {
                    continue;
                }
                if let Ok(x) = v.parse::<f64>() {
                    if x.is_finite() {
                        sum[j] += x;
                        cnt[j] += 1;
                    }
                }
            }
        }
        for j in 0..BODY_OUT {
            if cnt[j] == 0 {
                return Err(format!("pose CSV: no valid value for column {}", cols[j]));
            }
            self.net.ymu[j] = (sum[j] / cnt[j] as f64) as f32;
        }
        Ok(())
    }

    // Estimate the performer mean pose from note-level features.
    fn set_pose_auto(&mut self, features: &[f64; 8]) {
        let mut x = [0.0f64; 8];
        for i in 0..8 {
            x[i] = (features[i] - AUTO_POSE_MEAN[i]) / AUTO_POSE_STD[i];
        }
        for j in 0..BODY_OUT {
            let mut v = AUTO_POSE_INTERCEPT[j];
            for i in 0..8 {
                v += AUTO_POSE_COEF[j * 8 + i] * x[i];
            }
            self.net.ymu[j] = v as f32;
        }
    }
}

#[derive(Clone, Copy)]
struct BodyEv {
    on: f64,
    off: f64,
    x: f64,
    pitch: i32,
}

#[derive(Default)]
struct BodyStream {
    on: Vec<BodyEv>,
    by_off: Vec<BodyEv>,
}

/// Note events and per-frame state for the upper-body model (`--body`).
/// Feature layout mirrors tools/body_train.py (`feats_trial`).
#[derive(Default)]
struct BodyState {
    hands: [BodyStream; 2],
    all: Vec<BodyEv>,
    ptr: [usize; 2],
    active: [Vec<BodyEv>; 2],
}

impl BodyState {
    fn new(notes: &[PlayNote], model: &BodyModel) -> BodyState {
        let mut st = BodyState::default();
        let mut all = Vec::new();
        for n in notes {
            let e = BodyEv {
                on: n.on,
                off: n.off,
                x: model.keyx_a * f64::from(n.pitch) + model.keyx_b,
                pitch: n.pitch,
            };
            st.hands[n.hand].on.push(e);
            all.push(e);
        }
        for sth in &mut st.hands {
            sth.on.sort_by(|a, b| {
                a.on.total_cmp(&b.on)
                    .then(a.pitch.cmp(&b.pitch))
                    .then(a.off.total_cmp(&b.off))
            });
            let mut bo = sth.on.clone();
            bo.sort_by(|a, b| {
                a.off
                    .total_cmp(&b.off)
                    .then(a.on.total_cmp(&b.on))
                    .then(a.pitch.cmp(&b.pitch))
            });
            sth.by_off = bo;
        }
        all.sort_by(|a, b| {
            a.on.total_cmp(&b.on)
                .then(a.pitch.cmp(&b.pitch))
                .then(a.off.total_cmp(&b.off))
        });
        st.all = all;
        st
    }

    fn fill(&mut self, t: f64, out: &mut [f32; BODY_FEATS]) {
        let mut cnt = [0.0f64; 2];
        let mut mean = [0.0f64; 2];
        for h in 0..2 {
            let mut act = std::mem::take(&mut self.active[h]);
            let mut p = self.ptr[h];
            {
                let hh = &self.hands[h];
                while p < hh.on.len() && hh.on[p].on <= t {
                    act.push(hh.on[p]);
                    p += 1;
                }
            }
            self.ptr[h] = p;
            act.retain(|e| e.off > t);
            let c = act.len() as f64;
            let mut sx = 0.0f64;
            let mut mn = f64::INFINITY;
            let mut mx = f64::NEG_INFINITY;
            for e in &act {
                sx += e.x;
                mn = mn.min(e.x);
                mx = mx.max(e.x);
            }
            let m = if c > 0.0 { sx / c } else { 0.0 };
            let spread = if c > 0.0 { mx - mn } else { 0.0 };
            cnt[h] = c;
            mean[h] = m;
            let mut f = [0.0f64; 17];
            f[0] = c;
            f[1] = sx;
            f[2] = m;
            f[3] = spread;
            let hh = &self.hands[h];
            let ub = hh.on.partition_point(|e| e.on <= t);
            if ub > 0 {
                let e = hh.on[ub - 1];
                let age = (t - e.on).max(0.0);
                let k1 = (-age / 0.04).exp();
                let k2 = (-age / 0.15).exp();
                f[4] = k1;
                f[5] = k1 * e.x;
                f[6] = k2;
                f[7] = k2 * e.x;
            }
            let lb = hh.on.partition_point(|e| e.on < t);
            if lb < hh.on.len() {
                let e = hh.on[lb];
                let lead = (e.on - t).max(0.0);
                let k1 = (-lead / 0.08).exp();
                let k2 = (-lead / 0.25).exp();
                f[8] = k1;
                f[9] = k1 * e.x;
                f[10] = k2;
                f[11] = k2 * e.x;
            }
            let ubo = hh.by_off.partition_point(|e| e.off <= t);
            if ubo > 0 {
                let e = hh.by_off[ubo - 1];
                let rel = (t - e.off).max(0.0);
                let k1 = (-rel / 0.12).exp();
                let k2 = (-rel / 0.30).exp();
                f[12] = k1;
                f[13] = k1 * e.x;
                f[14] = k2;
                f[15] = k2 * e.x;
            }
            let c_le = hh.on.partition_point(|e| e.on <= t) as f64;
            let c_prev = hh.on.partition_point(|e| e.on <= t - 0.5) as f64;
            f[16] = c_le - c_prev;
            for i in 0..17 {
                out[h * 17 + i] = f[i] as f32;
            }
            self.active[h] = act;
        }
        let both = if cnt[0] > 0.0 && cnt[1] > 0.0 {
            1.0
        } else {
            0.0
        };
        out[34] = both as f32;
        out[35] = if both > 0.0 {
            (mean[1] - mean[0]) as f32
        } else {
            0.0
        };
        out[36] = (cnt[0] + cnt[1]) as f32;
        let ubg = self.all.partition_point(|e| e.on <= t);
        if ubg > 0 {
            let e = self.all[ubg - 1];
            let age = (t - e.on).max(0.0);
            let g1 = (-age / 0.08).exp();
            let g2 = (-age / 0.25).exp();
            out[37] = g1 as f32;
            out[38] = (g1 * e.x) as f32;
            out[39] = g2 as f32;
            out[40] = (g2 * e.x) as f32;
        }
    }
}

/// Key centre x (mm) for a pitch, using the shared white/black key layout.
///
/// The base is the fitted semitone-linear map; black keys receive the shared
/// black-key offset (negated because Rust x decreases as pitch increases).
fn key_center_x(keyx_a: f64, keyx_b: f64, pitch: i32) -> f64 {
    let base = keyx_a * f64::from(pitch) + keyx_b;
    let offset = match pitch.rem_euclid(12) {
        1 => 2.08,
        3 => -2.08,
        6 => 3.125,
        8 => 0.0,
        10 => -3.125,
        _ => 0.0,
    };
    base + offset
}

fn build_hand(notes: &[PlayNote], hand: usize, model: &Model) -> HandNotes {
    let mut per: [Vec<Ev>; 5] = Default::default();
    for n in notes.iter().filter(|n| n.hand == hand) {
        if n.finger >= 5 {
            continue;
        }
        per[n.finger].push(Ev {
            on: n.on,
            off: n.off,
            x: key_center_x(model.keyx_a, model.keyx_b, n.pitch),
            vel: f64::from(n.velocity) / 127.0,
        });
    }
    let mut hn = HandNotes::default();
    for f in 0..5 {
        per[f].sort_by(|a, b| a.on.total_cmp(&b.on).then(b.off.total_cmp(&a.off)));
        let mut by_off = per[f].clone();
        by_off.sort_by(|a, b| a.off.total_cmp(&b.off).then(a.on.total_cmp(&b.on)));
        hn.all.extend(per[f].iter().copied());
        hn.f[f] = Fingers {
            on: per[f].clone(),
            by_off,
        };
    }
    hn.all.sort_by(|a, b| a.on.total_cmp(&b.on));
    hn
}

// BEM joint cost is symmetric under swapping the hands (left pitches are
// reflected), so a tied solution can come out mirrored. Keep the lower average
// pitch in the left hand (PlayNote hand 0).
fn orient_hands(notes: &mut [PlayNote]) {
    let (mut sl, mut nl, mut sr, mut nr) = (0i64, 0i64, 0i64, 0i64);
    for n in notes.iter() {
        let p = i64::from(n.pitch);
        if n.hand == 0 {
            sl += p;
            nl += 1;
        } else {
            sr += p;
            nr += 1;
        }
    }
    if nl > 0 && nr > 0 && sl * nr > sr * nl {
        for n in notes.iter_mut() {
            n.hand = 1 - n.hand;
        }
    }
}

fn decay(dt: f64, tau: f64) -> f64 {
    (-dt.max(0.0) / tau).exp()
}

// Feature vector for one hand at time t. Mirrors tools/motion_train.py.
fn features(h: &HandNotes, t: f64, out: &mut [f32; FEATS]) {
    let mut k = 0usize;
    let mut push = |v: f64| {
        out[k] = v as f32;
        k += 1;
    };
    let mut acts = [0f64; 5];
    let mut actxs = [0f64; 5];
    for fi in 0..5 {
        let fn_ = &h.f[fi];
        let n = fn_.on.len();
        if n == 0 {
            for _ in 0..13 {
                push(0.0);
            }
            continue;
        }
        let cnt_le = fn_.on.partition_point(|e| e.on <= t);
        let valid = cnt_le > 0;
        let ii = cnt_le.saturating_sub(1);
        let cur = fn_.on[ii];
        let live = valid && cur.off > t;
        let act = if live { 1.0 } else { 0.0 };
        let actx = if live { cur.x } else { 0.0 };
        let actv = if live { cur.vel } else { 0.0 };
        let age = if valid { t - cur.on } else { 9.0 };
        let k1 = if valid { decay(age, 0.04) } else { 0.0 };
        let k2 = if valid { decay(age, 0.15) } else { 0.0 };
        let xn_last = if valid { cur.x } else { 0.0 };
        let ni = fn_.on.partition_point(|e| e.on < t);
        let nv = ni < n;
        let nic = ni.min(n - 1);
        let lead = if nv { fn_.on[nic].on - t } else { 9.0 };
        let n1 = if nv { decay(lead, 0.08) } else { 0.0 };
        let n2 = if nv { decay(lead, 0.25) } else { 0.0 };
        let xn_next = if nv { fn_.on[nic].x } else { 0.0 };
        let jcnt = fn_.by_off.partition_point(|e| e.off <= t);
        let has_e = jcnt > 0;
        let jj = jcnt.saturating_sub(1);
        let rel = if has_e { t - fn_.by_off[jj].off } else { 9.0 };
        let xe = if has_e { fn_.by_off[jj].x } else { 0.0 };
        let r1 = if has_e { decay(rel, 0.12) } else { 0.0 };
        for v in [
            act,
            actx,
            actv,
            k1,
            k1 * xn_last,
            k2,
            k2 * xn_last,
            n1,
            n1 * xn_next,
            n2,
            n2 * xn_next,
            r1,
            r1 * xe,
        ] {
            push(v);
        }
        acts[fi] = act;
        actxs[fi] = actx;
    }
    let cnt: f64 = acts.iter().sum();
    let sx: f64 = actxs.iter().sum();
    if h.all.is_empty() {
        for v in [cnt, sx] {
            push(v);
        }
        for _ in 0..10 {
            push(0.0);
        }
        return;
    }
    let len = h.all.len();
    let pos = h.all.partition_point(|e| e.on < t);
    let posc = pos.min(len - 1);
    let dnext = if pos < len { h.all[posc].on - t } else { 1e9 };
    let xn = h.all[posc].x;
    let (dprev, xp) = if pos > 0 {
        (t - h.all[pos - 1].on, h.all[pos - 1].x)
    } else {
        (1e9, 0.0)
    };
    let has_any = pos < len || pos > 0;
    let nearest_x = if !has_any {
        0.0
    } else if dnext <= dprev {
        xn
    } else {
        xp
    };
    let hn = pos < len;
    let hn1 = if hn { decay(dnext, 0.10) } else { 0.0 };
    let hn2 = if hn { decay(dnext, 0.30) } else { 0.0 };
    let hn_x = if hn { xn } else { 0.0 };
    let cnt_le = h.all.partition_point(|e| e.on <= t);
    let hv = cnt_le > 0;
    let ii = cnt_le.saturating_sub(1);
    let hage = if hv { t - h.all[ii].on } else { 9.0 };
    let hk1 = if hv { decay(hage, 0.08) } else { 0.0 };
    let hk2 = if hv { decay(hage, 0.25) } else { 0.0 };
    let hk_x = if hv { h.all[ii].x } else { 0.0 };
    let active_mean = if cnt > 0.0 { sx / cnt } else { 0.0 };
    for v in [
        cnt,
        sx,
        active_mean,
        nearest_x,
        hn1,
        hn2,
        hn1 * hn_x,
        hn2 * hn_x,
        hk1,
        hk2,
        hk1 * hk_x,
        hk2 * hk_x,
    ] {
        push(v);
    }
}

fn smooth_weight(ph: f64) -> f64 {
    1.0 - ph * ph * (3.0 - 2.0 * ph)
}

// Fingertip target for an idle (None), active, approaching or releasing finger.
// The contact y and z follow the predicted finger base; x is the key centre.
fn finger_target(
    fn_: &Fingers,
    t: f64,
    base: [f64; 3],
    rest: &[[f64; 3]; 3],
    contact: [f64; 2],
) -> Option<[f64; 3]> {
    let contact_y = (base[1] + contact[0]).clamp(-70.0, 10.0);
    let contact_z = (base[2] + contact[1]).clamp(-30.0, 0.0);
    let tip_rest = [
        base[0] + rest[2][0],
        base[1] + rest[2][1],
        base[2] + rest[2][2],
    ];
    let nact = fn_.on.partition_point(|e| e.on <= t);
    if nact > 0 {
        let e = &fn_.on[nact - 1];
        if e.off > t {
            return Some([e.x, contact_y, contact_z]);
        }
    }
    let j = fn_.by_off.partition_point(|e| e.off <= t);
    if j > 0 {
        let e = &fn_.by_off[j - 1];
        let rel = t - e.off;
        if rel < 0.08 {
            let ph = rel / 0.08;
            let w = smooth_weight(ph);
            let mut tg = [
                w * e.x + (1.0 - w) * tip_rest[0],
                w * contact_y + (1.0 - w) * tip_rest[1],
                w * contact_z + (1.0 - w) * tip_rest[2],
            ];
            tg[2] += 15.0 * (std::f64::consts::PI * ph).sin();
            return Some(tg);
        }
    }
    let ni = fn_.on.partition_point(|e| e.on < t);
    if ni < fn_.on.len() {
        let e = &fn_.on[ni];
        let lead = e.on - t;
        if lead < 0.10 {
            let ph = lead / 0.10;
            let w = smooth_weight(ph);
            let mut tg = [
                w * e.x + (1.0 - w) * tip_rest[0],
                w * contact_y + (1.0 - w) * tip_rest[1],
                w * contact_z + (1.0 - w) * tip_rest[2],
            ];
            tg[2] += 15.0 * (std::f64::consts::PI * ph).sin();
            return Some(tg);
        }
    }
    None
}

// FABRIK on a 3-bone finger chain with a fixed base marker.
fn ik(
    base: [f64; 3],
    target: Option<[f64; 3]>,
    lens: &[f64; 3],
    rest: &[[f64; 3]; 3],
) -> [[f64; 3]; 4] {
    let mut c = [[0.0f64; 3]; 4];
    c[0] = base;
    for i in 0..3 {
        for a in 0..3 {
            c[i + 1][a] = base[a] + rest[i][a];
        }
    }
    let Some(t) = target else {
        return c;
    };
    let d = [t[0] - base[0], t[1] - base[1], t[2] - base[2]];
    let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    let total = lens[0] + lens[1] + lens[2];
    if dist >= total {
        let u = if dist > 1e-9 {
            [d[0] / dist, d[1] / dist, d[2] / dist]
        } else {
            [0.0, 0.0, -1.0]
        };
        for i in 0..3 {
            for a in 0..3 {
                c[i + 1][a] = c[i][a] + u[a] * lens[i];
            }
        }
        return c;
    }
    for _ in 0..8 {
        c[3] = t;
        for i in (0..3).rev() {
            let v = [
                c[i][0] - c[i + 1][0],
                c[i][1] - c[i + 1][1],
                c[i][2] - c[i + 1][2],
            ];
            let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt() + 1e-9;
            for a in 0..3 {
                c[i][a] = c[i + 1][a] + v[a] / n * lens[i];
            }
        }
        c[0] = base;
        for i in 0..3 {
            let v = [
                c[i + 1][0] - c[i][0],
                c[i + 1][1] - c[i][1],
                c[i + 1][2] - c[i][2],
            ];
            let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt() + 1e-9;
            for a in 0..3 {
                c[i + 1][a] = c[i][a] + v[a] / n * lens[i];
            }
        }
    }
    c
}

fn read_text(path: &str) -> Result<String, String> {
    const LIMIT: u64 = 64 * 1024 * 1024;
    let file = File::open(path).map_err(|e| format!("{path}: {e}"))?;
    let mut text = String::new();
    if path.to_ascii_lowercase().ends_with(".gz") {
        flate2::read::GzDecoder::new(file)
            .take(LIMIT + 1)
            .read_to_string(&mut text)
            .map_err(|e| format!("{path}: {e}"))?;
    } else {
        file.take(LIMIT + 1)
            .read_to_string(&mut text)
            .map_err(|e| format!("{path}: {e}"))?;
    }
    if text.len() as u64 > LIMIT {
        return Err(format!("{path}: file exceeds 64 MiB"));
    }
    Ok(text)
}

fn read_fingering(path: &str) -> Result<Vec<PlayNote>, String> {
    let text = read_text(path)?;
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let header = lines.next().ok_or("fingering CSV is empty")?;
    let cols: Vec<String> = header
        .split(',')
        .map(|c| c.trim().trim_start_matches('\u{feff}').to_ascii_lowercase())
        .collect();
    let col = |name: &str| cols.iter().position(|c| c == name);
    let i_on = col("onset").ok_or("fingering CSV: missing 'onset' column")?;
    let i_off = col("offset").ok_or("fingering CSV: missing 'offset' column")?;
    let i_pitch = col("pitch").ok_or("fingering CSV: missing 'pitch' column")?;
    let i_hand = col("hand").ok_or("fingering CSV: missing 'hand' column")?;
    let i_finger = col("finger").ok_or("fingering CSV: missing 'finger' column")?;
    let i_vel = col("velocity");
    let mut notes = Vec::new();
    for (ln, line) in lines.enumerate() {
        let f: Vec<&str> = line.split(',').map(str::trim).collect();
        let get = |i: usize| {
            f.get(i)
                .copied()
                .ok_or_else(|| format!("fingering CSV line {}: short row", ln + 2))
        };
        let on: f64 = get(i_on)?
            .parse()
            .ok()
            .filter(|v: &f64| v.is_finite())
            .ok_or_else(|| format!("fingering CSV line {}: bad onset", ln + 2))?;
        let off: f64 = get(i_off)?
            .parse()
            .ok()
            .filter(|v: &f64| v.is_finite())
            .ok_or_else(|| format!("fingering CSV line {}: bad offset", ln + 2))?;
        let pitch: i32 = get(i_pitch)?
            .parse()
            .ok()
            .filter(|v: &i32| (21..=108).contains(v))
            .ok_or_else(|| format!("fingering CSV line {}: pitch must be MIDI 21..108", ln + 2))?;
        if off <= on || on < 0.0 {
            return Err(format!(
                "fingering CSV line {}: invalid note interval",
                ln + 2
            ));
        }
        let hand = match get(i_hand)? {
            "L" | "l" => 0,
            "R" | "r" => 1,
            _ => {
                return Err(format!(
                    "fingering CSV line {}: hand must be L or R",
                    ln + 2
                ))
            }
        };
        let finger: usize = get(i_finger)?
            .parse()
            .ok()
            .filter(|v: &usize| (1..=5).contains(v))
            .ok_or_else(|| format!("fingering CSV line {}: finger must be 1..5", ln + 2))?
            - 1;
        let velocity: u8 = match i_vel {
            Some(i) => f
                .get(i)
                .and_then(|v| v.parse::<f64>().ok())
                .filter(|v| (1.0..=127.0).contains(v))
                .map(|v| v.round() as u8)
                .unwrap_or(64),
            None => 64,
        };
        notes.push(PlayNote {
            hand,
            pitch,
            on,
            off,
            velocity,
            finger,
        });
    }
    if notes.is_empty() {
        return Err("fingering CSV has no notes".into());
    }
    Ok(notes)
}

fn is_score(path: &str) -> bool {
    std::path::Path::new(path)
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|s| {
            s.eq_ignore_ascii_case("xml")
                || s.eq_ignore_ascii_case("musicxml")
                || s.eq_ignore_ascii_case("mxl")
        })
}

fn read_score_notes(
    input: &str,
    bpm: Option<f64>,
    left: bool,
) -> Result<(Vec<midi::TimedNote>, bem::Clock), String> {
    let text = super::mxl::read(input)?;
    score_notes(&text, bpm, left)
}

fn score_notes(
    text: &str,
    bpm: Option<f64>,
    left: bool,
) -> Result<(Vec<midi::TimedNote>, bem::Clock), String> {
    let doc = super::parse_xml(text)?;
    let mut clock = bem::Clock {
        override_bpm: bpm,
        ..Default::default()
    };
    let root = doc.root_element();
    let two_parts = !left
        && root.has_tag_name("score-partwise")
        && root.children().filter(|p| p.has_tag_name("part")).count() == 2;
    // A two-part piano score has the right hand in part 1 and the left hand in part 2.
    let hands = if two_parts {
        super::extract_two(&doc, &mut clock)?
    } else {
        super::extract(&doc, left, &mut clock, None)?
    };
    let mut out = Vec::new();
    for (h, events) in hands.iter().enumerate() {
        for e in events {
            // Left-hand notes are stored reflected around D in the score parser.
            let pitch = if h == 1 { 124 - e.note.p } else { e.note.p };
            if !(21..=108).contains(&pitch) {
                return Err("88鍵の範囲外です".into());
            }
            out.push(midi::TimedNote {
                pitch,
                on_tick: e.note.on,
                off_tick: e.note.off,
                on_s: clock.seconds(e.note.on),
                off_s: clock.seconds(e.note.off),
                velocity: 64,
            });
        }
    }
    if out.is_empty() {
        return Err("音符がありません".into());
    }
    Ok((out, clock))
}

/// The notes the motion was computed from, as a JSON array sorted by onset.
/// Times are in seconds on the same clock as the CSV `time_s` column.
fn notes_json_text(notes: &[PlayNote]) -> String {
    use std::fmt::Write as _;
    let mut s = String::from("[");
    for (i, n) in notes.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(
            s,
            "{{\"start\":{:.6},\"end\":{:.6},\"pitch\":{},\"vel\":{},\"hand\":\"{}\",\"finger\":{}}}",
            n.on,
            n.off,
            n.pitch,
            n.velocity,
            ["L", "R"][n.hand],
            n.finger + 1
        );
    }
    s.push_str("]\n");
    s
}

fn csv_header(body: bool) -> String {
    let mut s = String::from("frame,time_s");
    for hand in ["L", "R"] {
        for m in MARKERS {
            for a in ["x", "y", "z"] {
                s.push(',');
                s.push_str(hand);
                s.push_str(m);
                s.push('_');
                s.push_str(a);
            }
        }
    }
    if body {
        for m in BODY_MARKERS {
            for a in ["x", "y", "z"] {
                s.push(',');
                s.push_str(m);
                s.push('_');
                s.push_str(a);
            }
        }
    }
    s
}

pub(super) fn run(args: &[String]) -> Result<(), String> {
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        println!("{HELP}");
        return Ok(());
    }
    let mut model_path: Option<String> = None;
    let mut body = false;
    let mut body_model_path: Option<String> = None;
    let mut body_pose_path: Option<String> = None;
    let mut body_auto = false;
    let mut fingering = false;
    let mut left = false;
    let mut split: Option<i32> = None;
    let mut bpm: Option<f64> = None;
    let mut fps = FPS_DEFAULT;
    let mut beam: Option<usize> = None;
    let mut notes_json: Option<String> = None;
    let mut positional: Vec<String> = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--model" => model_path = Some(it.next().ok_or(HELP)?.clone()),
            "--body" => body = true,
            "--body-model" => {
                body = true;
                body_model_path = Some(it.next().ok_or(HELP)?.clone());
            }
            "--body-pose" => {
                body = true;
                body_pose_path = Some(it.next().ok_or(HELP)?.clone());
            }
            "--body-auto" => {
                body = true;
                body_auto = true;
            }
            "--fingering" => fingering = true,
            "--left" => left = true,
            "--split-midi" => {
                split = Some(
                    it.next()
                        .and_then(|v| v.parse::<i32>().ok())
                        .filter(|v| (22..=108).contains(v))
                        .ok_or("--split-midi requires MIDI 22..108")?,
                )
            }
            "--bpm" => {
                bpm = Some(
                    it.next()
                        .and_then(|v| v.parse::<f64>().ok())
                        .filter(|v| (1.0..=1000.0).contains(v))
                        .ok_or("--bpm must be 1..1000")?,
                )
            }
            "--fps" => {
                fps = it
                    .next()
                    .and_then(|v| v.parse::<f64>().ok())
                    .filter(|v| (1.0..=480.0).contains(v))
                    .ok_or("--fps must be 1..480")?;
            }
            "--beam" => {
                beam = Some(
                    it.next()
                        .and_then(|s| s.parse::<usize>().ok())
                        .filter(|&n| n > 0)
                        .ok_or("--beam requires a positive integer")?,
                )
            }
            "--notes-json" => {
                if notes_json.is_some() {
                    return Err("duplicate --notes-json".into());
                }
                notes_json = Some(it.next().ok_or(HELP)?.clone());
            }
            _ if a.starts_with("--") => return Err(format!("unknown option {a}\n{HELP}")),
            _ => positional.push(a.clone()),
        }
    }
    if positional.len() != 2 {
        return Err(HELP.into());
    }
    if left && split.is_some() {
        return Err("--left and --split-midi are mutually exclusive".into());
    }
    if fingering && (left || split.is_some() || bpm.is_some() || beam.is_some()) {
        return Err("--fingering cannot be combined with MIDI options".into());
    }
    let (input, output) = (&positional[0], &positional[1]);
    if !output.to_ascii_lowercase().ends_with(".csv") {
        return Err("motion output must be CSV".into());
    }
    let text = match &model_path {
        Some(p) => fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?,
        None => MODEL.to_string(),
    };
    let model = Model::parse(&text)?;
    let mut body_model = if body {
        let bt = match &body_model_path {
            Some(p) => fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?,
            None => BODY_MODEL.to_string(),
        };
        Some(BodyModel::parse(&bt)?)
    } else {
        None
    };
    if let (Some(bm), Some(p)) = (&mut body_model, &body_pose_path) {
        let pt = fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?;
        bm.set_pose_csv(&pt).map_err(|e| format!("{p}: {e}"))?;
    }
    let notes: Vec<PlayNote> = if fingering {
        read_fingering(input)?
    } else {
        let (timed, clock) = if midi::is_midi(input) {
            midi::read_notes(input, bpm).map_err(|e| format!("{input}: {e}"))?
        } else if is_score(input) {
            read_score_notes(input, bpm, left)?
        } else {
            return Err(format!(
                "motion input must be MIDI (.mid/.midi), MusicXML (.xml/.musicxml) or MXL (.mxl): {input}"
            ));
        };
        let mut out = Vec::new();
        if left || split.is_some() {
            // Fixed hands: BEM-1 per hand (left-hand pitches are reflected).
            for hand in 0..2 {
                let mut group: Vec<(&midi::TimedNote, BemNote)> = timed
                    .iter()
                    .filter(|n| {
                        let h = if left || n.pitch < split.unwrap_or(60) {
                            0
                        } else {
                            1
                        };
                        h == hand
                    })
                    .map(|n| {
                        let mut bn = BemNote {
                            p: n.pitch,
                            on: n.on_tick,
                            off: n.off_tick,
                        };
                        if hand == 0 {
                            bn.p = 124 - bn.p;
                        }
                        (n, bn)
                    })
                    .collect();
                if group.is_empty() {
                    continue;
                }
                group.sort_by_key(|(_, n)| (n.on, n.p));
                let ns: Vec<BemNote> = group.iter().map(|(_, n)| *n).collect();
                let plan = bem::solve(&ns, &vec![None; ns.len()], &clock, beam, bem::DEFAULT)
                    .ok_or_else(|| {
                        format!(
                            "MIDI {} hand: no fingering (or beam exhausted)",
                            ["left", "right"][hand]
                        )
                    })?;
                for ((tn, _), f) in group.iter().zip(plan.path) {
                    out.push(PlayNote {
                        hand,
                        pitch: tn.pitch,
                        on: tn.on_s,
                        off: tn.off_s,
                        velocity: tn.velocity,
                        finger: f,
                    });
                }
            }
        } else {
            // Default: joint hand and finger assignment with BEM-1 beam search.
            let mut order: Vec<usize> = (0..timed.len()).collect();
            order.sort_by_key(|&i| (timed[i].on_tick, timed[i].pitch, i));
            let ns: Vec<BemNote> = order
                .iter()
                .map(|&i| BemNote {
                    p: timed[i].pitch,
                    on: timed[i].on_tick,
                    off: timed[i].off_tick,
                })
                .collect();
            let pins = vec![None; ns.len()];
            let widths: Vec<usize> = match beam {
                Some(b) => vec![b],
                None => vec![16, 32, 64, 128],
            };
            let mut result = None;
            let mut last_err = String::new();
            for w in widths {
                let budget = if beam.is_some() {
                    20_000_000
                } else {
                    5_000_000
                };
                match bem::joint::joint_beam_cross(&ns, &pins, &clock, bem::DEFAULT, w, budget, 0) {
                    Ok((_, path)) => {
                        result = Some(path);
                        break;
                    }
                    Err(e) => last_err = format!("{e:?}"),
                }
            }
            let path = result.ok_or_else(|| {
                format!(
                    "MIDI auto hand/finger assignment failed ({last_err}); try --split-midi N or --left"
                )
            })?;
            for (k, &i) in order.iter().enumerate() {
                let (h, f) = path[k];
                let tn = &timed[i];
                out.push(PlayNote {
                    // BEM joint hand 0 = right, 1 = left. PlayNote hand 0 = left.
                    hand: 1 - h,
                    pitch: tn.pitch,
                    on: tn.on_s,
                    off: tn.off_s,
                    velocity: tn.velocity,
                    finger: f,
                });
            }
            // The tied joint solution can be mirrored, so fix the hand labels.
            orient_hands(&mut out);
        }
        out.sort_by(|a, b| a.on.total_cmp(&b.on).then(a.pitch.cmp(&b.pitch)));
        if out.is_empty() {
            return Err("no notes".into());
        }
        out
    };
    let end_s = notes.iter().map(|n| n.off).fold(0.0f64, f64::max);
    let n_frames = ((end_s * fps).ceil() as usize).saturating_add(1).max(1);
    if n_frames > 20_000_000 {
        return Err("motion output would exceed 20 million frames".into());
    }
    if body_auto && body_pose_path.is_none() {
        if let Some(bm) = body_model.as_mut() {
            let n = notes.len() as f64;
            let on_min = notes.iter().map(|x| x.on).fold(f64::INFINITY, f64::min);
            let off_max = notes
                .iter()
                .map(|x| x.off)
                .fold(f64::NEG_INFINITY, f64::max);
            let dur = (off_max - on_min).max(1e-3);
            let pitch_min = notes
                .iter()
                .map(|x| x.pitch as f64)
                .fold(f64::INFINITY, f64::min);
            let pitch_max = notes
                .iter()
                .map(|x| x.pitch as f64)
                .fold(f64::NEG_INFINITY, f64::max);
            let pitch_mean = notes.iter().map(|x| x.pitch as f64).sum::<f64>() / n;
            let pitch_var = notes
                .iter()
                .map(|x| {
                    let d = x.pitch as f64 - pitch_mean;
                    d * d
                })
                .sum::<f64>()
                / n;
            let pitch_std = pitch_var.sqrt();
            let hand_ratio = notes.iter().filter(|x| x.hand == 0).count() as f64 / n;
            let density = n / dur;
            let feats = [
                n, dur, pitch_min, pitch_max, pitch_mean, pitch_std, hand_ratio, density,
            ];
            bm.set_pose_auto(&feats);
        }
    }
    let hands = [build_hand(&notes, 0, &model), build_hand(&notes, 1, &model)];
    let mut body_state = body_model.as_ref().map(|bm| BodyState::new(&notes, bm));
    let file = File::create_new(output).map_err(|e| format!("{output}: {e}"))?;
    let mut w = BufWriter::new(file);
    writeln!(w, "{}", csv_header(body)).map_err(|e| e.to_string())?;
    let mut h1 = [0f32; HIDDEN];
    let mut h2 = [0f32; HIDDEN];
    let mut feat = [0f32; FEATS];
    let mut line = String::with_capacity(2048);
    for k in 0..n_frames {
        let t = k as f64 / fps;
        let mut out = [[[0.0f64; 3]; 21]; 2];
        for hidx in 0..2 {
            let hm = &model.hands[hidx];
            features(&hands[hidx], t, &mut feat);
            let mut pred = [0f64; OUT];
            hm.net.forward(&feat, &mut h1, &mut h2, &mut pred);
            out[hidx][0] = [pred[0], pred[1], pred[2]];
            for fi in 0..5 {
                let base = [pred[3 + fi * 3], pred[4 + fi * 3], pred[5 + fi * 3]];
                let target =
                    finger_target(&hands[hidx].f[fi], t, base, &hm.rest[fi], hm.contact[fi]);
                let chain = ik(base, target, &hm.lens[fi], &hm.rest[fi]);
                for j in 0..4 {
                    out[hidx][1 + fi * 4 + j] = chain[j];
                }
            }
        }
        line.clear();
        use std::fmt::Write as _;
        let _ = write!(line, "{k},{:.4}", t);
        for hand in &out {
            for marker in hand {
                for v in marker {
                    let _ = write!(line, ",{:.2}", v);
                }
            }
        }
        if let (Some(bm), Some(bs)) = (&body_model, &mut body_state) {
            let mut bfeat = [0f32; BODY_FEATS];
            bs.fill(t, &mut bfeat);
            let mut bp = [0f64; BODY_OUT];
            bm.net.forward(&bfeat, &mut h1, &mut h2, &mut bp);
            for v in bp {
                let _ = write!(line, ",{:.2}", v);
            }
        }
        writeln!(w, "{line}").map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())?;
    if let Some(path) = &notes_json {
        let file = File::create_new(path).map_err(|e| format!("{path}: {e}"))?;
        let mut jw = BufWriter::new(file);
        jw.write_all(notes_json_text(&notes).as_bytes())
            .and_then(|_| jw.flush())
            .map_err(|e| format!("{path}: {e}"))?;
    }
    println!("IKモーションを{n_frames}フレーム出力しました → {output}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_model_loads() {
        let m = Model::parse(MODEL).unwrap();
        assert!(m.keyx_a < -10.0 && m.keyx_a > -17.0);
        assert_eq!(m.hands[0].net.w1.len(), HIDDEN * FEATS);
        assert!(m
            .hands
            .iter()
            .all(|h| h.lens.iter().all(|l| l.iter().all(|v| *v > 1.0))));
        let mut bad = MODEL.replacen("hand L", "hand X", 1);
        assert!(Model::parse(&bad).is_err());
        bad = MODEL.replacen("SKY-MOTION-1", "SKY-MOTION-2", 1);
        assert!(Model::parse(&bad).is_err());
        let b = BodyModel::parse(BODY_MODEL).unwrap();
        assert!(b.keyx_a < -10.0 && b.keyx_a > -17.0);
        assert_eq!(b.net.w1.len(), HIDDEN * BODY_FEATS);
        assert_eq!(b.net.w3.len(), BODY_OUT * HIDDEN);
        let bbad = BODY_MODEL.replacen("MOSA-BODY-1", "MOSA-BODY-2", 1);
        assert!(BodyModel::parse(&bbad).is_err());
    }

    #[test]
    fn body_pose_csv_replaces_mean_pose() {
        let mut b = BodyModel::parse(BODY_MODEL).unwrap();
        let before = b.net.ymu.clone();
        let mut head = String::from("time_s");
        for m in BODY_MARKERS {
            for a in ["x", "y", "z"] {
                head.push_str(&format!(",{m}_{a}"));
            }
        }
        let row = |base: f64| {
            let mut s = String::from("0");
            for j in 0..BODY_OUT {
                s.push_str(&format!(",{}", base + j as f64));
            }
            s
        };
        let csv = format!("{head}\n{}\n{}\n", row(10.0), row(20.0));
        b.set_pose_csv(&csv).unwrap();
        for j in 0..BODY_OUT {
            assert!((b.net.ymu[j] as f64 - (15.0 + j as f64)).abs() < 1e-4);
            assert_ne!(b.net.ymu[j], before[j]);
        }
        let bad = "time_s,RSHO_x\n0,1\n".to_string();
        assert!(b.set_pose_csv(&bad).is_err());
    }

    #[test]
    fn body_features_are_finite() {
        let m = BodyModel::parse(BODY_MODEL).unwrap();
        let notes = vec![
            PlayNote {
                hand: 1,
                pitch: 60,
                on: 0.1,
                off: 0.3,
                velocity: 80,
                finger: 0,
            },
            PlayNote {
                hand: 1,
                pitch: 64,
                on: 0.35,
                off: 0.5,
                velocity: 70,
                finger: 2,
            },
            PlayNote {
                hand: 0,
                pitch: 48,
                on: 0.1,
                off: 0.4,
                velocity: 60,
                finger: 4,
            },
        ];
        let mut st = BodyState::new(&notes, &m);
        let mut feat = [0f32; BODY_FEATS];
        let mut h1 = [0f32; HIDDEN];
        let mut h2 = [0f32; HIDDEN];
        for k in 0..120 {
            let t = k as f64 / 120.0;
            st.fill(t, &mut feat);
            assert!(feat.iter().all(|v| v.is_finite()));
            let mut pred = [0f64; BODY_OUT];
            m.net.forward(&feat, &mut h1, &mut h2, &mut pred);
            assert!(pred.iter().all(|v| v.is_finite() && v.abs() < 5000.0));
        }
        assert!(csv_header(true).contains("RFIN_z"));
        assert!(!csv_header(false).contains("RFIN_z"));
    }

    // Expected rows were generated with tools/body_train.py feats_trial on the
    // same notes (T = 180 frames at 120 Hz, stride 1, KEYX_A/B from body_train.py).
    // Keep this in sync with body_train.py if the feature layout changes.
    #[test]
    fn body_features_match_python() {
        let m = BodyModel::parse(BODY_MODEL).unwrap();
        let notes = vec![
            PlayNote {
                hand: 1,
                pitch: 60,
                on: 0.10,
                off: 0.45,
                velocity: 64,
                finger: 0,
            },
            PlayNote {
                hand: 1,
                pitch: 64,
                on: 0.10,
                off: 0.30,
                velocity: 64,
                finger: 0,
            },
            PlayNote {
                hand: 0,
                pitch: 48,
                on: 0.20,
                off: 0.70,
                velocity: 64,
                finger: 0,
            },
            PlayNote {
                hand: 1,
                pitch: 67,
                on: 0.60,
                off: 1.00,
                velocity: 64,
                finger: 0,
            },
            PlayNote {
                hand: 0,
                pitch: 43,
                on: 0.85,
                off: 1.20,
                velocity: 64,
                finger: 0,
            },
            PlayNote {
                hand: 1,
                pitch: 62,
                on: 1.05,
                off: 1.25,
                velocity: 64,
                finger: 0,
            },
            PlayNote {
                hand: 0,
                pitch: 55,
                on: 1.30,
                off: 1.45,
                velocity: 64,
                finger: 0,
            },
        ];
        let expected: [(usize, [f32; BODY_FEATS]); 9] = [
            (
                0,
                [
                    0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000,
                    0.08208, 18.44588, 0.44933, 100.97176, 0.00000, 0.00000, 0.00000, 0.00000,
                    0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000,
                    0.00000, 0.28650, 17.55885, 0.67032, 41.081_5, 0.00000, 0.00000, 0.00000,
                    0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000,
                    0.00000,
                ],
            ),
            (
                12,
                [
                    0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000,
                    0.28650, 64.38244, 0.67032, 150.63217, 0.00000, 0.00000, 0.00000, 0.00000,
                    0.00000, 2.00000, 68.096, 34.048, 54.476_8, 1.00000, 6.80960, 1.00000, 6.80960,
                    1.00000, 61.286_4, 1.00000, 61.286_4, 0.00000, 0.00000, 0.00000, 0.00000,
                    2.00000, 0.00000, 0.00000, 2.00000, 1.00000, 6.80960, 1.00000, 6.80960,
                ],
            ),
            (
                24,
                [
                    1.00000, 224.716_8, 224.716_8, 0.00000, 1.00000, 224.716_8, 1.00000, 224.716_8,
                    1.00000, 224.716_8, 1.00000, 224.716_8, 0.00000, 0.00000, 0.00000, 0.00000,
                    1.00000, 2.00000, 68.096, 34.048, 54.476_8, 0.08208, 0.55897, 0.51342, 3.49617,
                    0.00674, -0.22941, 0.20190, -6.87417, 0.00000, 0.00000, 0.00000, 0.00000,
                    2.00000, 1.00000, -190.668_8, 3.00000, 1.00000, 224.716_8, 1.00000, 224.716_8,
                ],
            ),
            (
                45,
                [
                    1.00000, 224.716_8, 224.716_8, 0.00000, 0.01259, 2.82877, 0.31140, 69.97754,
                    0.00264, 0.77262, 0.14957, 43.795_6, 0.00000, 0.00000, 0.00000, 0.00000,
                    1.00000, 1.00000, 61.286_4, 61.286_4, 0.00000, 0.00103, 0.00704, 0.15988,
                    1.08872, 0.06005, -2.04474, 0.40657, -13.84288, 0.53526, 3.64492, 0.77880,
                    5.30332, 2.00000, 1.00000, -163.430_4, 2.00000, 0.11220, 25.21253, 0.49659,
                    111.59106,
                ],
            ),
            (
                72,
                [
                    1.00000, 224.716_8, 224.716_8, 0.00000, 0.00005, 0.01020, 0.06948, 15.614_1,
                    0.04394, 12.865_3, 0.36788, 107.71981, 0.00000, 0.00000, 0.00000, 0.00000,
                    1.00000, 1.00000, -34.048, -34.048, 0.00000, 1.00000, -34.048, 1.00000,
                    -34.048, 1.00000, -34.048, 1.00000, -34.048, 0.28650, 17.55885, 0.60653,
                    37.17208, 3.00000, 1.00000, -258.764_8, 2.00000, 1.00000, -34.048, 1.00000,
                    -34.048,
                ],
            ),
            (
                96,
                [
                    0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00007, 0.01832, 4.11583,
                    0.53526, 156.731_4, 0.81873, 239.73485, 0.43460, 97.66152, 0.71653, 161.01662,
                    0.00000, 1.00000, -34.048, -34.048, 0.00000, 0.00674, -0.22941, 0.26360,
                    -8.97496, 0.04394, 1.49596, 0.36788, 12.52556, 0.05411, 3.31644, 0.31140,
                    19.08478, 1.00000, 0.00000, 0.00000, 1.00000, 0.08208, -2.79483, 0.44933,
                    -15.29875,
                ],
            ),
            (
                126,
                [
                    1.00000, 292.812_8, 292.812_8, 0.00000, 0.00674, 1.97296, 0.26360, 77.18462,
                    0.04394, 5.68467, 0.36788, 47.59713, 0.05411, 12.16027, 0.31140, 69.97754,
                    1.00000, 1.00000, 34.048, 34.048, 0.00000, 1.00000, 34.048, 1.00000, 34.048,
                    1.00000, 34.048, 1.00000, 34.048, 0.65924, -22.44583, 0.84648, -28.82101,
                    2.00000, 1.00000, -258.764_8, 2.00000, 1.00000, 34.048, 1.00000, 34.048,
                ],
            ),
            (
                150,
                [
                    0.00000, 0.00000, 0.00000, 0.00000, 0.00005, 0.01329, 0.06948, 20.34564,
                    0.53526, 69.25341, 0.81873, 105.92935, 0.65924, 193.03409, 0.84648, 247.86069,
                    1.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00674, 0.22941, 0.26360,
                    8.97496, 0.00000, 0.00000, 0.00000, 0.00000, 1.00000, 34.048, 1.00000, 34.048,
                    1.00000, 0.00000, 0.00000, 0.00000, 0.08208, 2.79483, 0.44933, 15.29875,
                ],
            ),
            (
                170,
                [
                    1.00000, 129.382_4, 129.382_4, 0.00000, 0.05411, 7.00137, 0.45943, 59.44162,
                    0.00000, 0.00000, 0.00000, 0.00000, 0.16438, 48.13348, 0.48567, 142.21092,
                    1.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00010, 0.00356, 0.08677,
                    2.95449, 0.00000, 0.00000, 0.00000, 0.00000, 0.24935, 8.48994, 0.57375,
                    19.53516, 1.00000, 0.00000, 0.00000, 1.00000, 0.23262, 30.09741, 0.62709,
                    81.13429,
                ],
            ),
        ];
        let mut st = BodyState::new(&notes, &m);
        let mut feat = [0f32; BODY_FEATS];
        let mut next = 0;
        for k in 0..180 {
            st.fill(k as f64 / 120.0, &mut feat);
            if next < expected.len() && k == expected[next].0 {
                let row = expected[next].1;
                for (i, (&got, &want)) in feat.iter().zip(row.iter()).enumerate() {
                    assert!(
                        (got - want).abs() < 1e-3,
                        "frame {k} feature {i}: got {got}, want {want}"
                    );
                }
                next += 1;
            }
        }
        assert_eq!(next, expected.len());
    }

    #[test]
    fn joint_hand_orientation_follows_register() {
        let note = |hand, pitch| PlayNote {
            hand,
            pitch,
            on: 0.0,
            off: 0.1,
            velocity: 64,
            finger: 0,
        };
        let mut mirrored = vec![note(0, 72), note(1, 48)];
        orient_hands(&mut mirrored);
        assert_eq!(
            mirrored.iter().map(|n| n.hand).collect::<Vec<_>>(),
            vec![1, 0]
        );
        let mut normal = vec![note(0, 48), note(1, 72)];
        orient_hands(&mut normal);
        assert_eq!(
            normal.iter().map(|n| n.hand).collect::<Vec<_>>(),
            vec![0, 1]
        );
        let mut one = vec![note(1, 60)];
        orient_hands(&mut one);
        assert_eq!(one[0].hand, 1);
    }

    // Small MIDI: low chord (55, 59, 62), then high notes (74, 67+69, 71).
    // The joint search can return a mirrored assignment for this pattern.
    #[test]
    fn auto_hand_assignment_keeps_left_and_right_sides() {
        fn vlq(mut v: u32) -> Vec<u8> {
            let mut out = vec![(v & 0x7f) as u8];
            v >>= 7;
            while v > 0 {
                out.push(((v & 0x7f) as u8) | 0x80);
                v >>= 7;
            }
            out.reverse();
            out
        }
        let mut ev: Vec<(u32, [u8; 3])> = Vec::new();
        for (tick, msg) in [
            (0, [0x90, 55, 64]),
            (0, [0x90, 59, 64]),
            (0, [0x90, 62, 64]),
            (96, [0x80, 55, 0]),
            (96, [0x80, 59, 0]),
            (96, [0x80, 62, 0]),
            (96, [0x90, 74, 64]),
            (120, [0x80, 74, 0]),
            (120, [0x90, 67, 64]),
            (120, [0x90, 69, 64]),
            (216, [0x80, 67, 0]),
            (216, [0x80, 69, 0]),
            (216, [0x90, 71, 64]),
            (312, [0x80, 71, 0]),
        ] {
            ev.push((tick, msg));
        }
        ev.sort_by_key(|e| e.0);
        let mut track = Vec::new();
        let mut last = 0u32;
        for (tick, msg) in ev {
            track.extend(vlq(tick - last));
            track.extend(msg);
            last = tick;
        }
        track.extend(vlq(0));
        track.extend([0xff, 0x2f, 0x00]);
        let mut midi = b"MThd".to_vec();
        midi.extend_from_slice(&6u32.to_be_bytes());
        midi.extend_from_slice(&0u16.to_be_bytes());
        midi.extend_from_slice(&1u16.to_be_bytes());
        midi.extend_from_slice(&96u16.to_be_bytes());
        midi.extend_from_slice(b"MTrk");
        midi.extend_from_slice(&(track.len() as u32).to_be_bytes());
        midi.extend_from_slice(&track);
        let stem = format!("bcno_apf_motion_hands_{}", std::process::id());
        let mid = std::env::temp_dir().join(format!("{stem}.mid"));
        let out = std::env::temp_dir().join(format!("{stem}.csv"));
        let _ = fs::remove_file(&mid);
        let _ = fs::remove_file(&out);
        fs::write(&mid, midi).unwrap();
        let res = run(&[
            mid.to_string_lossy().into_owned(),
            out.to_string_lossy().into_owned(),
        ]);
        let text = fs::read_to_string(&out).ok();
        let _ = fs::remove_file(&mid);
        let _ = fs::remove_file(&out);
        let text = text.unwrap_or_else(|| panic!("motion failed: {res:?}"));
        let mut lines = text.lines();
        let header: Vec<&str> = lines.next().unwrap().split(',').collect();
        let il = header.iter().position(|c| *c == "LWrist_x").unwrap();
        let ir = header.iter().position(|c| *c == "RWrist_x").unwrap();
        let mut frames = 0usize;
        for line in lines.filter(|l| !l.trim().is_empty()) {
            let f: Vec<&str> = line.split(',').collect();
            let lx: f64 = f[il].parse().unwrap();
            let rx: f64 = f[ir].parse().unwrap();
            assert!(
                lx > 0.0,
                "frame {frames}: LWrist_x = {lx} is not on the low-pitch side"
            );
            assert!(
                rx < 0.0,
                "frame {frames}: RWrist_x = {rx} is not on the high-pitch side"
            );
            frames += 1;
        }
        assert!(frames > 100);
    }

    #[test]
    fn score_notes_reads_tempo_and_hands() {
        let xml = r#"<score-partwise><part><measure><attributes><divisions>4</divisions></attributes><direction><sound tempo="60"/></direction><note><pitch><step>C</step><octave>6</octave></pitch><duration>4</duration><staff>1</staff></note><backup><duration>4</duration></backup><note><pitch><step>C</step><octave>3</octave></pitch><duration>2</duration><staff>2</staff></note></measure></part></score-partwise>"#;
        let (notes, clock) = score_notes(xml, None, false).unwrap();
        assert_eq!(notes.len(), 2);
        let hi = notes.iter().find(|n| n.pitch == 84).unwrap();
        let lo = notes.iter().find(|n| n.pitch == 48).unwrap();
        assert!((hi.on_s - 0.0).abs() < 1e-9 && (hi.off_s - 1.0).abs() < 1e-9);
        assert!((lo.on_s - 0.0).abs() < 1e-9 && (lo.off_s - 0.5).abs() < 1e-9);
        assert!((clock.seconds(8) - 2.0).abs() < 1e-9);
        let (notes, _) = score_notes(xml, Some(120.0), false).unwrap();
        let hi = notes.iter().find(|n| n.pitch == 84).unwrap();
        assert!((hi.off_s - 0.5).abs() < 1e-9);
        assert!(is_score("a.mxl") && is_score("a.musicxml") && !is_score("a.mid"));
    }

    #[test]
    fn features_and_ik_are_finite() {
        let m = Model::parse(MODEL).unwrap();
        let notes = vec![
            PlayNote {
                hand: 1,
                pitch: 60,
                on: 0.1,
                off: 0.3,
                velocity: 80,
                finger: 0,
            },
            PlayNote {
                hand: 1,
                pitch: 64,
                on: 0.35,
                off: 0.5,
                velocity: 70,
                finger: 2,
            },
            PlayNote {
                hand: 0,
                pitch: 48,
                on: 0.1,
                off: 0.4,
                velocity: 60,
                finger: 4,
            },
        ];
        let hn = [build_hand(&notes, 0, &m), build_hand(&notes, 1, &m)];
        let mut feat = [0f32; FEATS];
        let mut h1 = [0f32; HIDDEN];
        let mut h2 = [0f32; HIDDEN];
        for hand in 0..2 {
            for k in 0..120 {
                let t = k as f64 / 120.0;
                features(&hn[hand], t, &mut feat);
                assert!(feat.iter().all(|v| v.is_finite()));
                let mut pred = [0f64; OUT];
                m.hands[hand]
                    .net
                    .forward(&feat, &mut h1, &mut h2, &mut pred);
                assert!(pred.iter().all(|v| v.is_finite() && v.abs() < 5000.0));
            }
        }
        // An active note puts the fingertip on the key contact point when it is reachable.
        let rest = m.hands[1].rest[0];
        let base = [0.0, 0.0, 0.0];
        let target = finger_target(&hn[1].f[0], 0.2, base, &rest, m.hands[1].contact[0]).unwrap();
        assert!((target[0] - (m.keyx_a * 60.0 + m.keyx_b)).abs() < 1e-9);
        let near = [target[0] + 10.0, target[1] + 45.0, target[2] + 35.0];
        let reachable =
            finger_target(&hn[1].f[0], 0.2, near, &rest, m.hands[1].contact[0]).unwrap();
        let lens = m.hands[1].lens[0];
        let reach = ((reachable[0] - near[0]).powi(2)
            + (reachable[1] - near[1]).powi(2)
            + (reachable[2] - near[2]).powi(2))
        .sqrt();
        assert!(reach < lens[0] + lens[1] + lens[2] - 1.0);
        let chain = ik(near, Some(reachable), &lens, &rest);
        let tip = chain[3];
        let err = ((tip[0] - reachable[0]).powi(2)
            + (tip[1] - reachable[1]).powi(2)
            + (tip[2] - reachable[2]).powi(2))
        .sqrt();
        assert!(err < 1e-3, "IK tip error {err}");
        // A target beyond reach straightens the finger to its full length.
        let far = [target[0], target[1] - 500.0, target[2] - 500.0];
        let straight = ik(base, Some(far), &lens, &rest);
        let tip = straight[3];
        assert!(
            ((tip[0] * tip[0] + tip[1] * tip[1] + tip[2] * tip[2]).sqrt()
                - (lens[0] + lens[1] + lens[2]))
                .abs()
                < 1e-6
        );
        assert!(finger_target(&hn[1].f[1], 1.0, base, &rest, m.hands[1].contact[1]).is_none());
    }
}
