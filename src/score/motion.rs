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
const HELP: &str = "bcno-apf motion INPUT.{mid,midi,xml,musicxml,mxl} OUTPUT.csv [--model FILE] [--body [--body-model FILE] [--body-pose FILE.csv]] [--split-midi N | --left] [--bpm N] [--fps N] [--beam N]\nbcno-apf motion FINGERING.csv OUTPUT.csv --fingering [--model FILE] [--body [--body-model FILE] [--body-pose FILE.csv]] [--fps N]\n  MIDI または MusicXML/MXL の音符と運指から手と指の IK モーションを予測し、\n  120 Hz の CSV に書きます。出力は keyboard frame の 21 マーカー×両手（x,y,z mm）。\n  出力先は新規ファイル。--model 省略時は同梱の models/sky-motion.model を使います。\n  既定は BEM-1 の両手同時探索（自動の手・指の割り当て）。--split-midi N は閾値で\n  手を固定し、--left は左手単独譜用です。MusicXML/MXL では音符を楽譜から読み、\n  テンポは sound tempo（--bpm で固定）を使います。--fingering は SKY-Piano の\n  fingering.csv(.gz) と同じ列（onset,offset,pitch,hand,finger）を使います。\n  --body を付けると、肩・肘・手首・手・胴・頭の18マーカー（MOSA モデル）も\n  同じ keyboard frame で追記します。--body-model FILE でモデルを差し替えます。\n  --body-pose FILE.csv で奏者の基準姿勢を渡すと、モデルの平均姿勢の代わりに\n  その姿勢を使います。CSV には18マーカーの x,y,z 列が必要で、複数行の平均を使います。
  --body-auto を付けると、MIDI の音符統計から奏者の基準姿勢を自動推定します（実験的）。";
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
    10.28705770049143,
    7.3530011320833735,
    15.670220999531189,
    -1.2101517981927525,
    14.19776792596581,
    7.496786228524186,
    8.024109089181085,
    12.427146105960567,
    -10.24481264795498,
    -0.3037754312633183,
    19.138787166356792,
    -17.031478689737252,
    -9.248762170767675,
    -7.462735395024135,
    -2.918849706145274,
    -7.425784919566633,
    -2.809913801582436,
    -14.211278654643364,
    -7.806781097014248,
    10.514465668037527,
    -14.273549741269726,
    -20.556236964179877,
    5.212095454305449,
    -2.0599805641957767,
    4.048792876357922,
    20.648878673237704,
    -1.4191751681805478,
    -9.877183013120643,
    14.644037594610973,
    -14.465338456042014,
    6.376680836945237,
    18.897332649614725,
    -2.789237577779289,
    6.729217946789774,
    12.215599945892478,
    -0.8567789095025395,
    10.046616987321386,
    14.741869446861264,
    3.872104133816113,
    -5.924046992009471,
    15.178799894301784,
    -12.923144641718572,
    -9.426946769819612,
    -11.963393515560094,
    -21.927025855053557,
    -44.998109058943925,
    -5.989985414419735,
    7.361149819648886,
    -45.88483247602672,
    -12.047079892450906,
    0.5145556888346992,
    -46.94526345993796,
    -2.7040473310020667,
    9.594165619910973,
    -18.231523133240984,
    5.60868970660263,
    -6.65879129733991,
    -9.51880555122048,
    -0.9278739156844371,
    -0.44411800711653726,
    -17.887072234110235,
    -1.7285897065894997,
    10.244476830315353,
    -10.688054618225785,
    -6.626493658594777,
    15.792971533483556,
    -4.011807216868691,
    11.271710955360097,
    6.810529257565905,
    -4.891994712215061,
    12.701419103693485,
    19.55637959182495,
    -4.510926162550712,
    1.1260868359127394,
    13.463327128846673,
    3.4360488285099913,
    8.524769076662503,
    8.459765491867422,
    -15.74778156121414,
    -4.742701447236739,
    4.917723387114592,
    -1.7104056185198235,
    -8.332745548974707,
    9.860314331955138,
    -12.179091185791558,
    -7.3056078726165,
    3.425280857193264,
    -11.020397675659797,
    -3.95687436316329,
    -0.42940693957462994,
    -12.058201743490526,
    -5.4317557329223245,
    -0.1071984093958038,
    -3.088734126645156,
    -3.1693654291135966,
    11.841645786770314,
    -0.1827488697611237,
    12.433991821761865,
    13.62968300720637,
    26.854348530912567,
    4.329758767870835,
    -6.426227275831502,
    29.264045503500483,
    10.911959640865115,
    -1.9688546518768404,
    32.1829806035642,
    0.2150017436788354,
    -4.768093393385408,
    -2.2855085053276665,
    9.852634150838583,
    0.973685356093576,
    -0.5869486032440356,
    7.700370290524935,
    1.8736288296696493,
    -3.3377801193264407,
    7.420551356402832,
    2.7085395373729035,
    0.9177960955151194,
    7.05461048756734,
    4.102052331573141,
    0.20736017128482465,
    8.23913747005319,
    3.686707291228522,
    -1.740911408727291,
    11.540653196052709,
    8.976783633257872,
    1.2816496801990196,
    12.486044958565808,
    1.920838300769761,
    -0.14693676203198822,
    12.913177192150409,
    5.770005545894176,
    -2.490748403574009,
    9.75336738138289,
    4.072725128350582,
    -2.453703530105897,
    6.307976518199727,
    1.1437658337379688,
    -8.311249682178238,
    5.749783770935968,
    3.573478318114151,
    -8.295629537317854,
    6.664039417941761,
    1.1437602880536062,
    -7.521922494109575,
    5.622911886968247,
    1.7097309411738781,
    3.509149668098097,
    12.629971034276561,
    0.748881885473939,
    11.4240702588671,
    18.904716277711238,
    -4.640773957758326,
    19.611456718251585,
    10.249247079839323,
    -3.819779477307992,
    21.707895263886098,
    13.626723454782589,
    -3.630403787897955,
    25.380764654807066,
    8.487100679745776,
    -0.11045406138210986,
    0.7015371205319687,
    -7.694195886862448,
    -1.3598980444498832,
    0.26807697172822587,
    -6.107997982022737,
    -1.8881674095824086,
    1.382175932394772,
    -5.16248874802394,
    -0.10715013996295483,
    -0.6011008056635044,
    -4.849784239615259,
    -1.0551325030762246,
    -0.6013150620235134,
    -5.5383511761577875,
    -1.8365961065934475,
    0.9424449364993561,
    -7.801230784271268,
    -8.375914686862012,
    -1.0360676964693127,
    -14.534077227472519,
    3.0542053599439702,
    2.219583638499378,
    -13.209393818463461,
    -4.067802982060513,
    0.9425411306133856,
    -10.446842949166403,
    -2.097456396240623,
    5.8955237561695,
    -8.60577864745511,
    1.114739897424399,
    8.144833331133022,
    -9.060575753017758,
    -2.335302661417077,
    7.2723889155821,
    -8.103602016729484,
    -2.2487064498470257,
    5.972097991927749,
    -7.701950353358511,
    -3.741294653792371,
    -3.3560334822596705,
    -11.871004159286123,
    1.5563976873945498,
    -13.178092767355649,
    -16.78635604404859,
    6.433638757679342,
    -18.440001712863552,
    -10.339272460380359,
    2.7708476598377727,
    -20.049467847047353,
    -11.945232324913352,
    1.9124353380142787,
    -22.447858561510515,
    -8.529198437352653,
    -2.287648745374878,
    -7.414504266611056,
    -2.0848726446249484,
    2.5526704060404386,
    -10.006361605352136,
    -1.057296862952259,
    0.4260117018049452,
    -8.427780623694902,
    -1.8010650490684252,
    -2.4041113733694166,
    -12.334660405135626,
    -1.5840060491023138,
    -4.470148494576579,
    -11.944118649010385,
    -3.8666210086996373,
    -2.083407743855522,
    -7.942914730814671,
    -4.963698363119778,
    -3.049021619346801,
    -14.11336326225608,
    2.863781444305572,
    -6.008329993382091,
    -14.646401297945577,
    -0.12356021037768064,
    -2.16472457131527,
    -9.925752245994255,
    6.665241066838987,
    -3.1919238997849213,
    -27.041808673667685,
    14.02046303466972,
    -2.303698653696247,
    -33.33546783882098,
    7.732389386441233,
    -2.453658140479175,
    -34.29873794220158,
    8.11217313695441,
    1.4372605377781542,
    -34.109020062850476,
    7.538547915659679,
    2.242660432801287,
    -12.143127352206228,
    -2.994319599155453,
    -2.711867926657913,
    -18.433334420494283,
    -8.305474498346634,
    -5.5973185336178215,
    -33.939465729176625,
    0.5832800129434368,
    3.0454902219128597,
    -35.995305860732124,
    -4.260752241030978,
    1.6577804538990188,
    -38.243837310970875,
    0.3652774370212377,
    3.6328229441461137,
    1.1164388505807,
    5.247481299717906,
    0.34202471278544394,
    0.520146253851911,
    3.2119212080768897,
    0.215828237231605,
    1.4924103358856446,
    3.2116241177711986,
    0.36384901338808207,
    0.9388938292579001,
    1.873031574201674,
    0.6300963385478527,
    1.4096803756268887,
    2.8003663468721274,
    1.4367642800621543,
    -0.057524551813968414,
    9.623994646154708,
    3.000594352297604,
    2.0456809351703034,
    6.019283776915659,
    -0.4712476261465557,
    -1.120252127683081,
    9.829707407663438,
    3.175739833659544,
    1.4645758083574723,
    8.806966215329533,
    1.799409368484333,
    -2.840728233676322,
    10.554424222241762,
    -1.3735640953896364,
    -6.402164262153789,
    10.759582967731271,
    -0.37677319539465515,
    -6.4894889412972265,
    10.561519970547373,
    -0.3246633440274114,
    -5.7036234183548045,
    9.685711450071954,
    0.5269297412454044,
    3.1834464637122593,
    9.40744558199771,
    -1.1116970023970782,
    12.826282054328882,
    16.572790420516377,
    -5.917139521865626,
    18.031413002547872,
    11.223883506116275,
    -2.6206915033387004,
    18.938364208701387,
    12.907383146760186,
    -2.636342226077432,
    21.76164355930371,
    10.262187076880506,
    1.0038535484048792,
    -0.12500790474556966,
    -9.822707067687736,
    0.5815249067973884,
    -0.5533090984638541,
    -7.638201018895623,
    0.7826315616311141,
    -4.972579843416498,
    -9.74967608896371,
    2.9248847239371027,
    -5.252539313458598,
    -8.295214251986096,
    3.0512389808268736,
    -5.522017227581122,
    -6.705950182851994,
    1.6990419531555478,
    -3.20218988755259,
    -12.815421290411058,
    1.0443865588272703,
    -5.042847314483578,
    -2.7671702842624164,
    -0.26276358643553294,
    -3.4851724172736303,
    -10.471415367444918,
    0.7425011785831089,
    -4.580737308488836,
    -6.619039548052722,
    0.879154903436379,
    -14.749184774807269,
    -0.5446359283229463,
    4.385108742302758,
    -24.580302598947434,
    -8.831189452740663,
    4.3923704215715205,
    -25.231078661785666,
    -5.744899788366159,
    4.481828244687081,
    -26.013022037829217,
    -7.783216383051269,
    2.1620341993205625,
    -5.647312603169279,
    -6.621998514624098,
    3.255172018154688,
    -5.0123826837498875,
    -6.287833494838345,
    4.569927483474581,
    -6.760936832541464,
    -6.444379119799711,
    4.013221473216607,
    -6.7011963641968135,
    -6.3120027533350695,
    3.594079581758351,
    -7.570636018552904,
    -5.858187564707661,
    0.35489936640383923,
    -11.130647267863296,
    -5.1211670780386775,
    -19.204716587358543,
    0.5036217308547277,
    -11.565821508480536,
    -11.32023683423476,
    -5.738233003117842,
    -8.357871111319398,
    6.214080728487081,
    3.0220843150542605,
    -14.897197878621693,
    12.447838948321301,
    10.880631105559925,
    13.38253501450622,
    -0.3245507997209425,
    9.819856002167247,
    7.685991733095038,
    8.749293237140968,
    8.916978660265249,
    -8.928999233199617,
    12.689392980393386,
    23.453116874501063,
    -2.9712379016730197,
    -3.3144984057418077,
    -1.2827964379921042,
    -18.695732347155946,
    -2.673017425679607,
    11.250451540831978,
    -18.451649341760085,
    16.34759004829587,
    -6.934645272136958,
    -26.16029260985855,
    2.948201925367504,
    -8.698715106394847,
    -18.882475701494993,
    2.481330682158324,
    -12.759521880112926,
    -20.72124561649773,
    -2.6171800679557613,
    5.574582989110112,
    -13.624026540967414,
    10.563346872554556,
    2.970906127793736,
    1.7756974161447592,
    25.01307548665793,
    37.360766956626996,
    -3.18741377374804,
    -4.931951193895696,
    37.784317918514596,
    2.1474916058777014,
    1.8381217619760877,
    38.20483492539525,
    -6.082217223544658,
    -8.950334393600873,
];
const AUTO_POSE_INTERCEPT: [f64; 54] = [
    -18.3494607304338,
    221.04483868151024,
    492.18470430069584,
    69.19172300088765,
    224.85394708701946,
    495.1241537431569,
    -23.22537058953074,
    398.1530335370677,
    499.3414962655671,
    55.926155739629216,
    406.77017565804977,
    502.0691673945015,
    21.841202498144913,
    453.18459429929754,
    377.2556526276651,
    15.700452429915021,
    559.7044889811239,
    174.84690272234462,
    24.50929341557987,
    343.3920556089617,
    278.7072854421849,
    22.862705243944166,
    342.03360113511076,
    83.29373318511709,
    -149.45735207483946,
    411.73014749622126,
    330.55953615235427,
    -236.33566952465944,
    357.01197701251994,
    74.67715480815863,
    -86.10558577723653,
    174.0240690116598,
    45.4379437682642,
    -147.85885931975358,
    150.1189283451801,
    13.732771616860632,
    -80.51882431198112,
    88.31816588622536,
    47.60675397032745,
    204.33551065261003,
    422.26455007874443,
    326.9377827647731,
    268.52277818620115,
    362.8922955836476,
    59.1366032343207,
    134.1759014872793,
    177.5242313471388,
    43.025877906014564,
    194.99726247578627,
    155.83796413895038,
    9.96548679775658,
    135.10004840536266,
    84.48599862814899,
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
            let sd = AUTO_POSE_STD[i];
            let sd = if sd.abs() < 1e-12 { 1.0 } else { sd };
            x[i] = (features[i] - AUTO_POSE_MEAN[i]) / sd;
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

fn build_hand(notes: &[PlayNote], hand: usize, model: &Model) -> HandNotes {
    let mut per: [Vec<Ev>; 5] = Default::default();
    for n in notes.iter().filter(|n| n.hand == hand) {
        if n.finger >= 5 {
            continue;
        }
        per[n.finger].push(Ev {
            on: n.on,
            off: n.off,
            x: model.keyx_a * f64::from(n.pitch) + model.keyx_b,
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
            eprintln!(
                "BODY_AUTO features n={:.0} dur={:.3} pitch_min={:.0} pitch_max={:.0} pitch_mean={:.2} pitch_std={:.2} hand_ratio={:.3} density={:.3}",
                feats[0], feats[1], feats[2], feats[3], feats[4], feats[5], feats[6], feats[7]
            );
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
