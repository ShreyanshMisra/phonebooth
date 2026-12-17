# Pass Rush in a Phone Booth

*When a tackle skips timed agility drills, which turns deserve another look on film?*

---

## 1. Eleven picks apart

Seattle drafted Byron Murphy II at [pick 16](https://www.nfl.com/draft/tracker/2024/rounds/1) in 2024; Arizona took Darius Robinson at pick 27. Both ran the forty (4.87 and 4.95 seconds), yet neither recorded a three-cone or short shuttle.

Watch Murphy at 7.5–7.8 seconds in Four-Bag Agility. His 95th percentile (p95) turning acceleration hits 4.63 m/s² against Robinson’s 1.70, driving most of their two-drill gap (5.52 versus 3.41 m/s²). Look at the physics: Robinson cut a sharper corner (curvature 2.18 m⁻¹ versus 1.49), only much slower (1.40 versus 1.93 m/s). Turning acceleration grows with speed squared times curvature, so Murphy won by carrying speed while redirecting 297 pounds.

[Figure 1]

Over two seasons Murphy earned pressure on 58/580 interior rushes (10.00%) versus 5/250 (2.00%) for Robinson. Arizona drafted a [hybrid lineman](https://www.azcardinals.com/news/with-first-round-pick-no-2-cardinals-take-darius-robinson) whose [calf injury](https://www.azcardinals.com/team/players-roster/darius-robinson/career) interrupted his rookie year, so roles differed. Even in year two alone, Murphy led 9.77% to 3.18%.

## 2. Measuring the turn

Of 118 Combine defensive linemen in 2023–25, 52 matched to NFL defensive or nose tackles, including 14 undrafted players. By 2025, 17 of 23 tackles (73.9%) lacked a three-cone time, and 16 (69.6%) lacked both agility drills. Blank cells cannot distinguish an opt-out from a scratch. Yet 51/52 completed both Four-Bag Agility and Body Control (Payton Page ran Four-Bag alone).

[Figure 2]

Rounding a guard means changing direction without stalling. Acceleration along the path tracks braking or bursting; perpendicular acceleration (`v · ω`) captures turning under speed.

I smoothed 10 Hz positions with a zero-phase 2.5 Hz Butterworth filter, kept frames between 1.5 and 12.5 yd/s (capping spikes above 25 yd/s²), and averaged rep p95 turning magnitude by drill. Fifty of 52 tackles peaked after halfway in Four-Bag, and median drill time shrank from 11.4 seconds in 2023 to 9.3 in 2025, showing setup and pacing vary by class.

To form the phone-booth score (PB), I standardized each drill within draft class and averaged available drills. Study tests compare tackles against tackle peers; the scouting board compares all measured Combine linemen so scouts need not guess eventual NFL alignments.

## 3. Does turning predict pressure?

I counted regular-season interior pass snaps with a clean snap anchor and pass outcome (including sacks and scrambles, dropping penalties). Credited pressures exclude ten flagged unblocked snaps (leaving 540/7,419).

Forty-two tackles played inside; 24 reached 100 opportunities (506 pressures on 6,665 snaps). Adjusting for draft pick, forty, weight, arm length, and Next Gen Stats athleticism and final grades, Body Control (+0.65) and Four-Bag Agility (+0.55) led partial rank correlations, followed by Run the Hoop (+0.50 across 21 players). Holding out each class, choosing the top two drills recovered Body Control and Four-Bag all three folds; testing all 15 pairs jointly picked them twice (Hoop replaced Four-Bag in 2024).

[Figure 3]

To prevent small-snap backups from skewing fits, I fit a hierarchical beta-binomial model over those six controls with year-to-year shrinkage across held-out classes. Weighted R² scores predictions against each test class’s pooled average, so missing class-wide shifts puts even the training mean below zero (−0.189).

Adding tackle PB to the six controls pushed held-out R² to +0.475. Against five traditional Combine measures (10-yard split, broad jump, vertical, weight, arm length), PB raised full-cohort R² from −0.646 to +0.261.

Here is the catch: five 2025 tackles missing timed drills caused 45.2% of that traditional error. Refitting on the 19 complete-measurement tackles (5,792 snaps) put traditional drills alone at +0.504—versus +0.595 with tackle PB and +0.477 using pre-draft all-DL peers. Positional tracking helps when tests are missing; it does not clearly beat a full testing sheet.

Two further limits check overconfidence. Exploratory PB alone scored +0.610 (a +0.136 edge over the primary model, 95% interval −0.087 to +0.366), yet it drops sharply outside p95: p90 scores +0.094, p99 +0.199, and all-DL scaling +0.346, because p95 rests on roughly four peak frames per drill. Weighting players equally lowers the primary model to +0.219, within-2025 R² drops to −0.682, and only nine high-snap tackles ran both agility drills—too few to replace the three-cone.

## 4. Beating the throw

Across 42 tackles, 7,427 of 7,429 snaps had clean snap anchors. Treating throw release, dropback end, play end, or tracking end as competing risks through four seconds, upper-quarter tackles generated pressure by three seconds on 5.13% of snaps (143/2,786), versus 3.42% (106/3,101) for the middle half and 2.34% (36/1,540) for the bottom quarter.

[Figure 4]

Aligning clocks to milliseconds showed 15 apparent late pressures tied the release timestamp. Counting ties as wins leaves 444 strict events; letting the throw win leaves 429. Both give a hazard ratio (HR) of 1.29 per SD of PB controlling for scouting and play context (1.30 dropping throw time). Five-plus rushers versus four showed no real interaction (1.005, 95% interval 0.827–1.221).

Yet rookie survival concentrated in 2024: rookie HRs were 1.01 (2023), 2.28 (2024), and 0.98 (2025). Dropping 2024 lowers the overall HR to 1.14, crossing one.

Pressure also never guarantees a stop. In Seattle–Arizona (game 2025110908, play 298; Q1 10:49), Murphy aligned inside on a five-man rush and pressured in 2.2 seconds—yet Jacoby Brissett still completed a 24-yard pass to Trey McBride.

Does drill movement travel to Sundays? Among 37 tackles with 20+ clean rush windows, PB correlated +0.46 with median NFL turning p95 through 1.5 seconds (+0.19 at 1.0 second, though longer windows select longer rushes). Adjusting for game speed, weight, and class trimmed 1.5 seconds to +0.24.

## 5. How much mass moved?

Body mass times two-drill p95 estimates net turning force. Tracking cannot measure pad impact at contact, so equal-force curves simply place light fast movers and heavy nose tackles on one mechanical scale.

[Figure 5]

At 366 pounds, T’Vondre Sweat generated 825 N and pressured on 38/424 snaps (8.96%); Alfred Collins generated 529 N for 8/219 (3.65%). Joshua Farmer hit 4.98 m/s² yet posted 3/86 (3.49%)—an immediate prompt to watch film and ask whether he turned before or after the pocket closed.

[Table 1]

## 6. Would it change a draft board?

To test draft decisions without hindsight draft pick, I ranked each class using five controls plus latent drill grades (all-DL peers, trained on tackles with 20+ snaps). Picking each class’s rounded-up top quarter among missing-agility tackles chose 11 of 35 prospects; six overlapped with the baseline board. Baseline put all 11 inside versus 9 with PB.

Pooled pressure rate rose from 257/3,151 (8.16%) to 283/3,015 (9.39%)—a +1.23 percentage-point gain across 100,000 paired player draws (95% interval +0.10 to +3.43). Yet total production moved just +2.36 pressures per pick (−10.98 to +15.71), with 2023 supplying all net gains (+37) while 2024 (−5) and 2025 (−6) dipped.

[Figure 6]

Banning future-season peeks, prior-only missing-agility boards chose the same four tackles in 2024 (140/1,511). In 2025, rate nudged up (6.10% to 7.07%) while pressures slipped from 41/672 to 39/552 (5 observed players down to 4).

Across all tackles, operational GM R² was −0.054 (versus −0.637 without drills), and prior-only correlation fell from +0.61 in 2024 to −0.17 in 2025, where unobserved Junior Tafuna displaced Collins. Rookie-only PB correlations ran +0.50, +0.69, and +0.24 (+0.01 at 40+ snaps in 2025). Across 6,514 unique non-screen plays (519 pressured), offensive EPA averaged 0.520 lower with pressure (95% interval 0.368–0.673) adjusting for down, distance, and yard line—an associative benchmark, not proof of draft value.

Before changing Combine procedures, pilot two reps with fixed bag spacing, balanced order, and logged rest; today only 2/111 Body Control and 0/112 Four-Bag athletes have repeats. Verify repeatability first, then test the frozen rule on an unseen class.

## 7. Practical limits and how scouts should use this

Three tackles supplied 34% of primary snaps; refitting without them drops primary R² to +0.114. Conditioning on NFL tackle alignment introduces hindsight, though filtering pre-draft strictly by weight (≥ 280 lb, 30 linemen, 9,035 snaps) still yields +0.275 for ridge plus PB. External PFR ranks agree (+0.591, permutation p = 0.007) even while out-of-sample R² stays negative (−0.414), and tackle-versus-edge differences remain inconclusive.

Use PB to filter tape, not override a board. When an interior tackle skips the three-cone and shuttle but flashes top-tier positional turning speed, pull his four-man rushes first—checking whether his hips stay live and his speed holds around the corner while the guard stays square.

[Table 2]

The Kaggle notebook verifies attached summaries and renders precomputed figures and tables; full feature and model regeneration uses the inputs described in the source package.

[Project repository](https://github.com/ShreyanshMisra/phonebooth) (planned) · [Source package](source.zip) · [Offline companion](companion.html) · [Planned companion site](https://phoneboothnfl.vercel.app/)

NFL Combine and game tracking. Adapted participation and charting by [FTN Data](https://ftnfantasy.com/data) via [nflverse](https://github.com/nflverse/nflverse-data), shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Additional statistics from [Pro Football Reference](https://www.pro-football-reference.com/).