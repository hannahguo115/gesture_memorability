# What Makes Co-Speech Gesture Memorable?

Data and MATLAB analysis code for:

> Guo, X. (H.), Goldin-Meadow, S., & Bainbridge, W. (2027). What Makes Co-Speech Gesture Memorable? *Psychonomic Bulletin & Review*.

The study asks what makes some co-speech gestures more memorable than others. Participants completed a recognition memory test on 360 short stimuli (20 actors × 18 segments) in one of three conditions: audiovisual (AV), visual-only (V), or audio-only (A). The analyses relate each stimulus's hit rate (HR) to its semantic content, visual form, and crowdsourced ratings.

## Quick start

1. Download or clone this repository.
2. Open MATLAB and set the current folder to the repository.
3. Run `CODES_analysisOnManuscript.m`, either in full or section by section.

Statistics print to the console, and the figures open in MATLAB.

### Requirements

- MATLAB R2024a or later (the script defines local functions between sections)
- Statistics and Machine Learning Toolbox
- Econometrics Toolbox (for `corrplot`)

## Code

| File | Purpose |
|---|---|
| `CODES_analysisOnManuscript.m` | Main script: the analyses and figures in the Results section |
| `raw_data_mediapipe_clean_data.m` | Computes gesture form features from `raw_data_mediapipe.csv` and saves `data_mediapipe.mat` |
| `exclude_old_bias.m` | Helper: removes participants (or blocks) with at least as many false alarms as hits |
| `build_stim_data.m` | Helper: recomputes stimulus-level measures after exclusions |

The main script covers, in order:

1. **Memorability across conditions:** split-half reliability, correlations between conditions, and AV memorability not explained by V and A
2. **Semantic features:** manually coded gesture and speech strategies
3. **Visual form features:** hand movement measures from MediaPipe, such as distance, direction, speed, and acceleration
4. **Rated features:** beauty, size, difficulty, typicality, familiarity, and understandability

## Data

| File | Contents |
|---|---|
| `data_av.mat`, `data_v.mat`, `data_a.mat` | Memory test data for each condition. `data` has one entry per participant; `stim_data` has one entry per stimulus |
| `data_coding.mat` | Manually coded gesture and speech strategies (`data_cd`) |
| `raw_data_mediapipe.csv` | Frame-by-frame wrist coordinates from MediaPipe |
| `data_mediapipe.mat` | Gesture form features per stimulus (`data2`) and the sampled frames they come from (`data1`) |
| `data_rating_v.mat` | Crowdsourced ratings used by default in the main script (`ratingdata_avg`) |
| `data_rating_av.mat` | Alternative ratings file; see the comments in the main script to switch to it |
| `consistency_results.mat` | Saved output of the split-half analyses |

### Key variables

- **Stimulus number:** `18 * (actor - 1) + segment`, from 1 to 360
- **`answertype1`, `answertype2`, `anstype`:** 1 = hit, 2 = miss, 3 = false alarm, 4 = correct rejection; other values are not counted
- **`hr`, `mr`, `far`, `crr`:** hit, miss, false alarm, and correct rejection rates
- **`accept1`, `accept2`:** whether each of a participant's two test blocks is included (1 = included)
- **`atypical`:** higher means less typical; the main script reverses it to `typical`
- **MediaPipe columns:** `15` is the left wrist and `16` the right wrist; `x`, `y`, `z` are in meters from the midpoint of the hips, and `v` is visibility

## Notes

- The split-half analyses use random splits without a fixed seed, so results vary slightly between runs.
- Running the main script overwrites `consistency_results.mat`; running the MediaPipe script overwrites `data_mediapipe.mat`.
- The old-response bias exclusion is commented out by default. To apply it, uncomment that section near the top of the main script.

## Citation

If you use these data or code, please cite the paper above.
