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
| `CODES_analysisOnManuscript.m` | Main script: the analyses and figures in the Results section of the manuscript |
| `raw_data_mediapipe_clean_data.m` | Computes gesture form features from `raw_data_mediapipe.csv` (coordinates extracted using MediaPipe) and saves `data_mediapipe.mat` |
| `exclude_old_bias.m` | Helper: removes participants (or blocks) with old-response biad (at least as many false alarms as hits) |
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
| `data_coding.mat` | Manually coded gesture and speech strategies |
| `raw_data_mediapipe.csv` | Frame-by-frame wrist coordinates from MediaPipe |
| `data_mediapipe.mat` | Gesture form features per stimulus |
| `data_rating_v.mat` | Crowdsourced ratings on visual-only stimuli (used in the manuscript) |
| `data_rating_av.mat` | Crowdsourced ratings on audiovisual stimuli (see supplementary materials) |
| `consistency_results.mat` | Saved output of the split-half conssitency analyses |

## Citation

If you use these data or code, please cite the paper above.
