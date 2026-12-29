# Mockingbird

You heard a bird but could not record it. Can you say “di-ga, gu, qi-qi”, hum or whistle what you remember and find the bird? **The goal is worldwide identification from human imitations, including species with no human training examples.** Mockingbird learns how timing, pitch movement and sound quality relate across human and bird sounds. New species can join the search through field recordings alone.

The current research library has **197 species and 3,083 overlapping windows from 763 audio files**. The new China selection includes 63 species. Species search is experimental. Human species evaluation covers one performer and ten species. There is no human accuracy estimate for the newly added Chinese birds.

[字音、哼唱和滑窗测试](resources/SLIDING_SEARCH.md) · [Earlier worldwide search and China results](resources/GLOBAL_SEARCH.md) · [Original benchmarks](resources/RESULTS.md) · [Public data audit](resources/PUBLIC_AUDIO.md)

## Search by simulating human imitation

**Can a bird join the search before anyone has imitated it?** This branch builds a non-neural search program from bird sounds alone. It models how a person might merge fast notes, pick out accents or repeat a short phrase. Try the same sound as “滴嘎咕”, a hum or a whistle. The program compares timing and relative pitch without transcribing syllables.

[人模仿鸟叫时会保留什么](resources/IMITATION_MECHANISM.md) describes the assumptions, feature search and tests. This is an experimental app. In a 197-species test with one performer, the simulated patterns ranked the correct species first 7 times in 100. The [earlier four-feature program](resources/PROGRAM_SEARCH.md) got 11 and the original app got 30. The regional tests use simulated human sounds.

For a new checkout, use Python 3.11 and curl. These commands restore public recordings for local research. The BirdVox archive bundles both sides of the experiment. Only bird stimuli are exported below. The pinned list of recordings used earlier BirdNET screening. Building this index and searching it require no neural model or online inference.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-program.txt
export PYTHONPATH="$PWD/src"
python scripts/00_setup/prepare_birdvox.py --stimuli-only
python scripts/00_setup/fetch_gallery.py
python scripts/03_global_search/collect.py
python scripts/06_imitation_mechanism/build.py
streamlit run program_app.py --server.address 127.0.0.1 --server.port 8502
```

If `data/06_imitation_mechanism/v1/patterns.npz` and the audio files are present, run only the last command in the environment. Choose a search range, then record or upload up to 120 seconds. Results show the closest reference interval and the matching imitation pattern. A practice player appears if the separate regional test files are present.

To compare the earlier four-feature program on the same input, run `python scripts/00_setup/fetch_imitation_audio.py dev` and `python scripts/05_program_search/build_index.py` in the same environment. Restart the app and use **识别方法**. This optional version uses human examples for calibration. The original application remains available below.

With the four-feature index in place, run `python scripts/00_setup/fetch_imitation_audio.py vis fg` and `python scripts/08_timbre/build_timbre.py` to try **四项特征＋音色（实验）** on the same clip. The extra cues helped with broad sound categories. They did not improve first-place species identification on BirdVox. See [音色实验与真人对照](resources/TIMBRE.md).

## Use the fitted local app

From the project folder with the research environment and data installed, run

```bash
.venv/bin/streamlit run streamlit_app.py --server.address 127.0.0.1
```

**Try 白头鹎 first.** Choose **Practice · 听声模仿**, play a Light-vented Bulbul recording, then imitate one phrase. The first recording lasts 29.6 seconds. Select **跳到参考片段** to jump to the phrase around 19.2 seconds. The practice sound and search references come from different observers for that species. Switch between ten common birds, the 63-species China selection and the full library. The target affects the feedback after the search. It is never a model input.

- **Species** searches the selected library. Chinese and English names are searchable for the new species. Enter a shortlist to restrict the candidates.
- **Practice · 听声模仿** offers 93 full field recordings for 白头鹎、珠颈斑鸠、喜鹊、灰喜鹊、八哥、画眉、鹊鸲、树麻雀、乌鸫、大山雀.
- **Sound type** ranks 11 categories such as hoots, coos and caws.
- **Song examples** aligns relative pitch and loudness with the ten-species BirdVox collection.

**No whistle needed.** Choose **字音 / 哼唱** for ordinary syllables or humming and **只比节奏** for noisy beats. You can change modes on the same input. Species and practice accept up to two minutes. The matcher advances through overlapping windows, keeping their order. The players show the approximate reference interval and let you listen beyond it. The 520 MultimodalBirds files contain just three seconds each.

To try the benchmark recordings without a microphone, select **Species → All species → Try a public imitation**. Clear any recording or upload to see this menu. The public sound-type demonstration uses a separate ten-label fit. The search excludes each BirdVox stimulus when playing its human imitation.

Listen to the candidates before drawing conclusions. The app will rank an audible sound even if its source is missing from the library. It does not estimate the probability that a bird has been identified.

The new path accepts a recording or upload for the current search only. It never saves that query as training data. No Xeno-canto key, contribution account or self-recorded dataset is needed. Use the sidebar for the original model. A fresh checkout defaults to the original app until the research files have been built.

## Reproduce the public-data experiment

Use Python 3.11 and curl. These commands fetch the public audio selections, verify them and fit the models locally.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-retrieval.txt
python scripts/00_setup/prepare_birdvox.py
python scripts/00_setup/fetch_imitation_audio.py vis fg sk dev eval
python scripts/00_setup/fetch_gallery.py
python scripts/02_retrieval/experiment.py
python scripts/03_global_search/collect.py
python scripts/03_global_search/prepare.py
python scripts/03_global_search/train.py
python scripts/03_global_search/check_transfer.py
python scripts/04_sliding_search/build.py
python scripts/04_sliding_search/train_voice.py
python scripts/04_sliding_search/calibrate.py
python scripts/04_sliding_search/evaluate.py
python scripts/04_sliding_search/check_prompts.py
python -m pytest -q tests scripts/07_tests
```

The third stage restores 493 pinned iNaturalist recordings, screens them and builds the global matcher under `data/03_global_search/china_v1/model/`. See `transfer.npz` for the index, `metrics.json` for results, `china_gallery.csv` for references, and `held_out_birds.csv` for excluded practice and test birds. The earlier 134-species index remains in its original directory.

The fourth stage creates `data/04_sliding_search/v1/`. Run the first three stage-four scripts in order to build the full recordings and window index, fit the timing models and calibrate the reference scores. The app checks that the fitted files belong together. The last two scripts report per-query species ranks and a separate five-way recording test. The [evaluation report](resources/SLIDING_SEARCH.md) separates human examples, synthetic stress tests and original field recordings. The 63 regional species were excluded from the timing fit.

The ZIP downloader reads selected members using HTTP byte ranges and checks their CRCs. Rerunning skips verified audio. Data stay under `data/00_setup/`. In `data/02_retrieval/v1/`, see `metrics.json` for benchmark scores, `queries.csv` for matching and exclusion of text-only prompts from pair training, `references.csv` for provenance and `gallery.csv` for the searchable species. The local models are `sound_model.npz` and `reference_index.npz`. The separate evaluation weights and example paths are in `public_examples.npz`. The original checkpoint stays in `artifacts/`. Raw recordings and research artifacts are excluded from Git. Review source terms before sharing or hosting this research build.

## Original ten-species workflow

The original Streamlit entry points remain available for prediction, admin and public contribution.

- a public prediction app for end users
- a private collection/training app for admins
- an optional public contribution app for citizen-science uploads backed by Supabase

This first version is intentionally narrow:

- 10 common North American species
- Streamlit front end
- separate public and private apps
- hierarchical PyTorch sequence model that preserves phrase order instead of relying on blind clipping
- trained on bird-reference audio plus human mimic audio
- evaluated on held-out human mimic recordings only

## Disclaimer

This is a vibe-coding project currently under development.

## Original species

- American Robin
- Northern Cardinal
- Blue Jay
- Mourning Dove
- Black-capped Chickadee
- Carolina Wren
- Red-winged Blackbird
- American Crow
- House Sparrow
- Downy Woodpecker

## Repo layout

- `streamlit_app.py`: public prediction app
- `contribute_app.py`: public citizen-science contribution app
- `collector_app.py`: private collection + training app
- `train.py`: trains the sequence model and writes a PyTorch checkpoint
- `scripts/download_xeno_canto.py`: downloads a small, attribution-aware dataset
- `src/mockingbird/`: reusable app, audio, feature, and inference code
- `data/species.csv`: the MVP species list and UI hints
- `artifacts/`: trained PyTorch checkpoint + metrics
- `supabase/mimic_submissions.sql`: one-time schema setup for the public contribution app

## Original model setup

Create a virtual environment and install the package:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
```

Download a compact dataset:

```bash
python -m mockingbird.cli set-xc-key your_key_here
python scripts/download_xeno_canto.py --per-species 10
```

Xeno-Canto's current metadata API requires an API key for search. Audio download links are still public, but the repo's downloader now expects one of:

- a saved local key in `.mockingbird/secrets.toml`
- `XENO_CANTO_API_KEY` in your environment
- `--api-key` passed directly

By default, the downloader now accepts `BY`, `BY-SA`, `CC0`, `BY-NC`, and `BY-NC-SA` recordings for local experimentation. If you want the stricter open-license-only set, use:

```bash
python scripts/download_xeno_canto.py --per-species 10 --strict-licenses
```

Train the sequence model:

```bash
python train.py
```

If you collect human mimic examples in the private admin app, they are automatically saved under `data/human_mimics/` and the training script will include them on the next run.

If you have not downloaded bird-reference audio yet, the trainer can still learn from your own mimic dataset once you have examples for at least two species.

Run the public prediction app:

```bash
streamlit run streamlit_app.py
```

Run the private collection/training app:

```bash
streamlit run collector_app.py
```

Run the public citizen-science contribution app:

```bash
streamlit run contribute_app.py
```

## Streamlit deployment

This repo is set up for Streamlit Community Cloud:

1. Push the repository to GitHub.
2. Confirm `artifacts/mockingbird_sequence.pt` exists, or train the model in advance and commit the small artifact.
3. In Streamlit Community Cloud, deploy `streamlit_app.py`.
4. If you want larger uploads, adjust `.streamlit/config.toml`.

Keep `collector_app.py` private and run it only locally or in an internal deployment.

If you want a public contribution portal as well, deploy a second Streamlit app from the same repo using `contribute_app.py` as the entrypoint.

## Collecting a human imitation dataset

The private admin app includes a **Collect Data** workspace and a **Train Model** workspace.

Recommended format for each example:

1. Choose the target species.
2. If available, pick a specific downloaded reference clip for that species.
3. Record one short imitation from your microphone.
4. Save the example.

Each saved row stores:

- target species
- your recorded mimic path
- optional paired reference clip path / URL
- performer alias
- notes

That makes it possible to fine-tune the model with your own imitation data without needing a separate annotation tool.

If you do not have a Xeno-Canto API key yet, you can still use the private collection app right away by:

1. choosing the target species manually
2. optionally uploading the exact bird reference clip you want to imitate
3. recording your mimic from the browser microphone
4. saving the paired example locally

## Local secrets

To store the Xeno-Canto key once for this repo without exporting it every session:

```bash
python -m mockingbird.cli set-xc-key your_key_here
```

This writes a gitignored file at `.mockingbird/secrets.toml`.

If you prefer, the package will also read `.streamlit/secrets.toml` and the `XENO_CANTO_API_KEY` environment variable.

## Supabase contribution backend

To accept public imitation uploads on Streamlit Community Cloud, use `contribute_app.py` with Supabase.

1. Create a Supabase project.
2. Run the SQL in `supabase/mimic_submissions.sql`.
3. In the Streamlit app settings for `contribute_app.py`, add secrets like:

```toml
[supabase]
supabase_url = "https://YOUR_PROJECT.supabase.co"
supabase_secret_key = "YOUR_SECRET_KEY"
supabase_bucket = "mimic-audio"
supabase_table = "mimic_submissions"

prediction_app_url = "https://YOUR-PREDICTION-APP.streamlit.app"
contribution_app_url = "https://YOUR-CONTRIBUTION-APP.streamlit.app"
```

The contribution app stores uploaded audio files in Supabase Storage and submission metadata in the `mimic_submissions` table. Keep `collector_app.py` private for training and local admin work.

To pull approved public contributions back into your local training folder:

```bash
python scripts/sync_supabase_contributions.py --review-status approved
```

That command downloads consented submissions into `data/human_mimics/supabase_imports/` and writes a training-ready CSV at `data/human_mimics/supabase_imports.csv`.

After that, `python train.py` will automatically include both:

- your local/private `data/human_mimics/metadata.csv`
- synced public `data/human_mimics/supabase_imports.csv`

## Model approach

The current model is a hierarchical PyTorch sequence classifier designed around your real task:

- input: human imitation
- output: bird species

Key design choices:

- recordings are split into **phrases by silence**, not blind fixed clips
- each phrase is represented by a **log-mel sequence** over the whole phrase
- the model also extracts a **note-sequence branch** using pitch tracking, note durations, gaps, onset peaks, and relative pitch intervals
- a dual-branch phrase encoder fuses:
  - time-compressed spectrogram sequence
  - note-token sequence
- a second recording-level Transformer keeps the ordered phrase sequence connected, including phrase timing features
- training uses:
  - all downloaded bird-reference recordings
  - human mimic training split
- validation uses:
  - **held-out human mimic recordings only**, scored at the whole-recording level

This makes the headline metrics much closer to the real product question: can a human imitation be mapped back to the intended bird?

## Open-source and data licensing

- Code license: MIT
- Raw audio is not committed to git
- The downloader accepts `CC BY 4.0`, `CC BY-SA 4.0`, `CC0`, `CC BY-NC 4.0`, and `CC BY-NC-SA 4.0` by default
- Use `--strict-licenses` if you only want the more permissive open-license subset
- Keep attribution metadata from `data/raw/downloads.csv` if you reuse the downloaded clips

## Limitations

- Human mimic evaluation is only as good as the amount and quality of your collected mimic dataset
- Pitch tracking on noisy or very breathy recordings can still be unstable
- Some file formats may depend on host audio codecs; WAV works best for the MVP

## Next validation step

Seek access to additional BirdVox performers and evaluate new speakers and new source recordings together. Keep the public-data benchmarks separate from any opt-in contribution workflow.
