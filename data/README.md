# Data Notes

The raw bird audio used for this MVP is **not stored in git**.

Use `python scripts/download_xeno_canto.py --per-species 10` to fetch a small, attribution-aware reference set from Xeno-Canto for the 10 bundled species.

The current Xeno-Canto metadata API requires an API key. Set `XENO_CANTO_API_KEY` before running the downloader.

Project conventions:

- `data/raw/` holds downloaded recordings plus `downloads.csv`
- `data/processed/` is reserved for any future cached features or evaluation outputs
- `artifacts/` holds the trained model artifact and training metrics
- `data/human_mimics/` holds browser-recorded paired mimic examples

Licensing:

- Keep the app code under MIT.
- Treat the downloaded audio as third-party data with its own license terms and attribution requirements.
- The downloader accepts `CC BY 4.0`, `CC BY-SA 4.0`, `CC0`, `CC BY-NC 4.0`, and `CC BY-NC-SA 4.0` by default for local experimentation.
- If you want a stricter subset, run the downloader with `--strict-licenses`.
