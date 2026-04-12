# Human Mimic Dataset Guide

The best training example is a **pair**:

- one target bird species
- one short human mimic recording intended to match that target

Even better is a **triple**:

- target species
- exact bird reference clip you imitated
- your mimic recording

## What the target should mean

For each mimic, ask:

> "If this recording had to match one bird sound, which specific bird species and, ideally, which exact reference clip was I trying to imitate?"

That is the label we want to save.

## Recommended recording style

- Keep each clip around 2 to 5 seconds.
- Record one mimic per file.
- Avoid talking before or after the whistle.
- Capture multiple variations of the same target.
- If you can, imitate one specific reference clip instead of a vague memory.

## Suggested variations per target

- close copy of the original
- slower version
- faster version
- softer version
- exaggerated rhythm
- slightly off-pitch version

## Current metadata fields

When you save from the app, `metadata.csv` records:

- `species_common_name`
- `species_scientific_name`
- `mimic_path`
- `reference_source`
- `reference_local_path`
- `reference_download_url`
- `reference_page_url`
- `reference_xc_id`
- `reference_recordist`
- `reference_type`
- `performer`
- `notes`
- `created_at`

## Practical goal

At the beginning, focus on breadth over perfection:

- at least 2 species so the trainer can fit a real classifier
- 10 to 20 mimics per species for the first useful pass
- a consistent microphone and quiet room when possible
