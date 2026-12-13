# Public recordings for Mockingbird

The input is one human performance, such as a whistle, hum, spoken imitation, hoot or percussive sound. Three questions need different labels.

- **Sound type** asks which broad sound was intended, such as a crow caw or an owl hoot.
- **Species** asks which species produced the sound that the person imitated.
- **Recording retrieval** asks which exact excerpt the person heard. This is useful for finding playable examples, but can exaggerate species accuracy if the search always includes the original excerpt.

## Data audit

I looked for paired recordings, imitations elicited by a name, and independent bird recordings. Searches included BirdVox and its authors, GitHub, Zenodo, Hugging Face, AES QVIM, query by humming, query by vocal imitation, and Chinese searches for 人类模仿鸟鸣 and 鸟叫识别. The counts below refer to the bird-related subsets of the releases. A recording can be used for a species benchmark only if the source identifies the target species.

| Source | What is usable | What the label means |
|---|---|---|
| [BirdVox-imitation](https://birdvoximitation.weebly.com/) and [public files](https://github.com/BirdVox/oudyk_vihar2019/tree/master/data) | 100 imitations from one participant, 93 distinct prompts, ten species | Unique human performances. Seven prompt repeats. All source records have a song tag, sometimes alongside other sounds. A recording-level tag cannot distinguish the exact call in a cropped phrase. |
| [Vocal Imitation Set 1.1.3](https://zenodo.org/records/1340763) | 187 included imitations, ten reference sounds | Cluck, rooster crow, quack, honk, gobble, wing flaps, chirp, caw, hoot and coo. The names refer to sound categories. |
| [Fine-grained Vocal Imitation Set](https://zenodo.org/records/3538534) | 244 included imitations, 36 reference sounds | Nine different examples each for chirping, crow cawing, goose honking and chicken clucking. These are additional prompts from the parent collection. |
| [VocalSketch 1.1.2](https://zenodo.org/records/1251982) and [field definitions](https://github.com/interactiveaudiolab/VocalSketchDataSet) | 213 imitations, seven concepts, 142 elicited by audio and 71 by a written label | Six overlapping concepts plus woodpecker pecking. For a name alone, the exact intended sound is ambiguous. Label-only cases contribute to broad classification only. |
| [MR20VI](https://zenodo.org/records/17453307) | 51 unique matched queries each in DEV and EVAL, five prompts per split | The bird class covers several unrelated clips. The CSV supplies exact query–prompt links. Both archives contain three Birds33 files absent from their CSVs. DEV also repeats three labeled queries. |
| [MultimodalBirds](https://zenodo.org/records/17633387) | Four three-second bird clips for each of 130 species | Use training rows only. Exclude all BirdVox recording IDs. Prefer distinct original recordings, then fill shortfalls from additional windows. Within species sort by the provider's BirdNET score. Some clips share a recording, and this sampling favors examples that BirdNET recognizes. |
| [Downy Woodpecker call](https://commons.wikimedia.org/wiki/File:Picoides_pubescens_-_Downy_Woodpecker_XC118417.ogg) and [drumming](https://commons.wikimedia.org/wiki/File:Picoides_pubescens_-_Downy_Woodpecker_-_XC76080.ogg) | Four three-second windows | Two non-overlapping windows per original, chosen by Downy Woodpecker score at a 1.5-second stride. Jonathon Jongsma, CC BY-SA 3.0. |

BirdVox describes 1,700 imitations in the study. The [sample release](https://github.com/BirdVox/oudyk_vihar2019) contains audio for participant 000. The accompanying metadata lists additional trials. On 13 December 2026, the DOI listed on the study page, `10.5281/zenodo.1421907`, returned 404 from the DOI resolver, DataCite and Zenodo. I could not verify a downloadable full audio release. The highest-value addition for species validation would be access to those other performers. The authors list contact information in their repository.

For the two Vocal Imitation Sets, I retained recordings the annotators marked as included. This excluded 128 bird-related imitations from the original collection and 14 from the fine-grained collection. The scores therefore describe screened imitations. Very weak attempts and unrelated microphone inputs may perform worse. The program checks for duplicate human audio across releases by hashing decoded mono samples at 16 kHz. That check can miss edited copies.

### Other leads

- [Warblr](https://machine-listening.eecs.qmul.ac.uk/bird-audio-detection-challenge/) has bird presence labels. Human imitations in the background have no intended-species labels for supervised matching.
- [VimSketch](https://zenodo.org/records/2596911) combines two collections already counted. I also excluded [CHIME](https://huggingface.co/datasets/ltuncay/chime-vocal-imitations) because I could not establish an independent sample of species-labeled human queries.
- [BirdSet](https://huggingface.co/datasets/DBD-research-group/BirdSet) offers a much larger bird reference library. [Central European Birds](https://zenodo.org/records/21821133) has time and frequency boxes and vocalization types. Both could extend the library. Neither directly measures how humans imitate a particular species.
- [BirdVox-70k](https://zenodo.org/records/1226427) and [BirdVox-ANAFCC](https://zenodo.org/records/5950000) address flight calls. They do not provide human queries.
- [Cornell's example video](https://www.youtube.com/watch?v=0LJY0a1dmhg) names the imitated birds. I did not include videos, social posts, unverified metadata guesses or inferred species from generic caws and hoots.

## Why these models

A person may preserve a rhythm or pitch change while shifting pitch by several octaves. [Oudyk et al.](https://www.justinsalamon.com/uploads/4/3/9/4/4394963/oudyk_vocalimitationsbirdsong_vihar2019.pdf) point to the value of contours. Human imitation also changes the sound quality, so a bird recognizer may identify a whistle as human. [BirdNET embeddings](https://birdnet-team.github.io/birdnet/dev/guides/embeddings.html) let a smaller model learn which similarities between sounds matter.

The comparison includes active duration alone, dynamic time warping of relative pitch and energy, BirdNET cosine similarity, direct BirdNET classification, a learned combination of acoustic similarities with and without BirdNET, and a shared contrastive projection. The last approach adapts the idea of [query by vocal imitation with pretrained encoders](https://arxiv.org/abs/2608.19174) to the available pairs. The existing Transformer is evaluated on its overlap with the human species benchmark. BERT named-entity recognition would help extract names from text. It has no acoustic input. No transcripts are required here.

The acoustic method uses energy peaks, rate, rhythmic modulation, relative movement of the dominant spectral peak, spectral concentration and bandwidth. The dominant peak is a proxy for pitch that can jump between harmonics. The ranker learns nonnegative weights by predicting the paired reference among alternatives in the same source. The contrastive network learns a shared 128-dimensional projection with dropout and cross-entropy over unique prompts. Sound types use a ridge classifier on standardized features, with all scaling estimated inside the training fold.

## Reuse and provenance

This is a local research experiment. Raw audio and fitted files stay outside Git. The MIT code license covers neither the downloaded audio nor the pretrained weights. The installed BirdNET 2.4 package includes a [CC BY-NC-SA 4.0 license](https://creativecommons.org/licenses/by-nc-sa/4.0/). BirdVox source recordings have different terms, including noncommercial and no-derivatives conditions. Retain the source rows, hashes, credits, original license files and dataset citations. The published MultimodalBirds metadata links to Xeno-canto via recording IDs. Check the individual recordist and original terms before any redistribution. The local player is for research use. Review rights for audio previews, human voices and model distribution before public deployment.

The records and code are sufficient to repeat the selection without collecting voices, signing in to Xeno-canto, or reading the app's private submission tables. All benchmarks refer to these particular public datasets. Any overlap with BirdNET pretraining, the original app training sources or individuals across studies is unknown.
