# Finding birds from a remembered sound

This page documents the earlier single-excerpt reference model. See [the sliding search report](SLIDING_SEARCH.md) for the current syllable, rhythm and humming modes.

A person may remember the rise and fall of a bird's song long after the bird has left. We want to find plausible species anywhere in the world, even if nobody has supplied a human imitation for that species. The current app covers 197 species. A species still needs examples in the search library.

## What changed

The earlier matcher compared a human sound directly with recordings of birds. The new matcher also makes a simple whistle version of each reference. It preserves the loudness pattern and relative movement of the strongest frequency, centers it around 1,350 Hz, and stretches the phrase by 20%. The whistle is calculated from the recording. No text, bird name or user-supplied label enters the similarity calculation.

1. The first version learned 14 similarity weights on 624 paired imitations from the Vocal Imitation Sets, VocalSketch and MR20VI DEV. The [original analysis](RESULTS.md) explains the split. This version uses that evaluation fit. It excludes BirdVox and MR20VI EVAL from pair training.
2. The matcher subtracts the average embedding in each audio domain and normalizes vector length. It discounts a field excerpt by half of its mean similarity to 624 training imitations. This reduces the advantage of sounds that resemble many different queries.
3. A logistic classifier distinguishes human-like inputs from field-like inputs using the 624 imitations and 496 earlier bird reference clips. Reference averages and classifier fitting exclude the ten BirdVox species and all 63 additions. BirdNET was already pretrained. Its past exposure to individual species or recordings is unknown.
4. For a human-like input, the final score gives 75% weight to similarity with the whistle embeddings and 25% to the calibrated field score. Each score is standardized across eligible excerpts after exclusions. For a field-like input the app uses the calibrated field score alone. The best excerpt represents each species. Scores give a ranking, with no probability or out-of-library rejection.

The practice selector plays an example outside the index. The chosen species is used for feedback after the search. Shortlists are explicit user choices. New species require reference audio, a species name and source credits. The same human-to-bird matcher applies to all of them.

## Human imitations

Each row below uses the same 100 [BirdVox](https://birdvoximitation.weebly.com/) performances. Every search excludes the original Xeno-canto recording. Counts show how often the right species appeared by each rank.

| Library | Method | First | First 3 | First 5 |
|---|---|---:|---:|---:|
| 134 species | Original | 13 | 20 | 26 |
| 134 species | New | 24 | 44 | 56 |
| 197 species | Original | 13 | 19 | 25 |
| 197 species | Calibrated field comparison only | 14 | 24 | 27 |
| 197 species | New | 23 | 41 | 53 |

**The 53/100 result comes from one person imitating ten species.** The other 187 species served as alternatives. Prairie Warbler was first on eight of ten attempts. Common Yellowthroat, Northern Cardinal and Red-eyed Vireo never reached the first five. The reported improvement is exploratory. We inspected this sample when choosing the approach.

As a sensitivity check, we removed each species in turn, chose the whistle weight using only the other nine species, and tested on the omitted species. Each round selected 0.75 among 0, 0.25, 0.5, 0.75 and 1, maximizing top-five retrieval with reciprocal rank as the tiebreaker. The ten rounds yielded the same 53 hits. This tests the choice of weight. It cannot test a new performer or undo earlier model exploration.

## China selection

The initial list emphasizes recognizable birds around urban parks, gardens and nearby habitats. Local accounts from [Shanghai](https://www.songjiang.gov.cn/xwzx/001002/001002025/20241126/692a71fc-22a3-4d50-ad88-4cd1e279b4cc.html) and [Beijing](https://www.forestry.gov.cn/c/www/zhzs/658896.jhtml) informed the choices. This is a curated shortlist. Abundance varies across seasons and locations.

The [69 candidate species](configs/china_birds.csv) yielded 63 additions with suitable recordings. We queried [iNaturalist](https://www.inaturalist.org/places/china) for research-grade sound observations through 13 December 2026. We also checked Japan for selected underrepresented species and South Korea for Hooded Crane. We checked licenses on the individual sounds and prioritized distinct observers. See the [source manifest](configs/china_recordings.csv) and [iNaturalist's media guidance](https://help.inaturalist.org/en/support/solutions/articles/151000169918-can-i-use-the-photos-and-sounds-that-are-posted-on-inaturalist-).

- Of 500 candidates, 493 sound files were downloaded and hashed. Seven exceeded the download limit or failed to transfer. Nine downloaded files could not be decoded or screened. The screening table covers the other 484.
- BirdNET selected a three-second excerpt for each file, scanning up to 32 windows and refining borderline clips on a quarter-second grid. The target had to rank among the first five with a raw score of at least −3. These filters favor sounds recognizable to BirdNET. They provide a quality check, with no independent expert annotation of the exact phrase.
- 397 excerpts passed. We removed repeat observers within species and duplicate audio or observations. The library uses up to four excerpts per species. The remaining 163 examples represent 41 species. A given person may have recorded different species in both sets.
- The 229 new library excerpts include 209 recorded in China and 20 in Japan. 59 species have at least one recording from China. The app displays the source country. The [single Hooded Crane recording](https://www.inaturalist.org/observations/331184735) came from Japan and may include other cranes. It is outside the ten common practice birds.
- The [Asian Tit taxonomy change](https://www.birds.cornell.edu/clementschecklist/updates-and-corrections-october-2024/) required combining the older BirdNET labels for Japanese and Cinereous tits. Scientific-name aliases for Spotted Dove and Vinous-throated Parrotbill are in the configuration.

### Testing 白头鹎

Four different observers supplied the search references. A further 22 observers supplied the practice and test recordings. We tested each original recording and an automatically simplified whistle derived from it. Neither test estimates how well people can imitate 白头鹎. Synthetic whistles share a processing algorithm with the reference whistles and can preserve details people would change.

| Input | Library | First | First 3 | First 5 |
|---|---|---:|---:|---:|
| Field recording | 10 common birds | 14/22 | 20/22 | 22/22 |
| Simplified whistle | 10 common birds | 5/22 | 11/22 | 17/22 |
| Field recording | 63 regional birds | 7/22 | 13/22 | 17/22 |
| Simplified whistle | 63 regional birds | 3/22 | 7/22 | 7/22 |
| Field recording | All 197 | 7/22 | 11/22 | 16/22 |
| Simplified whistle | All 197 | 0/22 | 2/22 | 3/22 |

Across all 163 held-out excerpts, the field recordings reached the first five 114 times in the full library. The simplified whistles did so 20 times. Local candidate lists are useful when the correct bird is included. Human recordings with known targets from multiple performers in China would provide the most informative independent test.

## Reproduction

Follow the [README](../README.md). The default downloader verifies the pinned files by SHA-256. To explore another region, use a separate version directory, set the region and species configuration in the collection script, then run it with `--discover`. Source availability and taxonomy can change. The screening criteria depend on the BirdNET vocabulary and require review for species outside it.

The benchmark files are under `data/03_global_search/china_v1/model/`. The three prediction tables contain per-query ranks. `held_out_species.csv` gives the weight-selection check. The previous app model and initial results remain under `data/02_retrieval/v1/`. This local research build retains source attributions. Check each sound's license and the pretrained model terms before redistribution or deployment.
