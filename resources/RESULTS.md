# Original 134-species baseline

See the [sliding search results](SLIDING_SEARCH.md) for the current app and the [first 197-species evaluation](GLOBAL_SEARCH.md) for the preceding version. This page documents the earlier experiment and its model settings.

**Start with the sound.** The most useful result was recognizing broad categories such as a hoot or a caw. A species search can suggest recordings to listen to. Its first guess was wrong on 87 of 100 trials in the largest library.

This experiment used 846 unique public human imitations. Of these, 775 had an identified audio prompt and 71 had a written prompt. The same recording can contribute to different experiments. The [data audit](PUBLIC_AUDIO.md) gives the source links, labels, methods and reuse limits.

## What a user can expect

Each count gives the number of imitations for which the correct answer appeared in the first one, three or five guesses. Each species appears at most once in a list.

| Question | Choices | Trials | First | First 3 | First 5 |
|---|---:|---:|---:|---:|---:|
| Sound type, holding out performer IDs | 11 | 644 | 458 (71.1%) | 568 (88.2%) | 596 (92.5%) |
| Sound type, holding out VocalSketch | 10 | 182 | 106 (58.2%) | 159 (87.4%) | 174 (95.6%) |
| Species, full search | 134 | 100 | 13 | 20 | 26 |
| Species, same library restricted to the ten tested birds | 10 | 100 | 32 | 51 | 67 |
| Species, separate BirdVox song library using rhythm and pitch | 10 | 100 | 35 | 59 | 77 |

**Only ten species had human queries with verified species labels.** The 100 BirdVox imitations come from one person, ten performances per species. The other 124 species served as alternatives. This test cannot measure accuracy for those species or for new people. The ten-species shortlist always included the correct answer, which makes it an optimistic comparison. Those ten share only three species with the original app.

### Sound types

I trained a small classifier on BirdNET audio embeddings, which summarize each recording as a vector of numbers, plus nine measurements of pitch, timing and sound quality. Five test rounds kept each of 263 study-specific performer IDs together. Some VocalSketch IDs were rounded in the release. The same prompt can appear in several rounds, and people cannot be linked across studies.

| Features | First guess | First 3 | Mean first-guess accuracy across 11 types |
|---|---:|---:|---:|
| Nine acoustic measurements | 258/644 | 486/644 | 29.3% |
| BirdNET embeddings | 456/644 | 569/644 | 64.8% |
| Both | 458/644 | 568/644 | 65.4% |

The embeddings provided most of the improvement. The combined classifier got 94/113 chirps, 83/110 clucks, 76/106 caws, 41/52 quacks, 46/81 honks, 36/48 hoots, 10/19 coos, 38/49 rooster crows, 4/16 gobbles, 13/19 wing flaps and 17/31 woodpecker sounds right. Guessing the most common label every time would get 113/644. A generic chirp does not identify a species or distinguish a song from an alarm call.

**A harder test used an entire separate collection.** I trained on the two Vocal Imitation Sets and tested on the six shared sound concepts from [VocalSketch](https://zenodo.org/records/1251982), with all ten training labels available. This excluded 31 woodpecker examples because the training sets had none. Of the remaining 182, 69/122 were correct when people heard a recording and 37/60 when they saw a name. The latter labels describe the intended concept. The exact phrase the person imagined is unknown.

### Species and song search

I trained the recording matcher on 624 pairs from the two Vocal Imitation Sets, VocalSketch and MR20VI DEV. I held out BirdVox and MR20VI EVAL. The 134-species library has 536 excerpts from 529 original recordings, four excerpts per species before exclusions. Each trial removed all excerpts from the Xeno-canto recording that prompted that imitation. A species took the score of its best remaining excerpt. Uniform random ranking would put the answer first about 0.75% of the time and among the first five about 3.7% of the time.

| Method | 134 species, first | 134 species, first 5 | Restricted to 10, first | BirdVox songs, first |
|---|---:|---:|---:|---:|
| Audible phrase length | 5 | 10 | 14 | 17 |
| Align pitch movement and loudness over time | 3 | 14 | 24 | 35 |
| Similarity of BirdNET embeddings | 10 | 27 | 20 | 26 |
| Learned contrastive projection | 3 | 12 | 20 | 22 |
| Learned acoustic similarities | 9 | 23 | 27 | 28 |
| Learned acoustic and BirdNET similarities | 13 | 26 | 32 | 26 |

All columns have 100 trials. The third column of results filters the full library. The last uses a separate set of 93 BirdVox song excerpts before exclusions. The full search got first place for five Mourning Doves, four White-throated Sparrows, three Soras and one Veery. It missed every first guess for the other six species. The result depends heavily on which birds were tested.

BirdNET's own species predictions got 15/100 when restricted to the ten targets and 0/100 in the first five with its full label list under this preprocessing. On the three species shared with the original app, the original Transformer got 14/30, embedding similarity 20/30 and the contrastive projection 25/30. That projection performed poorly in the wider search. The small comparison gives little reason to train a larger Transformer from scratch.

### Exact recording search

All 100 BirdVox imitation files lasted exactly two seconds longer than the corresponding stimulus. The matcher trimmed quiet edges and used only the audible phrase. The timing of the performed sound can still reflect the experimental design.

When the original was included among 93 distinct BirdVox prompts, the acoustic matcher found the exact recording first on 12/100 trials, compared with 9/100 for the combined matcher and 7/100 for time alignment. On [MR20VI EVAL](https://zenodo.org/records/17453307), alignment found the correct recording among five first on 22/51 trials and the combined matcher on 18/51. These are recording matches. MR20VI does not provide a consistent species label for each target.

## How to use these results

- **Try a public imitation** replays the held-out VocalSketch or BirdVox test with the corresponding evaluation weights. The displayed prompt identifies the intended answer. The model receives the audio only. Filtering species changes the candidate list.
- **Your own recording** uses the sound classifier refitted on 644 imitations and the recording matcher refitted on all 775 pairs. Song examples use time alignment. These choices followed exploratory comparisons on the same benchmarks. An independent test is needed before treating the numbers as expected user accuracy.
- **The next priority is additional performers.** The [BirdVox authors](https://birdvoximitation.weebly.com/) describe 1,700 imitations. Access to the other participants would let us test entire people and source recordings together. To cover distinct calls within a species we would also need labels for the imitated phrase, such as a contact call, alarm call, song or drumming. Adding more field recordings alone cannot validate that distinction.

The [workflow](../README.md) regenerates the results. Local files in `data/02_retrieval/v1/` include `metrics.json`, `species_predictions.csv` and `sound_predictions.csv`.
