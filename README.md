# braindream

Decoding what a person **sees** and **imagines** from fMRI brain activity.
This is a first step toward the question of dream decoding. It does **not** record dreams.

## Results

### Imagination decoding (50 categories)
Trained on perception trials, tested on imagery trials. Higher visual cortex, 500 voxels.

| Subject | Top-1 | Top-5 |
|---|---|---|
| 1 | 4.0% | 16.4% |
| 2 | 4.6% | 20.2% |
| 3 | 5.4% | 26.4% |
| 4 | 4.2% | 20.0% |
| 5 | 3.8% | 14.4% |
| **All** | **4.4%** | **19.5%** |
| Chance | 2% | 10% |

Pooled one-sided binomial test: p < 0.0001 for both. The test treats trials as
independent, so read the p-value as approximate.

### Visual decoding (Haxby, 8 categories, 1 subject)
76.4% accuracy, chance 12.5%.

## Run

    pip install -r requirements.txt
    python visual_decode.py
    python imagination_decode.py

Both scripts download public data on first run (several hundred MB).

## Limitations
- Subjects were awake; no sleep or dream data is used.
- Imagery decoding is weak: about 95 of 100 top-1 guesses are wrong.
- The voxel count and region were chosen after early trials on subject 1.

## Data
- Haxby et al. (2001), Science, via `nilearn.datasets.fetch_haxby`
- Horikawa & Kamitani (2017), Nature Communications, Generic Object Decoding:
  https://figshare.com/articles/dataset/Generic_Object_Decoding/7387130

![Results](results.png)
