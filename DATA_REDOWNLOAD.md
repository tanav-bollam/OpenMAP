# How to get the deleted data back

On 2026-12-29 the large, regenerable data folders were deleted to free about 105 GB. Nothing in
them was unique: the dataset is a fixed public download and every cache is rebuilt by the scripts in `src/`.
Training and evaluation from scratch need these again; the demo, the report and the saved results do not.

## What was deleted

| Path | Size | What it was |
|---|---|---|
| `data/raw/zips/` | 29.7 GB | the downloaded FMA zip files |
| `data/raw/fma_medium/`, `data/raw/fma_small/` | about 32 GB | unzipped MP3 audio |
| `data/wav24k/` | 33.5 GB | 24 kHz waveform cache (MERT reads this) |
| `data/mels/` | 7.7 GB | mel-spectrogram cache (CNN and AST read this) |
| pip cache | 7.2 GB | `pip cache purge` equivalent |

## What was kept

`data/raw/fma_metadata/` (track and genre tables), `data/splits_medium.csv`, `data/genres_medium.json`,
`data/mel_stats_medium.json`, `data/bad_tracks.txt`, `data/track_tags.csv`, `data/embeddings/` and
`data/embeddings_all.npy` (MERT embeddings), and all of `outputs/`.

## Download again (Free Music Archive, https://github.com/mdeff/fma)

Run from the project root. About 30 GB of download, then about 62 GB once unzipped.

```bash
mkdir -p data/raw/zips && cd data/raw/zips
curl -O https://os.unil.cloud.switch.ch/fma/fma_medium.zip      # 22 GB
curl -O https://os.unil.cloud.switch.ch/fma/fma_small.zip       # 7 GB, only for the --quick pre-flight run
curl -O https://os.unil.cloud.switch.ch/fma/fma_metadata.zip    # 0.3 GB, only if data/raw/fma_metadata is missing
# check each file against the SHA1 listed in the FMA repository README, e.g. `sha1sum fma_medium.zip`
cd ..
unzip zips/fma_medium.zip      # -> data/raw/fma_medium/
unzip zips/fma_small.zip       # -> data/raw/fma_small/
unzip zips/fma_metadata.zip    # -> data/raw/fma_metadata/
```

If the host is unavailable, the FMA repository README lists the current download links.

## Rebuild the caches

```bash
python src/prepare_metadata.py --subset small      # only if data/splits_small.csv is needed
python src/prepare_metadata.py --subset medium
python src/preprocess_mels.py --subset small       # only for --quick
python src/preprocess_mels.py --subset medium      # about 45 min, writes data/mels and data/wav24k
```

The medium subset uses the official artist-separated split, so the rebuilt splits match `data/splits_medium.csv`.
The full command list for training and evaluation is in `README.md` under "Reproduce".
