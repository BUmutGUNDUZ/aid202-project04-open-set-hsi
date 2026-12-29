# Pavia University data

The two original files are included in this repository. Their source is:
https://huggingface.co/datasets/danaroth/pavia/tree/main

File locations:

```text
data/raw/PaviaU.mat
data/raw/PaviaU_gt.mat
```

Expected contents for the verified copy:

| File | MATLAB variable | Shape |
| --- | --- | --- |
| PaviaU.mat | paviaU | 610 x 340 x 103 |
| PaviaU_gt.mat | paviaU_gt | 610 x 340 |

Class 0 means unlabeled (164,624 pixels) and is excluded from evaluation. There are 42,776 labeled pixels across classes 1–9; under the saved spatially buffered partition (`spatial_b30_buf3_seed81`), 9,553 labeled pixels fall in the 3-pixel boundary buffer, leaving 19,215 training-pool, 7,994 validation-pool, and 6,014 test-pool pixels. Unknown classes are selected from these nine labeled categories and withheld according to the experiment plan; class 0 never becomes the unknown class.

`PaviaU.mat` and `PaviaU_gt.mat` are versioned in this project repository and downloaded with a clone or pull. Additional raw files and derived data remain ignored by default. `raw_manifest.json` records checksums and class counts so all runs verify that they use identical originals. Do not modify these original files during preprocessing; write derived data to `data/processed/`.
