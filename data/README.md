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

Class 0 means unlabeled and is excluded from evaluation. There are 42,776 labeled pixels across classes 1-9. Unknown classes are selected from these labeled categories and withheld according to the experiment plan; class 0 does not become the unknown class.

`PaviaU.mat` and `PaviaU_gt.mat` are versioned in this private project repository and downloaded with a clone or pull. Additional raw files and derived data remain ignored by default. `raw_manifest.json` records checksums and class counts so both teammates can verify that they use identical originals. Do not modify these original files during preprocessing; write derived data to `data/processed/`.
