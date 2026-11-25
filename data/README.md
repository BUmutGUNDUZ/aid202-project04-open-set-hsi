# Pavia University data

Download the two files from:
https://huggingface.co/datasets/danaroth/pavia/tree/main

Place them here:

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

The original data files and derived data are ignored by Git. Download them independently on each laptop. `raw_manifest.json` records checksums and class counts for the verified local copy so both teammates can check that they use identical files.
