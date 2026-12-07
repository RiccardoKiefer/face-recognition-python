# Eigenfaces in Python

University coursework implementing an eigenfaces classifier. The script centres and projects grayscale face images onto a lower-dimensional space, compares nearest projected examples and evaluates rejection thresholds.

## Run

```bash
python -m pip install -r requirements.txt
python HW1.py
```

Run from this repository's root. Supply the course dataset in `data/faces/` or set the `FACE_DATASET_DIR` environment variable. The expected layout is `s1/1.pgm` through `s40/10.pgm`, with 112 rows and 92 columns per image. The data are supplied separately and should be used under their original terms.

`HW1.ipynb` and `HW1.1.ipynb` contain alternative notebook versions. Open them from the repository root with `jupyter notebook`. Generated figures and rejected-image examples from the script and main notebook are written under `results/`.
