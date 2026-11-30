# Predictive Multiscale Electroporation Framework from Single Cells to Tumor Cell Aggregates

COMSOL models, processed simulation data, Python scripts and numerical results supporting the associated article.

## Repository contents

- `COMSOL/`: aggregate and four-domain COMSOL models and regional activation functions.
- `GEOMETRY/`: cell-center coordinates.
- `Data/`: reconstructed membrane descriptors, surrogate feature matrices, training indices, reference electric fields and four-domain exports.
- `Scripts/`: membrane reconstruction, surrogate training and evaluation, threshold sensitivity and regional field analysis.
- `Results/`: numerical results, saved predictions and selected figure and table data.

## Python environment

Python 3.10.10 was used for the numerical analyses.

```
python -m pip install -r requirements.txt
```

## Analysis

Run from the repository root:

```
python Scripts/physical.py
python Scripts/threshold.py
python Scripts/evaluate.py
python Scripts/threshold_surrogate.py
python Scripts/threshold_evaluation.py
python Scripts/activation.py
python Scripts/fields.py
```

Generated results are written to `Output/`.

## Model training

```
python Scripts/train.py
python Scripts/evaluate.py --predict
python Scripts/threshold_surrogate.py --fit
```

Model fitting may require substantial computational resources.

## Data and scope

Membrane descriptors use spherical surface triangulation, excluding artificial planar closure faces and retaining the lower scalar value at coincident points.

The supplied feature matrices preserve the numerical inputs used for the reported estimators.

The analysis workflow starts from processed simulation data and saved predictions. Raw membrane exports, serialized trained estimators and intermediate model-selection runs are not included. Complete regeneration of the original COMSOL exports and publication figures is not automated.

See the article and supplementary material for the physical formulation, simulation settings and methodological details.
