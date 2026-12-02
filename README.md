![GeoAI — desktop survey analysis](docs/geoai-cover.png)

GeoAI is a Python desktop prototype for inspecting geophysical survey grids, exploring Excel datasets, and running regression experiments in one workspace.

[Browse the application](geoai.py) · [Dependencies](requirements.txt) · [Viewing terms](LICENSE)

## Inspect a survey grid

Open a ZMAP grid to inspect its spatial pattern. The desktop workspace combines a map, a grid list, and controls for the value range and color scale.

![GeoAI desktop window displaying a synthetic survey grid with its color scale and controls](docs/geoai-desktop.png)

[View the grid as a standalone figure](docs/geoai-preview.png).

## Read the signal along a line

A transect shows how the same grid varies along a chosen line. In this example, A–A′ crosses the positive anomaly before reaching the lower values to the east.

![Contour map marking transect A–A′ beside an intensity profile along that line](docs/geoai-transect.png)

## Evaluate held-out predictions

GeoAI can load Excel observations, summarize their values, and prepare training and test sets for XGBoost. The figure shows an example split and compares predictions with observed values for the held-out points.

![Training and held-out locations beside a scatter plot of predicted versus observed values](docs/geoai-regression.png)

*All figures use synthetic data. The coordinates and prediction results are illustrative.*

## Repository contents

- [`geoai.py`](geoai.py) contains the desktop prototype and its English interface.
- [`assets/`](assets/) contains the desktop icon, reset control, and color-scale swatches.
- [`docs/`](docs/) contains the figures and desktop preview.

The desktop interface uses PyQt5, visualization uses Matplotlib and GeoPandas, and modeling uses scikit-learn and XGBoost. Survey data, original workbooks, notebook outputs, and internal documents are excluded.

## Viewing terms

GeoAI is available for public inspection. All rights are reserved, with the rights available under applicable law and GitHub's Terms of Service. See [LICENSE](LICENSE).
