<h1 align="center">GeoAI</h1>
<p align="center">A desktop prototype for geophysical survey analysis and regression</p>
<p align="center"><a href="geoai.py">Browse the application</a> · <a href="LICENSE">Viewing terms</a></p>

![Synthetic survey grid rendered in GeoAI](docs/geoai-preview.png)

*The preview uses a synthetic grid. Its coordinates and values do not represent a real survey.*

## What it does

| Area | Capabilities |
| --- | --- |
| Survey grids | Open ZMAP grids and inspect them with a color scale, value bounds, and zoom controls. |
| Tabular data | Inspect Excel workbooks, plot observations by coordinate, and calculate descriptive statistics. |
| Regression | Split observations into training and test sets, standardize features, and configure XGBoost regression. |

The application is written in Python and uses PyQt5 for the desktop interface, Matplotlib and GeoPandas for visualization, and scikit-learn and XGBoost for modeling. Its dependencies are listed in [`requirements.txt`](requirements.txt).

## Repository contents

- [`geoai.py`](geoai.py) contains the desktop prototype and its English interface.
- [`assets/`](assets/) contains the desktop icon, reset control, and color-scale swatches.

This snapshot contains the application and its visual resources. Survey data, original workbooks, notebook outputs, and internal documents are excluded.

## Viewing terms

GeoAI is available for public inspection. All rights are reserved, with the rights available under applicable law and GitHub's Terms of Service. See [LICENSE](LICENSE).
