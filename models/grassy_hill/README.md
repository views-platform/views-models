# Grassy Hill 
## Overview


| Information         | Details                        |
|---------------------|--------------------------------|
| **Model Algorithm** | SkDistributionalHurdleModel (Classifier: TabICLClassifier, Regressor: RandomForestQuantileRegressor)                  |
| **Level of Analysis** | cm            |
| **Targets**         | lr_ged_sb, lr_ged_ns, lr_ged_os |
| **Features**       |  grassy_hill   |
| **Feature Description**       |  Predicting fatalities, cm level Queryset with baseline and broad list of features from all sources    |
| **Metrics**       |  CRPS, y_hat_bar, twCRPS, QIS, MIS, MCR_sample, Brier_rgs_sample    |
| **Maturity**       |  candidate    |
| **Data Source**       |  viewser    |

## Repository Structure

```
Grassy Hill
├── README.md
├── main.py
├── requirements.txt
├── run.sh
├── logs
├── artifacts
├── configs
│   ├── config_hyperparameters.py
│   ├── config_maturity.py
│   ├── config_meta.py
│   ├── config_partitions.py
│   ├── config_queryset.py
│   ├── config_sweep.py
├── data
│   ├── generated
│   ├── processed
│   ├── raw
├── reports
├── notebooks
```

## Setup Instructions

Clone the [views-pipeline-core](https://github.com/views-platform/views-pipeline-core) and the [views-models](https://github.com/views-platform/views-models) repository.


## Usage
Modify configurations in configs/.

If you already have an existing environment, run the `main.py` file. If you don't have an existing environment, run the `run.sh` file. 

```
python main.py -r calibration -t -e

or

./run.sh -r calibration -t -e
```

## Model Created on: 2026-11-19 13:40:23.096576
