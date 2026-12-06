# Amber Heron 
## Overview


| Information         | Details                        |
|---------------------|--------------------------------|
| **Model Algorithm** | DhurbModel                  |
| **Level of Analysis** | cm            |
| **Targets**         | lr_sb_best, lr_ns_best, lr_os_best |
| **Features**       |  amber_heron_features   |
| **Feature Description**       |  No description provided    |
| **Metrics**       |  No information provided    |
| **Maturity**       |  candidate    |
| **Data Source**       |  datafactory    |

## Repository Structure

```
Amber Heron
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

## Model Created on: 2026-12-05 11:46:22.873098
