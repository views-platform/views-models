# Snowy Mountain 
## Overview


| Information         | Details                        |
|---------------------|--------------------------------|
| **Model Algorithm** | SkDistributionalHurdleModel (Classifier: SkRandomForestClassifier, Regressor: RandomForestQuantileRegressor)                  |
| **Level of Analysis** | pgm            |
| **Targets**         | lr_ged_sb, lr_ged_ns, lr_ged_os |
| **Features**       |  ged_sb_count, ged_sb_best, ged_ns_count, ged_ns_best, ged_os_count, ged_os_best, ghspop_pop_count, ghsbuilts_built_area, vdem_v2xeg_eqdr, vdem_v2xpe_exlsocgr, vdem_v2xnp_client, vdem_v2xnp_regcorr, vdem_v2xpe_exlgeo, vdem_v2xpe_exlpol, vdem_v2x_divparctrl, vdem_v2xpe_exlgender, vdem_v2x_hosabort, vdem_v2x_libdem, vdem_v2xcl_rol, vdem_v2x_accountability, shdi_shdi, shdi_healthindex, shdi_edindex, shdi_incindex, agri_gc, aquaveg_gc, barren_gc, cmr_mean, diamprim_s, diamsec_s, forest_gc, gem_s, goldplacer_s, goldsurface_s, goldvein_s, growend, growstart, harvarea, herb_gc, imr_mean, mountains_mean, petroleum_s, rainseas, shrub_gc, ttime_mean, urban_gc, water_gc   |
| **Feature Description**       |  priogrid-month FeatureFrame from views-datafactory, PRIO-GRID land (land_gaul)    |
| **Metrics**       |  CRPS, y_hat_bar, twCRPS, QIS, MIS, MCR_sample, Brier_rgs_sample    |
| **Maturity**       |  candidate    |
| **Data Source**       |  datafactory    |

## Repository Structure

```
Snowy Mountain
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


