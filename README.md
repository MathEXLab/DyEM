<a href="https://www.mathexlab.com/software/#dyem">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo.svg" alt="DyEM, a MathEXLab package" height="72">
  </picture>
</a>

# DyEM: Dynamical Error Metrics 
[![Paper](https://img.shields.io/badge/paper-Chaos%20Solitons%20Fractals%202025-blue)](https://doi.org/10.1016/j.chaos.2025.117376)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/MathEXLab/DyEM/blob/main/LICENSE)

*Error metrics for machine-learning forecasts, built on instantaneous dynamical indices, that show whether a forecast keeps the dynamics of the system it predicts.*

---

This repository contains the Python code and Jupyter notebooks supporting the manuscript "Dynamical Error Metrics in Machine Learning Forecasts," which introduces the use of instantaneous dynamical indices for evaluating machine learning forecasts, introducing error metrics mirroring the one commonly used in the field.

## Summary

In machine learning forecasting, standard error metrics such as mean absolute error (MAE) and mean squared error (MSE) quantify discrepancies between predictions and target values. 
However, these metrics do not directly evaluate the physical and/or dynamical consistency of forecasts, an increasingly critical concern in scientific and engineering applications.
Indeed, a fundamental yet often overlooked question is whether machine learning forecasts preserve the dynamical behavior of the underlying system. 
Addressing this issue is essential for assessing the fidelity of machine learning models and identifying potential failure modes, particularly in applications where maintaining correct dynamical behavior is crucial.
In this repository, we provide the code for reproducing the results in our paper "Dynamical Error Metrics in Machine Learning Forecasts", that can also be used to evaluate other ML learning forecasts of interests to users and practitioners.

📄 [Paper (arXiv)](https://arxiv.org/abs/2504.11074)

## 🚀 Setup
### 1. Clone the repository

```
git clone https://github.com/MathEXLab/DyEM.git
```
### 2. Install dependencies
We recommend to use a virtual environment, such as `venv` or `conda` to manage the packages. To install all dependencies, use:

```
pip install -r requirements.txt
```
or
```
conda install --file requirements.txt
```

## 📊 Data
### Generate from scripts
#### Lorenz dataset
The Lorenz 63 dataset can be generated with
```
python /data/lorenz/data_generation.py --nt 150000
```
After that, preprocess the data with
```
python /data/lorenz/data_process.py
```

#### Kuramoto-Sivashinsky (KS) dataset
The code for generating KS dataset is adopted from the github repository [pyks](https://github.com/jswhit/pyks).
In this repo, generate data with
```
python /data/ks/ks_gen.py
```
After that, preprocess the data with
```
python /data/ks/data_process.py
```


#### Kolmogorov Flow (KF) dataset
We use the code provided by [KolSol](https://github.com/MagriLab/KolSol) to generate KF dataset, with the parameter
```
--resolution 64 --re 14.4 --time-simulation 10000 --nf 2
```

After the data is generated, calculate vorticity and downsample data with:
```
python /data/kf/preprocess.py --truncate_before 10000
```

## 🏋️‍♀️ Training
Run experiments
```
python run.py --config config/config_name.yaml --device[opt] 0 --seed[opt] 42
```

Run hyperparameter optimization:

```
python sweep.py --config config/config_name.yaml --sweep_config config/config_name.yaml
```
## 📈 Evaluation
The dynamical indices (DI) of forecasts can be calculated with `append_indices_serial.py` by:
```
python append_indice_parallel.py \
  --data data/lorenz/train/data_original.npy \  # path to data considered as base attractor
  --new /home/dynamical_embedding/logs/regression_lorenz_CNN1d_init3_pred1_best/version_0/checkpoints/predictions.npy # path to new data to compute DI against base attractor, e.g. ML forecast
```

After obtaining the DI, dynamical metrics are available in `src/utils/dy_metrics.py`.

## 📝 Citation
If you find this code or paper helpful to your work, please cite:
```bibtex
@article{fang2025dynamical,
  title={Dynamical errors in machine learning forecasts},
  author={Fang, Zhou and Mengaldo, Gianmarco},
  journal={arXiv preprint arXiv:2504.11074},
  year={2025}
}

```
