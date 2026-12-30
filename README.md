# Disease or just illness? Code and results

`code/illness_split.py` holds the method:

```python
from illness_split import split, clinic_auc, boot
split(target_scores, healthy_scores, other_scores)   # AH, B, A, illness, disease, share, pred (Eq. 2)
clinic_auc(target_scores, clinic_scores, prevalence)  # clinic AUC and standard error (Eqs. 3 and 4)
```

| File | Purpose |
|---|---|
| illness_split.py | split of a healthy-control AUC, bootstrap, clinic estimate |
| training.py, transport_baseline.py, ecg_features.py | classifiers and overlap weights; transport estimators; ECG beat features |
| 01 to 10 | features, simulation, models, clinic estimates and the external test, in the order they were run |
| 11_residual_network.py, 12_network_analysis.py | residual network on PTB-XL and Chapman |
| 13_figures.py | figures 1 to 5 from the tables in `results/` |

The steps share one namespace, so run them with `python run_all.py` after setting `CS_WORKDIR`. They were developed as notebook cells and are supplied as run; the whole chain has not been rerun from an empty folder.

Raw data are not included, and `results/` holds only aggregate statistics with no record of any single person. The datasets keep their own licences. Download gaitndd 1.0.0, VOICED 1.0.0, PADS 1.0.0 and PTB-XL 1.0.3 from PhysioNet into `$CS_WORKDIR/.cache/`; `ptbxl100.npz` holds the 100 Hz PTB-XL records as `x` (records x 1000 x 12, microvolts) and `id`. The EEG set (OpenNeuro ds004504) and the Chapman-Shaoxing-Ningbo ECGs are read from their public buckets by steps 02 and 08.

`results/`: `split_all.csv` (Figs. 2 and 3, Table 3), `clinic_ptb.csv` and `clinic_small.csv` (Fig. 4, Table 4), `chapman_split.csv` and `chapman_clinic.csv` (Fig. 5, Table 5), `cnn_*.csv` (residual network), `sim_*.csv` (simulation).

Python 3.13, numpy 2.5, scipy 1.18, scikit-learn 1.10, LightGBM 4.7, PyTorch 2.12.
Author: Khaled M. Alhawiti, Faculty of Computers and Information Technology, University of Tabuk. ORCID 0009-0005-4529-1301.

The code is released under the MIT licence (see `LICENSE`).
