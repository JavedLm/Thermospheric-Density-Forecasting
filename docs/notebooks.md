# Research Notebooks

Cleaned copies of the original Google Colab research notebooks are archived under `notebooks/` in chronological order for full experimental transparency. Colab-only widget/execution metadata was stripped so GitHub renders all notebooks and plots reliably; original code and figures remain intact.

| Notebook | Original file | Scope |
|---|---|---|
| `notebooks/01_initial_data_inspection.ipynb` | `Project.ipynb` | Initial CHAMP archive inspection and workspace setup |
| `notebooks/02_data_preparation_and_baselines.ipynb` | `Project_Thermosphere_Cell 10.ipynb` | 3-hour density aggregation, GFZ/OMNI drivers, solar-burst QC, and baselines |
| `notebooks/03_empirical_calibration_review.ipynb` | `Project_Cell 51_Rerun_review.ipynb` | Targeted NRLMSISE-00 forcing and calibration rerun/review |
| `notebooks/04_lstm_arf_and_holdout_evaluation.ipynb` | `Project_LSTM.ipynb` | Residual LSTM, frozen/online ARF, delay sensitivity, and 2008–2010 holdout |
| `notebooks/05_package_architecture_and_migration.ipynb` | `Project_Organisational.ipynb` | Refactoring into the modular `thermodensity` package |
| `notebooks/06_final_verification_and_packaging.ipynb` | `Project_Final.ipynb` | Frozen reference verification and release packaging |

For routine, deterministic reproduction, run the packaged CLI (`python -m thermodensity ...`) described in `README.md` rather than executing historical notebook cells sequentially.
