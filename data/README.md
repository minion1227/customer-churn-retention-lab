# Data

| Folder | Contents | Committed? |
|---|---|---|
| `raw/synthetic/` | Synthetic warehouse tables from `churnlab generate` (52k accounts, ~19M rows, ~17.5M of them daily activity) | No: regenerate with `make data` (deterministic, seed in config) |
| `sample/raw/` | Small synthetic world (`configs/sample.yaml`) used by tests and CI | Yes |
| `raw/kkbox/` | KKBox WSDM Cup 2018 files, downloaded by you from Kaggle | **Never**: Kaggle competition rules forbid redistribution |
| `raw/kkbox_schema/` | KKBox mapped to this project's schema (`python -m churnlab.data.kkbox`) | No |
| `processed/` | Weekly snapshot table | No |

All committed data is synthetic. No real customer data is stored in this repository.
