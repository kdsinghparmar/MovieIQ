# MovieIQ — Predictive Analytics on Film Success

Streamlit dashboard and Random Forest pipeline for predicting film success using `movies.csv`.

## Key Highlights
- Dataset: 2,000 movies (~80.7% overall success rate)
- Model: Random Forest (~89.47% full-run accuracy; ~74.0% in filtered view)
- Visuals: Budget vs. Revenue scatter, genre-wise success rates, correlation heatmap, and confusion matrix

## Setup & Run (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python pipeline.py
streamlit run MovieIQ.py
