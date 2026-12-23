# Rating Dislocation Copilot

Local Streamlit prototype for comparing old and new insurance rating versions using synthetic policy data.

## Run on Windows PowerShell

```powershell
cd "Y:\Hackathon\Hyderabad\Other Hackathons\USAA-21_22_12_2026\Team16\RatingDislocationCopilot"
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

If activation is blocked in the current terminal:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```
Open the localhost URL printed in the terminal, usually http://localhost:8501.

## Structure
```text
RatingDislocationCopilot/
├── app.py
├── analysis.py
├── rating_engine.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
├── data/
│   └── synthetic_policy_portfolio_30.csv
└── outputs/
```
The `.venv` directory is created on your laptop; do not commit it.

## Features
- CSV upload and schema validation
- Old/new premium calculation and reconciliation
- Dollar and percentage movement
- Analyst-controlled OR-based materiality thresholds
- Policy drill-down and filtering
- Segment summaries and charts
- Rating-only counterfactual holding coverage/exposure at old values
- Fixed-order sequential factor bridge
- CSV exports

## Premium formula
`base_rate × territory_factor × vehicle_factor × risk_factor × coverage_factor × deductible_factor × discount_factor × exposure`

All sample data is fictional. This is an educational hackathon prototype, not a validated rating model, regulatory filing tool, production pricing system, or actuarial advice. It must not approve rates or implement customer premiums. Human actuarial review is required. The sequential factor bridge is order-dependent and not causal proof.
