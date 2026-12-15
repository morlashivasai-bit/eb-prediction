# Electricity Bill Prediction — VS Code Project

A Streamlit app that follows the uploaded Colab notebook: one input (`Units`), one target (`Bill`), and a scikit-learn `LinearRegression` model.

## Project structure

```text
electricity_bill_vscode/
├── data/
│   └── electricity_bill.csv
├── models/
├── streamlit_app.py
├── train_model.py
├── requirements.txt
└── README.md
```

## Run in VS Code

1. Extract the ZIP and open this folder in VS Code.
2. Open the VS Code terminal.
3. Create and activate a virtual environment (recommended):

   **Windows PowerShell**
   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   **macOS / Linux**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
5. Start the Streamlit app:
   ```bash
   streamlit run streamlit_app.py
   ```

Streamlit will print a local URL (usually http://localhost:8501) to open in your browser.

## Optional: train and save a model file

```bash
python train_model.py
```

This prints MAE, MSE and R² on the same 80/20 split used in the notebook and saves a model under `models/`. The Streamlit app trains from the CSV on startup, so this step is optional.

## Important limitation

The uploaded notebook uses only 20 example rows and a single feature (`Units`). The values are demonstration data, not a complete real-world tariff schedule. The prediction is an estimate from a simple linear model; it does not account for slab pricing, fixed charges, taxes, location, or other billing rules. Predictions outside the observed 50–550 unit range may be unreliable.
