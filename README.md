# VNA Data Explorer

A standalone Streamlit app for exploring the VNA CSV measurements. The original
notebook and CSV files are not modified; this folder contains copies of the CSV
inputs.

## Run on Windows

From PowerShell in this folder:

```powershell
uv venv .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The app opens in a browser. Use the sidebar to select datasets, graph types, and
frequency range. The PDF download contains one page for each selected graph.

The bundled CSVs are in `data\`. You can upload more CSVs in the app; files
named `1.csv` through `6.csv` are labeled as Thursday measurements.
