# RailGuard Local

Advanced, privacy-conscious, local-first railway crossing safety screening dashboard.

## Features
- 0–100 explainable crossing safety risk screen
- Monitor / Review / High Review / Critical Review
- Train and road traffic exposure
- Visibility, night visibility, lighting
- Warning-system and barrier coverage
- Weather and fog context
- Incident and near-miss signals
- Speeding and pedestrian exposure
- Zone analytics
- Exposure matrices
- Trend laboratory
- Crossing review
- Safety intervention sandbox
- CSV export
- No external APIs

## Run
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m py_compile app.py
python -m streamlit run app.py
```

The bundled dataset and visual are synthetic. This is decision support, not a safety certification or collision-probability guarantee.
