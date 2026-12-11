# Football Predictor

Daily-updated match analytics and predictions (Poisson model), powered by football-data.org and GitHub Actions.

## Setup
1. Get a free API key at https://www.football-data.org/client/register
2. In your GitHub repo: Settings → Secrets and variables → Actions → New secret → `API_KEY`
3. Edit `COMPETITION` in `.github/workflows/daily.yml` (PL, PD, SA, BL1, FL1, CL)
4. Actions tab → "Daily update" → Run workflow
5. Deploy `app.py` on https://share.streamlit.io (connect the repo)

## Run locally
```
pip install -r requirements.txt
export API_KEY=your_key
python src/fetch_data.py && python src/predict.py
streamlit run app.py
```

Predictions are probabilities, not guarantees.
