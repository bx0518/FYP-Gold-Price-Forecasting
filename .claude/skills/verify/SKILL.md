---
name: verify
description: Run the gold price dashboard like a user and confirm it works. Use after changing dashboard.py, requirements.txt, a saved model or a scaler.
---

1. Run `python scripts/check.py --full`, using the Python from `.venv` if there is one. It must pass, and a skipped dashboard test does not count as a pass.
2. Start the dashboard. In the desktop app, use the `dashboard` preview. Elsewhere, run `python -m streamlit run dashboard.py --server.headless true`.
3. With live Yahoo Finance data, check that:
   - the latest 30 trading days show a chart and a table, and no price is 0
   - the prediction button gives a price near the latest close
   - each of the four tickers under Historical Data loads
4. Stop the dashboard. Report what you saw, with a screenshot if you can take one. If Yahoo Finance could not be reached, say that the live part was not checked.
