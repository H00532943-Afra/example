# HIV Five-Year Outcome Demo

This Streamlit coursework demo uses a fitted Logistic Regression model. Enter a fictional profile and select **Predict outcome**.

- **Class 0** means no death was recorded within five years.
- **Class 1** means death was recorded within five years.

The model predicts Class 1 when its score exceeds 50%. The original holdout evaluation had 0% recall for Class 1 at this cutoff, so the demo may commonly return Class 0. The model has no clinical validation.

Install dependencies with `pip install -r requirements.txt` and run `streamlit run app.py`. For Streamlit Community Cloud, place `app.py`, `model_data.json`, and `requirements.txt` in the root of a separate GitHub repository and select `app.py` as the entry point.
