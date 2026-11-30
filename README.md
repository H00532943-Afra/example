# HIV Outcomes Modeling Demo

The app scores hypothetical profiles using the Logistic Regression model from
Notebook 02. It also shows the held-out results, an interactive classification
cutoff comparison, and the aggregate data cleaning audit.

## Run locally

Use Python 3.12 and run these commands from the app folder.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Keep `app.py`, `model_data.json`, and `requirements.txt` together. The JSON
contains the fitted model parameters and aggregate confusion matrices. The app
runs without access to the source workbook or the cleaned patient-level CSV.

## Deploy on Streamlit Community Cloud

1. Commit the three app files to the GitHub branch you want to deploy. They can
   live together in a folder such as `hiv_demo/`.
2. At [Streamlit Community Cloud](https://share.streamlit.io/), choose **Create
   app** and select the option to use an existing app.
3. Choose your repository and branch. If you used the `hiv_demo/` folder, set
   the main file path to `hiv_demo/app.py`. For files at the repository root, use
   `app.py`.
4. In **Advanced settings**, choose Python 3.12, then click **Deploy**.
5. Open the generated `streamlit.app` link and run the default hypothetical
   profile. In **Model results**, check that the 50% cutoff shows 4,864 false
   negatives and compare it with an exploratory 5% cutoff.

[Streamlit deployment documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

## Model provenance

The exported model uses the same predictor encoding, standardization, fitted
coefficients, and train/test split as Notebook 02. At the default cutoff, it
predicted the majority class throughout the held-out test set. Cutoff exploration
illustrates the precision–recall trade-off. Use hypothetical inputs for this
coursework demo.
