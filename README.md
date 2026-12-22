# Loan approval app (Flask + SVM)

## Screenshot

![Loan approval app form](screenshot.png)

## Features

- Simple form for applicant and loan details
- SVM model tuned with GridSearchCV (RBF kernel, C=100)
- About 76% test accuracy (always approving would score 65%)
## Run
    python -m venv venv
    venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
    pip install -r requirements.txt
    python app.py

Open http://127.0.0.1:5000

## Note
`preprocessor.pkl` was not available, so `preprocessing.py` rebuilds it from the model and data.
If you have the original, compare its output with `transform()`.
Test accuracy is about 76%. This is a learning project, not for real lending decisions.
