# Spam vs Ham Detector

A production-ready Streamlit application for classifying text messages as **spam** or **ham** (not spam) using a TF-IDF vectorizer and Multinomial Naive Bayes.

## 🛠️ Project Structure

```
spam-ham-detector/
│
├── app.py              # Streamlit front end
├── train.py            # Training script for the model
├── model/              # directory where pickled artifacts are stored
│   ├── spam_model.pkl
│   ├── vectorizer.pkl (if saved separately)
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

## 📥 Dataset

The training script expects a CSV file named `spam.csv` in the same directory. The format should be:

| Column | Description           |
|--------|-----------------------|
| v1     | Label (`spam` or `ham`)|
| v2     | Message text          |

You can download the [SMS Spam Collection dataset](https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection) and rename it accordingly. Alternatively, after downloading the original `SMSSpamCollection` file (tab‑delimited), run the provided helper to generate a proper CSV:

```bash
python convert_dataset.py
```

## 🚀 Setup

1. **Clone or download** this repository to your machine.
2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate   # Linux/macOS
   venv\Scripts\activate    # Windows
   ```
3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
4. **Place `spam.csv`** in the project root alongside `train.py`.

## 🏗️ Training the Model

Run the training script to build and serialize the classifier:

```bash
python train.py
```

This will train a TF-IDF + MultinomialNB pipeline, evaluate on a hold-out set and save the model to `model/spam_model.pkl`.

## 💡 Using the Streamlit App

Start the web interface with:

```bash
streamlit run app.py
```

- Enter any text message into the textarea.
- Click **Predict** to see whether it's spam or ham and view the confidence score.

## 🧩 Modular Code & Best Practices

- `train.py` contains the training workflow and text preprocessing helper.
- `app.py` handles loading the trained pipeline, preprocessing input, and rendering the UI.
- Model artifacts are pickled using `pickle` into the `model/` folder.
- Preprocessing is consistent between training and inference.
- Streamlit UI is clean and styled with a gradient background.

## 📦 Deployment

This project can be deployed to any service that supports Python/Streamlit such as Streamlit Cloud, Heroku, or AWS Elastic Beanstalk. Ensure `spam.csv` is used only for training; the app loads serialized artifacts.

---

*Made with 💙 by a senior ML engineer.*
