# 🏠 Housing Price Estimation

A machine learning web application that predicts residential property prices using **CatBoost Regression**. The application provides two ways to generate predictions: manual property input and bulk predictions through CSV file uploads.

## 🚀 Features

- **Manual Prediction:** Enter property details and get an estimated house price.
- **Bulk Prediction:** Upload a CSV file containing multiple properties and generate predictions.
- **Download Results:** Download the CSV file containing predicted prices.
- **Feature Engineering:** Automatically generates additional features from the original property details.
- **Input Validation:** Validates property details and uploaded CSV data.
- **Interactive Interface:** Built with Streamlit for a simple and user-friendly experience.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web application interface |
| CatBoost | Machine learning regression model |
| Pandas | Data processing and manipulation |
| NumPy | Numerical computations |
| Scikit-learn | Machine learning utilities |
| Joblib | Model serialization and loading |
| Matplotlib & Seaborn | Data visualization |

## 🧠 Machine Learning Model

- **Algorithm:** CatBoost Regressor
- **Model Type:** Regression
- **Target Transformation:** Logarithmic transformation (`log1p`)
- **Feature Engineering:** 29 model features, including property characteristics, location-based features, and derived features.
- **Model File:** `models/house_price_model_grouped.joblib`

The model uses historical King County housing data to estimate property prices.

## 📂 Project Structure

```text
Housing-Price-Streamlit/
│
├── models/
│   └── house_price_model_grouped.joblib
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Housing-Price-Streamlit.git
```

### 2. Navigate to the project directory

```bash
cd Housing-Price-Streamlit
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

**Windows:**

```powershell
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📊 How to Use

### Manual Prediction

1. Open the application.
2. Enter the required property details.
3. Submit the information.
4. View the estimated property price.

### CSV-Based Prediction

1. Prepare a CSV file containing the required property features.
2. Upload the CSV file through the application.
3. Generate predictions for all uploaded properties.
4. Download the output CSV containing predicted prices.

## ⚠️ Disclaimer

This project is developed for educational and machine learning demonstration purposes. Predictions are based on historical King County housing data and should not be considered real-time market valuations or professional property appraisals.

## 👨‍💻 Author

**Tirth M. Gojariya**

M.Tech – Computer Science and Engineering

---

⭐ If you find this project useful, consider giving the repository a star!