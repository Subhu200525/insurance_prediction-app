# 🏥 Insurance Charges Predictor

A Machine Learning web application that predicts individual medical insurance charges based on personal and lifestyle information using **Linear Regression**.

The application is built using Python, Scikit-learn, Pandas, and Streamlit. Users can enter their details and get an estimated insurance charge through a simple and interactive interface.

---

## 🚀 Project Overview

Medical insurance charges depend on several factors, including age, BMI, smoking habits, and the number of children.

This project uses a **Linear Regression model** to analyze these factors and predict estimated medical insurance costs.

The project also includes a Streamlit frontend that allows users to interact with the trained model without writing any Python code.

---

## ✨ Features

- Predict medical insurance charges.
- Interactive Streamlit web interface.
- User input for personal and lifestyle information.
- Linear Regression machine learning model.
- Model evaluation using test data.
- Model performance visualization.
- Automatic model training when the application starts.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning |
| Linear Regression | Prediction algorithm |
| Streamlit | Frontend development |

---

## 📂 Project Structure

```text
Insurance_Charges_Predictor/
│
├── app.py
├── insurance.csv
├── requirements.txt
└── README.md
```

**File Description:**

- `app.py` – Contains the Streamlit interface, preprocessing, model training, and prediction logic.
- `insurance.csv` – Dataset used to train and evaluate the model.
- `requirements.txt` – Required Python libraries.
- `README.md` – Project documentation.

---

## 📊 Dataset Information

The project uses a medical insurance dataset containing personal and lifestyle information.

**Dataset Features:**

| Feature | Description |
|---|---|
| age | Age of the individual |
| sex | Gender |
| bmi | Body Mass Index |
| children | Number of dependent children |
| smoker | Smoking status |
| region | Residential region |
| charges | Medical insurance cost (Target Variable) |

**Target Variable:** `charges`

---

## ⚙️ Installation & Setup

Follow these steps to run the project on your local machine.

### 1. Clone the Repository

```bash
git clone https://github.com/Subhu200525/insurance_prediction-app
```

### 2. Navigate to the Project Folder

```bash
cd Insurance_Charges_Predictor
```

### 3. Install Required Libraries

```bash
python -m pip install -r requirements.txt
```

### 4. Add the Dataset

Make sure `insurance.csv` is available inside the project folder.

### 5. Run the Streamlit Application

```bash
python -m streamlit run app.py
```

### 6. Open the Application

Streamlit will automatically open the application in your browser.

If it doesn't open automatically, visit:

```text
http://localhost:8501
```

---

## 🖥️ How to Use

1. Open the Streamlit application.
2. Navigate to the **Make a Prediction** section.
3. Enter the required personal information.
4. Select smoking status and residential region.
5. Click on **Predict Insurance Charges**.
6. View your estimated medical insurance charges.

You can also visit the **Model Overview** section to explore model evaluation metrics and visualizations.

---

## 🤖 Machine Learning Workflow

The project follows these machine learning steps:

1. Data Collection – Load the insurance dataset.
2. Data Preprocessing – Clean and prepare the dataset.
3. Feature Selection – Select relevant input features.
4. Encoding – Convert categorical variables into numerical values.
5. Train-Test Split – Divide the dataset into training and testing sets.
6. Feature Scaling – Apply StandardScaler to numerical features.
7. Model Training – Train a Linear Regression model.
8. Model Evaluation – Evaluate predictions using test data.
9. Prediction – Generate estimated insurance charges through Streamlit.

---

## 📈 Model Evaluation

The model is evaluated using test data.

The application displays:

- **R² Score:** Measures how well the model explains variations in insurance charges.
- **Actual vs Predicted Visualization:** Helps compare actual insurance charges with predicted values.

*Note: Model performance depends on the dataset, feature selection, and preprocessing methods. Predictions are estimates and should not be treated as actual insurance quotations.*

---


