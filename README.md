# 📦 Online Shopping Return Prediction

A machine learning project that predicts whether an online shopping order is likely to be **Returned** or **Not Returned** based on customer, order, delivery, payment, and rating information.

The project includes data preprocessing, feature engineering, machine learning model training, evaluation, and an interactive **Streamlit web application** for making predictions.

---

## 📌 Project Overview

Product returns are an important challenge in e-commerce. Understanding the factors associated with returns can help businesses improve customer experience and reduce unnecessary return costs.

This project uses customer and order information to build a machine learning classification model that predicts the likelihood of an order being returned.

The project covers:

- Data cleaning and preprocessing
- Exploratory Data Analysis (EDA)
- Feature engineering
- Categorical feature encoding
- Date feature extraction
- Machine learning classification
- Model evaluation
- Prediction probability analysis
- Streamlit web application
- Model deployment

---

## 🚀 Features

### 👤 Customer Information

The application uses:

- Customer age
- Customer gender
- Customer rating

### 🛒 Order Information

The model considers:

- Product category
- Payment method
- Order value
- Delivery time

### 📅 Order Date

The order date is transformed into useful features:

- Order year
- Order month
- Order day
- Day of the week

### 🤖 Return Prediction

The application predicts whether an order is:

- 📦 **Returned**
- ✅ **Not Returned**

### 📊 Prediction Probability

The application also displays the model's estimated probability for the prediction.

---

## 🧠 Machine Learning

The project uses a **Random Forest Classifier** for return prediction.

Categorical features are processed using **OneHotEncoder**, while numerical features are passed through the preprocessing pipeline.

The preprocessing and machine learning model are combined into a single Scikit-learn `Pipeline`.

This ensures that the same preprocessing steps used during training are automatically applied when making predictions in the Streamlit application.

### Model Workflow

```text
Raw Customer & Order Data
          ↓
Data Cleaning
          ↓
Feature Engineering
          ↓
Train / Test Split
          ↓
Categorical Encoding
          ↓
Random Forest Classifier
          ↓
Model Evaluation
          ↓
Saved Model
          ↓
Streamlit Application
📊 Dataset

The project uses an E-commerce Customer Behavior dataset containing 5,000 customer/order records.

The dataset contains information related to:

Customer age
Customer gender
Product category
Payment method
Order value
Delivery time
Customer rating
Order date
Return status

The target variable is:

returned

with two possible outcomes:

Yes
No

The raw dataset is not required by the deployed Streamlit application because the trained model is saved separately as a .pkl file.

🛠️ Technologies Used
Python
Pandas
NumPy
Scikit-learn
Joblib
Matplotlib
Jupyter Notebook
VS Code
Streamlit
📂 Project Structure
online-shopping-return-prediction/
│
├── app.py
├── online_shopping_return_prediction.ipynb
├── return_prediction_model.pkl
├── requirements.txt
├── README.md
└── .gitignore
File Description
File	Description
app.py	Streamlit web application
online_shopping_return_prediction.ipynb	Data analysis and machine learning notebook
return_prediction_model.pkl	Trained Random Forest prediction pipeline
requirements.txt	Required Python libraries
README.md	Project documentation
.gitignore	Files excluded from Git
📈 Model Evaluation

The model is evaluated using:

Accuracy
Precision
Recall
F1-score
Confusion Matrix

Example evaluation:

Accuracy
Precision
Recall
F1-score
Confusion Matrix

The exact evaluation results depend on the final trained model and dataset split.

▶️ Run Locally
1. Clone the repository
git clone https://github.com/haaaaan4/python.git
2. Open the project directory
cd python
3. Install dependencies
pip install -r requirements.txt
4. Run the Streamlit application
python -m streamlit run app.py

The application will open at:

http://localhost:8501
🌐 Streamlit Deployment

The application can be deployed using Streamlit Community Cloud.

Deployment structure:

GitHub Repository
       ↓
Streamlit Community Cloud
       ↓
Live Web Application

The Streamlit application requires:

app.py
return_prediction_model.pkl
requirements.txt

to be available in the repository.

🔮 Future Improvements
Improve model accuracy
Compare Random Forest with XGBoost and other classification models
Perform hyperparameter tuning
Add additional customer behavior features
Add interactive data visualizations
Add feature importance visualization
Improve prediction probability calibration
Add a customer return-risk dashboard
Deploy the application publicly
🎯 Project Goal

The main goal of this project is to demonstrate how machine learning can be applied to e-commerce data to predict customer order returns and build the model into a usable web application.

👨‍💻 Author

Muhammed Alhaan

GitHub:

https://github.com/haaaaan4

⭐ Project

If you find this project useful or interesting, consider giving the repository a ⭐ on GitHub.