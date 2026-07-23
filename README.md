# Parkinson's Disease Prediction Using Machine Learning

A machine learning-based web application that predicts the likelihood of **Parkinson's Disease** from voice measurements. The project uses a trained classification model and provides predictions through a simple **Flask** web interface.

---

## Features

- Predicts Parkinson's disease using voice features
- User-friendly Flask web interface
- Real-time prediction
- Pre-trained machine learning model
- Simple and responsive interface
- Fast and accurate classification

---

## Technologies Used

### Programming Language
- Python

### Machine Learning
- Scikit-learn
- Pandas
- NumPy

### Web Framework
- Flask

### Frontend
- HTML
- CSS

### Model Storage
- Pickle (.pkl)

---

## Project Architecture

The application follows a simple machine learning workflow where the user enters voice measurements through the Flask web interface. The input is preprocessed and passed to the trained machine learning model, which predicts whether the person is likely to have Parkinson's disease.



## Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/Parkinsons-Voice-Classification.git
cd Parkinsons-Voice-Classification
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

**Windows**

```bash
venv\Scripts\activate
```

**Linux/macOS**

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements1.txt
```

### 5. Run the application

```bash
python app2.py
```

Open the application in your browser:

```
http://127.0.0.1:5000
```

---

## Workflow

1. Load the Parkinson's voice dataset.
2. Train the machine learning classification model.
3. Save the trained model as `parkinsons_model.pkl`.
4. Enter voice feature values through the web interface.
5. Predict whether the person has Parkinson's disease.
6. Display the prediction result instantly.

---

## Dataset

The project uses the **Parkinson's Voice Dataset**, which contains biomedical voice measurements collected from healthy individuals and patients diagnosed with Parkinson's disease.

---

## Machine Learning Pipeline

- Data Preprocessing
- Feature Selection
- Model Training
- Model Evaluation
- Model Saving
- Prediction using Flask

---

## Future Enhancements

- Improve prediction accuracy using advanced ensemble models.
- Deploy the application on cloud platforms.
- Add graphical visualization of prediction confidence.
- Integrate patient history management.
- Support batch prediction using CSV files.

---

## Learning Outcomes

This project helped in understanding:

- Machine Learning Classification
- Data Preprocessing
- Model Training and Evaluation
- Flask Web Development
- Model Deployment
- Python for Healthcare Applications

