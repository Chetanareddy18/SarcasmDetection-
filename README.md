Sarcasm Detection System
Overview

Sarcasm alters the intended meaning of text, making it a major challenge for sentiment analysis and natural language understanding systems.
This project implements a deep learning–based sarcasm detection system that classifies text as sarcastic or non-sarcastic by learning contextual and sequential language patterns.

The system is designed to be modular, interpretable, and suitable for real-world text data such as social media posts, product reviews, and conversational content.

Table of Contents

Overview

Tech Stack

Problem Statement

Approach

Key Features

Project Structure

Installation

Usage

Results

Applications

Conclusion

Tech Stack

Python

Natural Language Processing (NLP)

TensorFlow & Keras

LSTM Neural Networks

Flask (for basic web deployment)

LIME & SHAP (model explainability)

Problem Statement

Traditional sentiment analysis systems often fail to detect sarcasm because the literal meaning of words does not reflect the true intent of the speaker.
This project addresses the problem by modeling contextual dependencies in text using deep learning techniques.

Approach

Preprocessed raw text data (cleaning, tokenization, padding, stopword removal)

Built a baseline machine learning model for performance comparison

Developed an LSTM-based neural network for capturing contextual patterns

Evaluated performance using accuracy, precision, recall, and F1-score

Integrated LIME and SHAP to interpret predictions and feature importance

Implemented a lightweight Flask application for testing predictions

Key Features

Context-aware sarcasm classification

Sequence-based learning using LSTM networks

Explainable predictions with LIME and SHAP

Modular and maintainable codebase

Suitable for real-world NLP use cases

Project Structure
SarcasmDetection/
│
├── app/
│   ├── server.py
│   ├── templates/
│   │   └── index.html
│   └── static/
│       └── style.css
│
├── data/
│   └── raw/
│
├── models/
│
├── src/
│   ├── preprocessing.py
│   ├── train_model.py
│   ├── predictions.py
│   └── explainability.py
│
├── requirements.txt
└── README.md

Installation

Clone the repository:

git clone https://github.com/Chetanareddy18/SarcasmDetection-.git


Navigate to the project directory:

cd sarcasm-detection


Install dependencies:

pip install -r requirements.txt

Usage

Train the model:

python src/train_model.py


Run the Flask application:

python app/server.py


Open your browser and navigate to:

http://localhost:5000


Enter text to classify sarcasm.

Results

Achieved strong performance in sarcasm detection tasks

Demonstrated improvement over baseline models

Provided transparent predictions through explainable AI techniques

Applications

Social media sentiment analysis

Customer feedback and review analysis

Conversational agents and chatbots

Opinion mining systems

Conclusion

This project demonstrates how contextual modeling and sequential learning can effectively address sarcasm detection in text.
By combining robust preprocessing, deep learning, and explainability techniques, the system delivers accurate and interpretable predictions suitable for real-world NLP applications.