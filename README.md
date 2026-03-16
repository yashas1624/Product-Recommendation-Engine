🛍️ Product Recommendation Engine

A Machine Learning product recommendation system built with Python and Streamlit that suggests products to users using collaborative filtering and matrix factorization techniques.

The system also generates AI explanations for recommendations using a local language model.

🚀 Features

📊 Dataset analysis and visualization

👥 User-User Collaborative Filtering

🔢 SVD Matrix Factorization

🤖 AI-generated explanations for recommendations

📁 Upload your own dataset (CSV)

📈 Rating distribution charts

🔍 View user rating history

🔥 Popular product recommendations for new users

🧠 Recommendation Methods
1️⃣ User-User Collaborative Filtering

Finds users with similar rating patterns

Recommends products liked by those similar users.

2️⃣ SVD Matrix Factorization

Decomposes the user-product matrix into latent features

Predicts missing ratings to recommend products.

3️⃣ Cold Start Strategy

For new users without ratings, the system recommends popular products based on weighted average ratings.

🤖 AI Explanation System

The system uses Hugging Face Transformers with the FLAN-T5 Base model to generate natural-language explanations such as:

"Because you liked Wireless Headphones and Laptop Stand, you might enjoy this product as well."

If the model is unavailable, the app automatically falls back to rule-based explanations.

🖥️ Interface

The application is built using Streamlit, providing an interactive interface for:

Selecting users

Comparing recommendation methods

Viewing recommendation scores

Generating explanations

📦 Installation

Clone the repository:

git clone https://github.com/yourusername/product-recommendation-engine.git
cd product-recommendation-engine


Install dependencies:

pip install -r requirements.txt


Dependencies include:

pandas

numpy

scikit-learn

scipy

scikit-surprise

streamlit

transformers

torch

▶️ Running the Application

Start the Streamlit app:

streamlit run app.py


The app will open in your browser.

📂 Project Structure
project/
│
├── app.py                # Streamlit application
├── model.py              # Recommendation algorithms
├── llm_explain.py        # AI explanation generator
├── requirements.txt      # Python dependencies
└── README.md             # Project documentation

📊 Dataset

The system includes a built-in demo dataset with:

20 users

15 products

Simulated ratings

You can also upload your own CSV with the format:

userId, productId, rating


Example:

User_1,P001,5
User_1,P003,4
User_2,P002,3

📈 Evaluation

The SVD model is evaluated using:

RMSE (Root Mean Squared Error)

MAE (Mean Absolute Error)

Lower values indicate better prediction accuracy.

🎓 Project Purpose

This project demonstrates:

Recommender systems

Collaborative filtering

Matrix factorization

Machine learning model evaluation

LLM-based explanations

Suitable for Machine Learning / AI academic projects.

🛠️ Technologies Used

Python

Streamlit

scikit-learn

PyTorch

Hugging Face Transformers

NumPy

Pandas
