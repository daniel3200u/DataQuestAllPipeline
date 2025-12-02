📘 Predicting Criminal Sentence Length Using Text Embeddings and Ensemble Learning

This project focuses on predicting criminal sentence length (in months) from Indonesian Supreme Court decision documents. Using a combination of text preprocessing, handcrafted feature extraction, classical TF-IDF representation, modern embeddings, and ensemble learning, this study achieves high prediction accuracy on 23,000+ court documents.

The workflow integrates both NLP and structured feature engineering to create a robust, interpretable, and high-performance predictive model for legal decision analysis.

📂 Dataset

Source: Indonesian Supreme Court Decision Directory

Total documents: 23,238

Format: PDF → OCR → cleaned text

Target variable: Sentence length (in months), extracted from the verdict

Train/Test split: 16,572 train — 6,666 test

Preprocessing includes noise removal (watermarks, headers, disclaimers), normalization, and consistency checks on extracted values.

🔧 Methodology
1️⃣ Text Cleaning

Remove non-ASCII characters

Remove repetitive headers, footers, and watermark text

Normalize text (lowercase, cleaned structure)

2️⃣ Handcrafted Feature Extraction

Extracted features include:

hukuman_bulan: baseline punishment extracted from verdict

num_pasal: number of unique law articles

num_pages: document page count

pengurangan_tahanan: detention reduction value

jumlah_kata_unik, keanekaragaman leksikal, discourse markers count

kronologi length

3️⃣ Text Embedding Approaches

Three embedding strategies were evaluated:

Embedding	Description
TF-IDF	Classical sparse representation, strong baseline
Qwen3-Embedding-0.6B	Contrastive-trained multilingual embedding
BGE-M3	Multi-lingual, multi-function, multi-granularity embedding
4️⃣ Outlier & Missing Value Handling

Outliers trimmed using 4 × Q3 rule

Logical corrections (e.g., detention reduction ≤ sentence length − 1)

Missing features handled via minimum-value imputation & native tree-boosting handling

5️⃣ Modeling

Models tested:

Linear Regression

XGBoost

LightGBM

CatBoost

Hyperparameter optimization performed using Optuna.

6️⃣ Weighted Ensemble

Final model uses weighted averaging of tuned models, with weights based on inverse MSE.

📈 Results
Baseline Model Performance (RMSE)

TF-IDF + LightGBM → 13.4658

TF-IDF + XGBoost → 13.7667

Qwen0.6B + CatBoost → 15.48

BGE-M3 + CatBoost → 15.95

After Hyperparameter Tuning

LightGBM → 13.1352

XGBoost → 13.5826

CatBoost → 13.9543

Final Model (Weighted Ensemble)

🚀 RMSE: 11.2114 — Best overall performance

The ensemble using TF-IDF + CatBoost + XGBoost + LightGBM outperformed both standalone classical and LLM-based embeddings.

Feature Importance Highlights

Extracted hukuman_bulan contributes 62.5% of model influence

Handcrafted features improved overall prediction robustness

Residual analysis indicates stable predictions with higher variance on extreme sentences

📊 Visual Insights (as described in report)

Preprocessing significantly reduced extreme outliers

Most features retained stable distributions after cleaning

Residual plot shows random distribution—indicating no systematic bias

Error increases with extremely long sentences (natural due to rarity)

🧪 Tech Stack

Python

Scikit-Learn

LightGBM, XGBoost, CatBoost

Optuna

SentenceTransformers

Pandas / NumPy

Matplotlib / Seaborn

🚀 How to Reproduce

Clone repository

Ensure dataset is placed in data/ directory

Run preprocessing and feature extraction script

Execute modeling notebook or pipeline

Evaluate ensemble model performance

📌 Key Contributions

Built one of the largest structured datasets of Indonesian court decisions

Combined classical TF-IDF with modern embeddings effectively

Developed domain-specific handcrafted features

Achieved RMSE improvement from ~13 → 11.21

Demonstrated the strength of classical representations for legal text

📬 Contact

For collaboration, questions, or academic use, feel free to reach out via issues or discussions.
