# Deep Autoencoder for Secure IoT Device Classification with Data Authentication

This is an AI-assisted, runnable reconstruction of the machine-learning workflow described in the academic report, B6. group documentation_FINAL-1.docx. The original source files and dataset were unavailable. All included traffic records and results are synthetic, not real IoT observations.

## Workflow
- Generate fictional device traffic features matching the report's column names.
- Split data into stratified training and testing sets (80:20).
- Impute missing values, encode categorical features and scale numerical features using training data only.
- Compare Gaussian Naive Bayes, Multinomial Naive Bayes, Decision Tree and DAE-Tree.
- Train a deep denoising autoencoder to reconstruct clean inputs from corrupted inputs; extract its six-dimensional bottleneck and train a decision tree on those features.
- Evaluate accuracy, weighted precision, recall and F1, save confusion matrices and predict sample device categories.

## Run
```bash
pip install -r requirements.txt
python generate_data.py
python train.py
```
The CSV data and example outputs are included. Running train.py regenerates results.

## Authentication demonstration
authenticate.py separately demonstrates HMAC-SHA256 file integrity/authenticity with an independently shared secret. Use a securely generated secret in the IOT_HMAC_KEY environment variable (never commit it).
```bash
python authenticate.py sign data/synthetic_iot.csv
python authenticate.py verify data/synthetic_iot.csv --tag <trusted-tag>
```
Replace the placeholder with a trusted tag from the sender. Classification alone does not authenticate devices.

## Differences from the academic report
This reconstruction uses scikit-learn's deep MLP autoencoder instead of TensorFlow/Keras, a standard decision tree instead of the report's custom classifier, and a balanced synthetic dataset instead of ADASYN. It fixes the report's feature-flow issue by passing the encoded bottleneck to the tree. It is a command-line demonstration, not the original Flask/SQLite login, email OTP or web dashboard. HMAC is a separate illustrative integrity feature, not a reproduction of the report's login mechanism. No real-world security or classification performance is claimed. Original reported metrics cannot be reproduced without original data.
