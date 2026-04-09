# Network Intrusion Detection System — ML Pipeline

> 98.04% accuracy on CICIDS-2018 using a Weighted RF+XGBoost Ensemble

## Overview
A complete ML pipeline for binary intrusion detection on the CICIDS-2018 
dataset, addressing class imbalance, high dimensionality, and generalisation.

## Key Results
| Model              | Accuracy | F1-Score |
|--------------------|----------|----------|
| Logistic Regression| 75.93%   | 60.64%   |
| Random Forest      | 97.58%   | 95.30%   |
| RF + XGBoost ✓     | 98.04%   | 96.15%   |

## Tech Stack
Python, XGBoost, scikit-learn, pandas, SHAP

## How to Run
pip install -r requirements.txt
python src/train.py

## Dataset
CICIDS-2018 (Canadian Institute for Cybersecurity)
Download: https://www.unb.ca/cic/datasets/ids-2018.html
