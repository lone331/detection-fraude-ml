# 🏦 Bank Fraud Detection — ML Pipeline

> **Détection de transactions bancaires frauduleuses** grâce au Machine Learning  
> Dataset synthétique · 50 000 transactions · 5 modèles comparés

---

## 🎯 Objectif

Construire un pipeline ML complet pour **détecter automatiquement les fraudes bancaires**,
un problème réel avec un fort déséquilibre de classes (~1.8 % de fraudes), typique
des systèmes de détection en production.

---

## 📊 Dataset

| Paramètre             | Valeur           |
|-----------------------|------------------|
| Transactions totales  | 50 000           |
| Transactions légitimes| ~49 100 (98.2 %) |
| Transactions frauduleuses | ~900 (1.8 %) |
| Features              | 13               |
| Période simulée       | Année 2023       |

### Features clés

| Feature                | Description                                         |
|------------------------|-----------------------------------------------------|
| `transaction_amount`   | Montant de la transaction (€)                       |
| `hour_of_day`          | Heure de la transaction (0-23)                      |
| `distance_from_home`   | Distance marchand → domicile (km)                   |
| `transaction_frequency`| Nombre de tx dans les 24 dernières heures           |
| `merchant_risk_score`  | Score de risque du marchand (0-1)                   |
| `account_age_days`     | Ancienneté du compte (jours)                        |
| `card_present`         | Carte physique présentée (1) ou CNP (0)             |
| `country_mismatch`     | Pays de la transaction ≠ pays du compte             |
| `is_night`             | Transaction nocturne (22h-6h)                       |
| `risk_x_distance`      | Feature engineered : risque × log(distance)        |

---

## 🤖 Modèles Comparés

| Modèle               | Particularité                         |
|----------------------|---------------------------------------|
| Logistic Regression  | Baseline linéaire, interprétable      |
| Random Forest        | Ensemble robuste, feature importance  |
| Gradient Boosting    | Boosting séquentiel                   |
| XGBoost              | Boosting haute performance            |
| LightGBM             | Boosting rapide, grandes données      |

---

## ⚙️ Pipeline

```
Génération Dataset → EDA → Prétraitement → SMOTE → Entraînement → Évaluation → Export
```

1. **Génération** du dataset synthétique réaliste
2. **EDA** : distributions, corrélations, patterns temporels
3. **Prétraitement** : StandardScaler, feature engineering
4. **SMOTE** : sur-échantillonnage de la classe minoritaire
5. **Entraînement** : 5 modèles avec hyperparamètres optimisés
6. **Évaluation** : ROC-AUC, F1, Precision, Recall, Courbes PR
7. **Export** : meilleur modèle `.pkl`, dataset `.csv`, visualisations `.png`

---

## 🚀 Installation & Lancement

```bash
# Installer les dépendances
pip install numpy pandas matplotlib seaborn scikit-learn \
            imbalanced-learn xgboost lightgbm joblib

# Lancer le pipeline
python bank_fraud_detection.py
```

---

## 📁 Fichiers Générés

```
fraud_detection_output/
├── bank_transactions.csv          ← Dataset complet (50k lignes)
├── best_model.pkl                 ← Meilleur modèle sérialisé
├── scaler.pkl                     ← Scaler fitted
├── model_summary.json             ← Scores & métadonnées
├── 01_feature_distributions.png  ← Distributions légitimes vs fraudes
├── 02_correlation_matrix.png      ← Heatmap de corrélation
├── 03_temporal_patterns.png       ← Fraudes par heure & jour
├── 04_metrics_comparison.png      ← Tableau comparatif
├── 05_roc_pr_curves.png          ← Courbes ROC & Precision-Recall
├── 06_confusion_matrices.png      ← Matrices de confusion
├── 07_feature_importance.png      ← Importance des features (RF)
└── 08_fraud_probability_scatter.png ← Scatter des scores de fraude
```

---

## 📈 Résultats Attendus

| Modèle            | ROC-AUC (approx.) |
|-------------------|--------------------|
| LightGBM          | ~0.97              |
| XGBoost           | ~0.97              |
| Random Forest     | ~0.96              |
| Gradient Boosting | ~0.95              |
| Logistic Reg.     | ~0.88              |

---

## 🧠 Concepts ML Abordés

- **Déséquilibre de classes** et techniques de rééchantillonnage (SMOTE)
- **Feature Engineering** (features composées, log-transformations)
- **Ensemble Methods** (Bagging, Boosting)
- **Évaluation** adaptée aux classes déséquilibrées (ROC-AUC, PR-AUC > simple accuracy)
- **Sérialisation** de modèles avec `joblib`

---

## 🛠 Tech Stack

`Python 3.10+` · `scikit-learn` · `XGBoost` · `LightGBM` · `imbalanced-learn`  
`pandas` · `numpy` · `matplotlib` · `seaborn` · `joblib`

---

*Projet réalisé à des fins de démonstration portfolio — dataset 100 % synthétique*

