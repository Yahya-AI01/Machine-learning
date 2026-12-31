# FIFA_WC_2026_joueurs_decisifs
## Machine Learning & Interactive Football Analytics

An end-to-end Data Science project exploring the factors associated with decisive player performances during the **FIFA World Cup 2026**.

The project combines post-tournament data analysis, Machine Learning models and an interactive football analytics dashboard built with Python.

A player is considered **decisive** if they record at least one goal or one assist during the tournament.

---

## Project Overview

This project is divided into two complementary parts:

### 1. Machine Learning & Data Analysis – Google Colab

A post-tournament analysis conducted using Python and Scikit-learn on a dataset containing **1,248 players**.

Main steps:

- Data loading, cleaning and preprocessing.
- Data merging and feature engineering.
- Exploratory Data Analysis (EDA).
- Player performance analysis.
- Binary classification to identify decisive players.
- Multiclass classification to predict player positions.
- Regression to estimate players' market values.
- Model comparison and evaluation.

**Classification algorithms explored:**
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)
- Decision Tree
- Random Forest
- Naive Bayes

**Evaluation metrics:**
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC-AUC
- Cross-validation

### 2. Interactive Football Analytics – Dash

An interactive web dashboard developed with **Dash and Plotly** to explore player performance and model results.

Dashboard features:

- **Interactive Lineups:** Explore football formations and player information.
- **Custom Player Simulation:** Create a player profile by selecting position, age, height and team.
- **Estimated Probability:** Visualize the model's estimated probability of a player being decisive.
- **Player Comparison:** Compare two players through interactive radar charts.
- **Surprise Map:** Explore unexpected player performances using a scatter plot.
- **Player Statistics:** Display goals, assists and other relevant performance indicators.

---

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Data Visualization | Matplotlib, Seaborn, Plotly |
| Interactive Dashboard | Dash |
| Development Environment | Google Colab |

---

## Dataset

The project uses the FIFA World Cup 2026 dataset.

The analysis combines three main data tables:

- `squads_and_players.csv` – Player information.
- `player_stats.csv` – Tournament statistics.
- `teams.csv` – Team information and pre-tournament ratings.

**Dataset size:** 1,248 players.

**Main variables:**
- Age
- Height
- Position
- Market value
- Matches played
- Matches started
- Minutes played
- Goals
- Assists
- Team Elo rating
- FIFA pre-tournament ranking

Source: [FIFA World Cup 2026 Dataset – mominullptr](https://github.com/mominullptr/FIFA-World-Cup-2026-Dataset)

---

## Key Findings

The analysis produced several observations:

- Kylian Mbappé ranked first in the analyzed dataset with 10 goals and 4 assists.
- Naive Bayes achieved the best cross-validation F1-score among the evaluated binary classification models, approximately 0.55.
- The Random Forest analysis highlighted minutes played, market value and matches played as important features.
- Player-position classification achieved approximately 52% accuracy in cross-validation, compared with a baseline of approximately 34%.
- Regression models were used to estimate players' log-transformed market values.

These results are specific to the dataset and experimental methodology used in this project.

---

## Project Structure

The project contains two main deliverables:

```text
FIFA_WC_2026_joueurs_decisifs/
│
├── FIFA_WC_2026_joueurs_decisifs.pdf
│   └── Complete Machine Learning and Data Analysis report
│       developed using Google Colab
│
├── Radar_des_joueurs_decisifs.pdf
│   └── Interactive Dash dashboard presentation
│
└── README.md
```

The PDF reports document the analysis, methodology, model evaluation and dashboard features.

---

## Installation & Execution

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd FIFA_WC_2026_joueurs_decisifs
```

### 2. Install the required libraries

```bash
pip install pandas numpy scikit-learn matplotlib seaborn plotly dash
```

### 3. Run the Machine Learning analysis

Open the Google Colab notebook and execute the cells sequentially.

### 4. Run the interactive dashboard

Open the Dash application in your Python development environment and execute its main Python file.

The dashboard will provide a local URL that can be opened in your browser.

---

## Important Note

This project is a **retrospective analysis** of tournament performances. It is designed for educational and analytical purposes.

The decisive-player classification in the Colab analysis uses observed tournament playing time and other available features. It is therefore not a pre-tournament prediction model.

The dashboard provides estimated probabilities based on its own player-profile model. These estimates should not be interpreted as guarantees of future performance.

Market values and some dataset fields may also contain estimated or unverified information.

**This project is an analytical and educational exercise, not a betting tool.**

---

## Learning Outcomes

Through this project, I strengthened my practical skills in:

- Data preprocessing and exploratory analysis.
- Supervised Machine Learning.
- Classification and regression.
- Model evaluation and comparison.
- Feature importance interpretation.
- Interactive dashboard development.
- Python programming and data visualization.

---

## Author

**Yahya Misky**

Data Science & Artificial Intelligence Student

Interested in Data Science, Machine Learning and AI-driven applications.

---

## Keywords

`Python` `DataScience` `MachineLearning` `FootballAnalytics` `FIFA2026` `GoogleColab` `Dash` `Plotly` `ScikitLearn` `DataVisualization`

