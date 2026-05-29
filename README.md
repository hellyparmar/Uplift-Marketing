# Uplift Modeling for Precision Marketing
*(Python 3.10 | CausalML | EconML | Starbucks Dataset)*

### Problem Statement
Traditional marketing models often waste budget by targeting "Sure Things"—customers who would have converted even without an offer. Naive propensity models fail to distinguish between natural buyers and those whose behavior is truly changed by the intervention, leading to suboptimal ROI and campaign cannibalization.

### What is Uplift Modeling?
Uplift modeling is a causal inference technique that estimates the incremental impact of a treatment (e.g., a promotional offer) on an individual's behavior. It allows businesses to identify "Persuadables"—the specific segment that converts only when treated—while avoiding "Do Not Disturb" groups where marketing is counter-productive.

| | Would Buy Without Offer | Would Not Buy Without Offer |
|---|---|---|
| **Responds to Offer** | Sure Things | **Persuadables ✓** |
| **Doesn't Respond to Offer** | Lost Causes | Do Not Disturb |

### Dataset
This project uses the **Starbucks Rewards Program Dataset**, which contains simulated data that mimics customer behavior on the Starbucks rewards mobile app.
- `portfolio.csv`: Offer metadata (type, difficulty, reward, duration, channels).
- `profile.csv`: Customer demographics (age, gender, income, membership tenure).
- `transcript.csv`: Event logs (offers received, viewed, completed, and transactions).
[Source: Kaggle - Starbucks Rewards Dataset](https://www.kaggle.com/datasets/janiobachmann/starbucks-rewards-program-dataset)

### Approach
1. **Treatment Construction**: Defining treatment ($T=1$) as received AND viewed offers vs. control ($T=0$) as received but not viewed.
2. **Feature Engineering**: Cleaning demographics, handling anomalies (age 118), and merging offer-level metadata.
3. **Meta-Learners**: Implementing and comparing **S-Learner**, **T-Learner**, and **X-Learner** (optimized for imbalanced data).
4. **Qini Evaluation**: Building custom **Qini Curves** and **AUUC** (Area Under Uplift Curve) from scratch to measure incremental gains.
5. **SHAP Interpretability**: Using **SHAP** values to decode features (income, tenure) driving the treatment effect.
6. **ROI Simulation**: Calculating the financial impact of uplift-based targeting vs. random targeting baselines.

### Key Results
* **117.3% Net ROI**: Switching from random targeting to Uplift-based targeting at a 30% budget constraint yielded an impressive **117.3% ROI** compared to just **4.7%** under random targeting.
* **$16,893 Incremental Revenue**: Uplift targeting generated **675.7 more incremental conversions**, resulting in an additional **$16,893 in net profit** for the same budget.
* **83% Persuadables Identified**: Correctly segmented the customer base to isolate the most responsive audience, enabling a **16.8% campaign size reduction** with zero lost conversions.

### Visualized Insights
#### 1. Qini Curve (Meta-Learner Comparison)
The T-Learner model achieved the highest AUUC (**2573.0**), substantially outperforming the S-Learner and X-Learner.
![Qini Curve](outputs/qini_curve.png)

#### 2. Business ROI Gains
Uplift-based targeting more than doubles net marketing efficiency under budget constraints.
![ROI Comparison](outputs/roi_comparison.png)

#### 3. Customer Segments
Successfully partitioned the customer base into actionable segments to eliminate marketing waste.
![Customer Segments](outputs/customer_segments_pie.png)

### Project Structure
```text
uplift_marketing/
├── data/           # Raw and processed datasets
├── notebooks/      # EDA and Final Report
│   ├── 01_EDA.ipynb
│   └── 02_Final_Report.ipynb
├── src/            # Modular pipeline source code
│   ├── data_loader.py
│   ├── features.py
│   ├── models.py
│   ├── evaluation.py
│   ├── segmentation.py
│   └── roi_calculator.py
├── outputs/        # Generated visual plots and pickle predictions
├── tests/          # Unit tests verifying pipeline components
├── requirements.txt
├── run_pipeline.py # Orchestrator script to run the full pipeline
└── README.md
```

### How to Run

1. **Clone the Repository**:
   ```bash
   git clone <repository_url>
   cd uplift_marketing
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Complete End-to-End Pipeline**:
   The `run_pipeline.py` script automatically downloads the dataset (using a robust GitHub fallback if Kaggle keys are absent), constructs features, trains meta-learners, evaluates results, and simulates business ROI:
   ```bash
   python run_pipeline.py
   ```

4. **Run the Unit Test Suite**:
   ```bash
   pytest tests/
   ```

### Skills Demonstrated
**Causal Inference | CATE Estimation | Meta-Learners (S, T, X) | Qini Curves & AUUC | SHAP Model Interpretability | Business Strategy & ROI Simulation | Unit Testing**
