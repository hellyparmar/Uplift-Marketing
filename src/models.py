import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.base import clone
from evaluation import (
    compute_qini_curve, 
    compute_auuc, 
    plot_qini_curve, 
    print_results_table,
    run_shap_analysis
)
from segmentation import (
    segment_customers,
    plot_segment_distribution,
    print_segment_summary,
    compute_budget_efficiency
)

class SLearner:
    """
    S-Learner for Uplift Modeling.
    Uses a single model with treatment (T) as a feature.
    CATE = P(Y=1 | X, T=1) - P(Y=1 | X, T=0)
    """
    def __init__(self, base_model=None):
        if base_model is None:
            self.base_model = GradientBoostingClassifier(random_state=42)
        else:
            self.base_model = base_model
            
    def _prepare_X_with_T(self, X, T):
        """Concatenate T as a feature to X."""
        X_T = X.copy()
        X_T['treatment'] = T
        return X_T

    def fit(self, X, T, Y):
        """Fit the base model on X and T."""
        X_with_T = self._prepare_X_with_T(X, T)
        self.base_model.fit(X_with_T, Y)
        return self

    def predict_cate(self, X):
        """
        Predict Conditional Average Treatment Effect (CATE).
        CATE(x) = E[Y|X=x, T=1] - E[Y|X=x, T=0]
        """
        # Predict for T=1
        X_T1 = X.copy()
        X_T1['treatment'] = 1
        mu_1 = self.base_model.predict_proba(X_T1)[:, 1]
        
        # Predict for T=0
        X_T0 = X.copy()
        X_T0['treatment'] = 0
        mu_0 = self.base_model.predict_proba(X_T0)[:, 1]
        
        return mu_1 - mu_0

class TLearner:
    """
    T-Learner for Uplift Modeling.
    Trains two separate models: one for treatment, one for control.
    CATE = P(Y=1 | X, T=1) - P(Y=1 | X, T=0)
    """
    def __init__(self, base_model=None):
        if base_model is None:
            self.mu1 = GradientBoostingClassifier(random_state=42)
            self.mu0 = GradientBoostingClassifier(random_state=42)
        else:
            # We need deep copies to avoid sharing the same model object
            self.mu1 = clone(base_model)
            self.mu0 = clone(base_model)
            
    def fit(self, X, T, Y):
        """Fit mu1 on treatment subset, mu0 on control subset."""
        X_1, Y_1 = X[T == 1], Y[T == 1]
        X_0, Y_0 = X[T == 0], Y[T == 0]
        
        self.mu1.fit(X_1, Y_1)
        self.mu0.fit(X_0, Y_0)
        return self

    def predict_cate(self, X):
        """Predict CATE using the difference between the two models."""
        prob_1 = self.mu1.predict_proba(X)[:, 1]
        prob_0 = self.mu0.predict_proba(X)[:, 1]
        return prob_1 - prob_0

class XLearnerWrapper:
    """
    X-Learner for Uplift Modeling using CausalML.
    Handles treatment/control imbalance via a 3-stage meta-learner.
    """
    def __init__(self):
        from causalml.inference.meta import BaseXLearner
        from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
        
        # BaseXLearner requires outcome learners (classifiers for binary Y) 
        # and effect learners (regressors for the second stage)
        self.xl = BaseXLearner(
            learner=GradientBoostingRegressor(random_state=42),
            control_outcome_learner=GradientBoostingClassifier(random_state=42),
            treatment_outcome_learner=GradientBoostingClassifier(random_state=42)
        )
    
    def fit(self, X, T, Y):
        """Fit the X-Learner."""
        # CausalML expects T as a numeric array and Y as a numeric array
        self.xl.fit(X=X, treatment=T, y=Y)
        return self

    def predict_cate(self, X):
        """Predict CATE using the X-Learner."""
        # Returns a 2D array, we want the first column
        return self.xl.predict(X).flatten()

def main():
    print("--- Training Uplift Models (S vs T vs X Learners) ---")
    
    # 1. Load Processed Data
    data_dir = "data/processed"
    try:
        X = pd.read_parquet(os.path.join(data_dir, "X.parquet"))
        T = pd.read_parquet(os.path.join(data_dir, "T.parquet"))['T']
        Y = pd.read_parquet(os.path.join(data_dir, "Y.parquet"))['Y']
    except Exception as e:
        print(f"Error loading data: {e}. Please run src/prepare_modeling_data.py first.")
        return

    # 2. Train/Test Split (70/30, stratified on T)
    X_train, X_test, T_train, T_test, Y_train, Y_test = train_test_split(
        X, T, Y, test_size=0.3, random_state=42, stratify=T
    )
    
    # 3. Model Rationale
    print("\n--- Model Selection Rationale ---")
    print("Treatment vs Control Counts:")
    print(T_train.value_counts())
    print("\nX-Learner is preferred when treatment group is significantly smaller than control.")
    
    # 4. Fit S-Learner
    print("\nFitting S-Learner...")
    slearner = SLearner()
    slearner.fit(X_train, T_train, Y_train)
    cate_s = slearner.predict_cate(X_test)
    
    # 5. Fit T-Learner
    print("Fitting T-Learner...")
    tlearner = TLearner()
    tlearner.fit(X_train, T_train, Y_train)
    cate_t = tlearner.predict_cate(X_test)
    
    # 6. Fit X-Learner
    print("Fitting X-Learner (CausalML)...")
    try:
        xlearner = XLearnerWrapper()
        xlearner.fit(X_train, T_train, Y_train)
        cate_x = xlearner.predict_cate(X_test)
        
        # Save CATE predictions for ROI simulator
        os.makedirs('outputs', exist_ok=True)
        import joblib
        joblib.dump(cate_x, 'outputs/xlearner_cate.pkl')
        print("X-Learner CATE predictions saved to outputs/xlearner_cate.pkl")
    except ImportError:
        print("CausalML not installed. Skipping X-Learner.")
        cate_x = None
    
    # 7. Comprehensive Evaluation
    print("\n--- Model Evaluation (Test Set) ---")
    models_scores = {'S-Learner': cate_s, 'T-Learner': cate_t}
    if cate_x is not None:
        models_scores['X-Learner'] = cate_x
        
    # Plot Qini Curve
    plot_qini_curve(models_scores, Y_test, T_test)
    
    # Calculate results for table
    results = []
    for name, scores in models_scores.items():
        x, y, _ = compute_qini_curve(Y_test, T_test, scores)
        auuc = compute_auuc(x, y)
        results.append({
            'Model': name,
            'AUUC': auuc,
            'Mean CATE': np.mean(scores),
            '% Persuadable': np.mean(scores > 0)
        })
        
    # Print comparison table
    print_results_table(results)
    
    # 8. SHAP Feature Importance (X-Learner Stage 1 Treatment Model)
    if cate_x is not None:
        try:
            # CausalML BaseXLearner stores fitted outcome models in models_mu_t and models_mu_c
            # The key represents the treatment group ID (1)
            mu1_model = xlearner.xl.models_mu_t[1]
            run_shap_analysis(mu1_model, X_test)
            
            print("\n# Business Interpretation:")
            print("# The SHAP analysis identifies the key drivers for offer completion in the treatment group.")
            print("# Features with high positive SHAP values (e.g., higher income or longer membership) ")
            print("# suggest these customer segments are more likely to respond when exposed to the offer.")
        except Exception as e:
            print(f"Error during SHAP analysis: {e}")

    # 9. Customer Segmentation & Business Strategy
    print("\n--- Applying Customer Segmentation ---")
    best_cate = cate_x if cate_x is not None else (cate_t if cate_t is not None else cate_s)
    
    # Segment customers
    segmented_df = segment_customers(X_test, T_test, Y_test, best_cate)
    
    # Print summary and recommendation
    print_segment_summary(segmented_df)
    compute_budget_efficiency(segmented_df)
    
    # Plot distribution
    plot_segment_distribution(segmented_df)

    # 10. Plot CATE Distribution Comparison
    plt.figure(figsize=(12, 7))
    sns.histplot(cate_s, bins=30, kde=True, color='forestgreen', label='S-Learner', alpha=0.3)
    sns.histplot(cate_t, bins=30, kde=True, color='royalblue', label='T-Learner', alpha=0.3)
    if cate_x is not None:
        sns.histplot(cate_x, bins=30, kde=True, color='darkorange', label='X-Learner', alpha=0.4)
        
    plt.axvline(0, color='red', linestyle='--')
    plt.title('CATE Distribution Comparison: Meta-Learner Performance')
    plt.xlabel('Predicted Uplift (CATE)')
    plt.ylabel('Frequency')
    plt.legend()
    
    os.makedirs('outputs', exist_ok=True)
    plt.savefig('outputs/all_models_cate.png')
    print("\nCATE distribution comparison saved to outputs/all_models_cate.png")

if __name__ == "__main__":
    main()
