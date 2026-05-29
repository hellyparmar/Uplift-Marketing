import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import shap

def compute_qini_curve(y_true, treatment, uplift_scores, n_buckets=100):
    """
    Manually compute the Qini Curve.
    qini(k) = (Y1_k / N1_k - Y0_k / N0_k) * N_k
    """
    # Create DataFrame and sort by uplift score descending
    df = pd.DataFrame({
        'y': y_true,
        't': treatment,
        'score': uplift_scores
    }).sort_values('score', ascending=False).reset_index(drop=True)
    
    n_samples = len(df)
    
    # Calculate cumulative metrics
    # Note: We use cumulative sum to get values for top-k
    df['y1'] = (df['y'] * df['t']).cumsum()
    df['n1'] = df['t'].cumsum()
    df['y0'] = (df['y'] * (1 - df['t'])).cumsum()
    df['n0'] = (1 - df['t']).cumsum()
    
    # Thresholds (deciles or more buckets)
    indices = np.linspace(0, n_samples - 1, n_buckets, dtype=int)
    
    qini_values = []
    fraction_targeted = []
    
    for i in indices:
        row = df.iloc[i]
        n1_k = row['n1']
        n0_k = row['n0']
        y1_k = row['y1']
        y0_k = row['y0']
        n_k = i + 1
        
        # Calculate uplift at threshold k
        # Handle cases where n1 or n0 are zero to avoid division by zero
        term1 = y1_k / n1_k if n1_k > 0 else 0
        term2 = y0_k / n0_k if n0_k > 0 else 0
        
        qini = (term1 - term2) * n_k
        
        qini_values.append(qini)
        fraction_targeted.append(n_k / n_samples)
        
    # Start from (0,0)
    fraction_targeted = [0] + fraction_targeted
    qini_values = [0] + qini_values
    
    # Random baseline: linear line from 0 to total incremental gain
    total_ate = (df['y1'].iloc[-1] / df['n1'].iloc[-1] - df['y0'].iloc[-1] / df['n0'].iloc[-1])
    random_baseline = [total_ate * n_samples * f for f in fraction_targeted]
    
    return np.array(fraction_targeted), np.array(qini_values), np.array(random_baseline)

def compute_auuc(fraction_targeted, qini_values):
    """Area Under Uplift Curve using trapezoidal rule."""
    if hasattr(np, 'trapezoid'):
        return np.trapezoid(qini_values, fraction_targeted)
    return np.trapz(qini_values, fraction_targeted)

def plot_qini_curve(models_dict, y_true, treatment, title="Qini Curve Comparison"):
    """
    Plot all models + random baseline on one chart.
    models_dict = {"Model Name": scores_array}
    """
    plt.figure(figsize=(10, 7))
    
    random_line = None
    
    for name, scores in models_dict.items():
        x, y, rb = compute_qini_curve(y_true, treatment, scores)
        auuc = compute_auuc(x, y)
        plt.plot(x, y, label=f"{name} (AUUC={auuc:.2f})")
        random_line = rb # Baseline is the same for all
        
    if random_line is not None:
        plt.plot(x, random_line, color='grey', linestyle='--', label='Random Baseline')
        
    plt.title(title)
    plt.xlabel('Fraction of Population Targeted')
    plt.ylabel('Cumulative Incremental Gains (Qini)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    os.makedirs('outputs', exist_ok=True)
    plt.savefig('outputs/qini_curve.png')
    print("Qini Curve plot saved to outputs/qini_curve.png")

def print_results_table(results_list):
    """
    Print a formatted results table.
    results_list: list of dicts with keys ['Model', 'AUUC', 'Mean CATE', '% Persuadable']
    """
    print("\n--- Uplift Model Performance Comparison ---")
    print(f"{'Model':<15} | {'AUUC':<10} | {'Mean CATE':<12} | {'% Persuadable':<15}")
    print("-" * 60)
    for res in results_list:
        print(f"{res['Model']:<15} | {res['AUUC']:<10.4f} | {res['Mean CATE']:<12.6f} | {res['% Persuadable']:<15.2%}")

def run_shap_analysis(model, X_test, output_dir='outputs'):
    """
    Perform SHAP analysis for a given model.
    """
    print(f"\n--- Running SHAP Analysis (Target: {type(model).__name__}) ---")
    
    # 1. Compute SHAP values
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    
    # Handle both binary classification (returns list of 2 arrays) and regression/other
    if isinstance(shap_values, list) and len(shap_values) == 2:
        # For classifiers, we take shap values for the positive class (often index 1)
        shap_values_to_plot = shap_values[1]
    else:
        shap_values_to_plot = shap_values
        
    # 2. Create Plots
    # Summary Bar
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values_to_plot, X_test, plot_type="bar", show=False)
    plt.title("SHAP Feature Importance (Absolute Mean)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "shap_summary_bar.png"))
    plt.close()
    
    # Beeswarm
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values_to_plot, X_test, show=False)
    plt.title("SHAP Beeswarm Plot (Feature Impact Direction)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "shap_beeswarm.png"))
    plt.close()
    
    # Dependence plots for top 2 features (inferred from mean SHAP)
    mean_abs_shap = np.abs(shap_values_to_plot).mean(axis=0)
    top_indices = np.argsort(mean_abs_shap)[::-1][:2]
    top_features = X_test.columns[top_indices]
    
    for feat in top_features:
        plt.figure(figsize=(10, 6))
        shap.dependence_plot(feat, shap_values_to_plot, X_test, show=False)
        plt.title(f"SHAP Dependence Plot: {feat}")
        plt.tight_layout()
        filename = f"shap_dependence_{feat.lower().replace(' ', '_')}.png"
        plt.savefig(os.path.join(output_dir, filename))
        plt.close()
        print(f"Saved dependence plot for {feat}")

    # 3. Print Top 5 Features
    top_5_indices = np.argsort(mean_abs_shap)[::-1][:5]
    print("\nTop 5 Most Important Features (mean |SHAP|):")
    for idx in top_5_indices:
        print(f"- {X_test.columns[idx]:<20}: {mean_abs_shap[idx]:.4f}")
        
    print("\nSHAP plots saved to outputs/")

if __name__ == "__main__":
    print("Uplift Evaluation Module: Qini Curve, AUUC, and SHAP")
