import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

def segment_customers(X_test, T_test, Y_test, cate_predictions, threshold=0.01):
    """
    Classify customers into the 4 classic uplift segments.
    Note: Real-world segmentation usually requires baseline probability mu0.
    Here we use CATE and a small threshold to define segments.
    """
    df = X_test.copy()
    df['T'] = T_test
    df['Y'] = Y_test
    df['cate'] = cate_predictions
    
    # Define segments based on CATE
    # Persuadables: CATE > threshold
    # Do Not Disturb: CATE < -threshold
    # The rest (Lost Causes / Sure Things) depend on the baseline probability.
    # Since we don't have mu0 here, we'll use actual Y for the test set interpretation
    # or just CATE for simplicity if mu0 isn't passed.
    
    def get_segment(row):
        if row['cate'] > threshold:
            return 'Persuadable'
        elif row['cate'] < -threshold:
            return 'Do Not Disturb'
        else:
            # For those with neutral CATE, we use Y to proxy Sure Thing vs Lost Cause
            # (In a real scenario, you'd use a predicted baseline prob)
            if row['Y'] == 1:
                return 'Sure Thing'
            else:
                return 'Lost Cause'
                
    df['segment'] = df.apply(get_segment, axis=1)
    return df

def plot_segment_distribution(segmented_df, output_dir='outputs'):
    """Plot segment sizes and demographic breakdowns."""
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Pie Chart of Segment Sizes
    plt.figure(figsize=(10, 7))
    segment_counts = segmented_df['segment'].value_counts()
    plt.pie(segment_counts, labels=segment_counts.index, autopct='%1.1f%%', 
            colors=sns.color_palette('pastel'), startangle=140)
    plt.title('Customer Segment Distribution (Uplift-based)')
    plt.axis('equal')
    plt.savefig(os.path.join(output_dir, 'customer_segments_pie.png'))
    plt.close()
    
    # 2. Bar Chart of Demographics per Segment
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Avg Income
    sns.barplot(data=segmented_df, x='segment', y='income', ax=axes[0], palette='viridis')
    axes[0].set_title('Average Income per Segment')
    axes[0].tick_params(axis='x', rotation=45)
    
    # Avg Age
    sns.barplot(data=segmented_df, x='segment', y='age', ax=axes[1], palette='magma')
    axes[1].set_title('Average Age per Segment')
    axes[1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'customer_segments_demographics.png'))
    plt.close()
    print(f"Segmentation plots saved to {output_dir}/")

def print_segment_summary(segmented_df):
    """Print segment summary table."""
    summary = segmented_df.groupby('segment').agg({
        'cate': ['count', 'mean'],
        'income': 'mean',
        'age': 'mean'
    }).reset_index()
    
    summary.columns = ['Segment', 'Count', 'Avg CATE', 'Avg Income', 'Avg Age']
    summary['Percentage'] = summary['Count'] / summary['Count'].sum()
    
    print("\n--- Customer Segmentation Summary ---")
    print(summary[['Segment', 'Count', 'Percentage', 'Avg CATE', 'Avg Income', 'Avg Age']].to_string(index=False))

def compute_budget_efficiency(segmented_df):
    """Compute and print business recommendations."""
    total_customers = len(segmented_df)
    persuadables = segmented_df[segmented_df['segment'] == 'Persuadable']
    targeted_size = len(persuadables)
    
    reduction_pct = (1 - targeted_size / total_customers) * 100
    
    # Total possible uplift is sum of CATE for all positive CATE customers
    total_uplift = segmented_df[segmented_df['cate'] > 0]['cate'].sum()
    targeted_uplift = persuadables['cate'].sum()
    
    uplift_capture_pct = (targeted_uplift / total_uplift) * 100 if total_uplift > 0 else 100
    
    print("\n--- Business Recommendation ---")
    recommendation = (
        f"Targeting only 'Persuadables' reduces campaign size by {reduction_pct:.1f}% "
        f"while capturing {uplift_capture_pct:.1f}% of total predicted uplift gain. "
        "This maximizes Budget Efficiency by avoiding 'Sure Things' (who buy anyway) "
        "and 'Do Not Disturb' (where marketing is counter-productive)."
    )
    print(recommendation)
    return recommendation

if __name__ == "__main__":
    print("Uplift Customer Segmentation Module")
