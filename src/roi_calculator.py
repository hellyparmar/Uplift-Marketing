import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib

# Configurable Parameters
TOTAL_CUSTOMERS = 10000
CAMPAIGN_COST_PER_CUSTOMER = 5  # USD (e.g., SMS + discount cost)
REVENUE_PER_CONVERSION = 25  # USD
BUDGET_CONSTRAINT = 0.30  # target only top 30% by CATE

def run_roi_simulation(cate_scores, output_dir='outputs'):
    """
    Simulates ROI for uplift targeting vs random targeting.
    """
    # Scaling factor if test set is not 10k
    n_samples = len(cate_scores)
    scale = TOTAL_CUSTOMERS / n_samples
    
    targeted_count = int(TOTAL_CUSTOMERS * BUDGET_CONSTRAINT)
    
    # 1. Random Targeting Baseline
    # Expected incremental conversions = ATE * targeted_size
    avg_cate = np.mean(cate_scores)
    random_incremental_conversions = avg_cate * targeted_count
    
    # 2. Uplift Targeting
    # Sort CATE scores and take top 30%
    sorted_cate = np.sort(cate_scores)[::-1]
    top_n_idx = int(n_samples * BUDGET_CONSTRAINT)
    uplift_incremental_conversions = np.sum(sorted_cate[:top_n_idx]) * scale
    
    # 3. Financial Calculations
    def calculate_metrics(inc_conv, targeted_n):
        revenue = inc_conv * REVENUE_PER_CONVERSION
        cost = targeted_n * CAMPAIGN_COST_PER_CUSTOMER
        net_profit = revenue - cost
        roi = (net_profit / cost) * 100 if cost > 0 else 0
        return inc_conv, revenue, cost, net_profit, roi

    rand_conv, rand_rev, rand_cost, rand_prof, rand_roi = calculate_metrics(random_incremental_conversions, targeted_count)
    up_conv, up_rev, up_cost, up_prof, up_roi = calculate_metrics(uplift_incremental_conversions, targeted_count)
    
    # 4. Print Comparison Table
    print("\n" + "="*80)
    print(f"{'Strategy':<20} | {'Targeted':<10} | {'Inc. Conv.':<12} | {'Revenue':<10} | {'Cost':<8} | {'Net ROI':<8}")
    print("-" * 80)
    print(f"{'Random 30%':<20} | {targeted_count:<10,} | {rand_conv:<12.1f} | ${rand_rev:<9,.0f} | ${rand_cost:<7,.0f} | {rand_roi:.1f}%")
    print(f"{'Uplift Top 30%':<20} | {targeted_count:<10,} | {up_conv:<12.1f} | ${up_rev:<9,.0f} | ${up_cost:<7,.0f} | {up_roi:.1f}%")
    print("-" * 80)
    print(f"{'Incremental Gain':<20} | {'':<10} | {up_conv - rand_conv:<+12.1f} | ${up_rev - rand_rev:<+9,.0f} | {'':<8} | {up_roi - rand_roi:+.1f}%")
    print("="*80)
    
    # 5. Plot Comparison
    plt.figure(figsize=(10, 6))
    strategies = ['Random 30%', 'Uplift Top 30%']
    profits = [rand_prof, up_prof]
    
    colors = ['#A5A5A5', '#00704A'] # Grey and Starbucks Green
    sns.barplot(x=strategies, y=profits, palette=colors)
    
    plt.title(f'Net Incremental Profit Comparison (Budget: {BUDGET_CONSTRAINT*100:.0f}% Coverage)')
    plt.ylabel('Net Incremental Profit (USD)')
    plt.grid(axis='y', alpha=0.3)
    
    # Add labels on top of bars
    for i, p in enumerate(profits):
        plt.text(i, p + (max(profits)*0.01), f'${p:,.0f}', ha='center', fontweight='bold')

    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, 'roi_comparison.png'))
    print(f"\nROI comparison plot saved to {output_dir}/roi_comparison.png")
    
    # Business Recommendation
    gain_conv = up_conv - rand_conv
    gain_pct = (gain_conv / rand_conv * 100) if rand_conv > 0 else 0
    print(f"\nBUSINESS RECOMMENDATION:")
    print(f"By switching to Uplift Targeting, the campaign is projected to generate {gain_conv:.1f} more incremental conversions ")
    print(f"({gain_pct:.1f}% increase) for the same budget, resulting in an additional ${up_rev - rand_rev:,.0f} in incremental revenue.")

if __name__ == "__main__":
    import sys
    pkl_path = 'outputs/xlearner_cate.pkl'
    
    if not os.path.exists(pkl_path):
        print(f"Error: {pkl_path} not found. Please run src/models.py first to generate CATE predictions.")
        sys.exit(1)
        
    try:
        cate_scores = joblib.load(pkl_path)
        run_roi_simulation(cate_scores)
    except Exception as e:
        print(f"Error loading or processing CATE scores: {e}")
