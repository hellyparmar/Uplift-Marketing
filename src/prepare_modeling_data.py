import os
import pandas as pd
from data_loader import load_data
from features import (
    parse_value_column, 
    build_customer_offer_matrix, 
    assign_treatment_control, 
    merge_with_demographics,
    build_feature_matrix,
    check_overlap
)

def main():
    print("--- Preparing Modeling Data for Uplift Modeling ---")
    
    # 1. Load Data
    print("Loading data...")
    dfs = load_data()
    if any(df.empty for df in dfs.values()):
        print("Required data missing. Please ensure JSON/CSV files exist in data/raw/")
        return
        
    portfolio = dfs['portfolio']
    profile = dfs['profile']
    transcript = dfs['transcript']
    
    # 2. Parse value column
    print("Parsing transcript 'value' column...")
    transcript = parse_value_column(transcript)
    
    # 3. Build customer-offer matrix
    print("Building customer-offer matrix...")
    customer_offer_matrix = build_customer_offer_matrix(transcript)
    
    # 4. Assign Treatment and Control
    print("Assigning Treatment (T) and Outcome (Y)...")
    uplift_df = assign_treatment_control(customer_offer_matrix)
    
    # 5. Merge with Demographics
    print("Merging with demographics and cleaning...")
    merged_df = merge_with_demographics(uplift_df, profile)
    
    # 6. Build Final Feature Matrix
    print("Building final feature matrix X...")
    X, T, Y = build_feature_matrix(merged_df, portfolio)
    
    # 7. Check Overlap (Positivity Assumption)
    print("Checking for propensity score overlap...")
    check_overlap(X, T)
    
    # 8. Print Statistics
    print("\n--- Final Dataset Summary ---")
    print(f"Feature Matrix X Shape: {X.shape}")
    print(f"Treatment T Shape:      {T.shape}")
    print(f"Outcome Y Shape:        {Y.shape}")
    
    treatment_counts = T.value_counts()
    print("\nGroup Counts:")
    print(f"Treatment (T=1): {treatment_counts.get(1, 0)}")
    print(f"Control (T=0):   {treatment_counts.get(0, 0)}")
    
    # Outcome rates
    temp_df = pd.DataFrame({'T': T, 'Y': Y})
    outcome_rates = temp_df.groupby('T')['Y'].mean()
    print("\nOutcome Rates (Y=1):")
    print(f"Treatment: {outcome_rates.get(1, 0):.2%}")
    print(f"Control:   {outcome_rates.get(0, 0):.2%}")
    
    # 9. Save final dataset
    output_dir = "data/processed"
    os.makedirs(output_dir, exist_ok=True)
    X.to_parquet(os.path.join(output_dir, "X.parquet"))
    T.to_frame(name='T').to_parquet(os.path.join(output_dir, "T.parquet"))
    Y.to_frame(name='Y').to_parquet(os.path.join(output_dir, "Y.parquet"))
    
    print(f"\nSaved X, T, Y to {output_dir}/")

if __name__ == "__main__":
    main()
