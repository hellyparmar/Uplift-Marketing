import pandas as pd
import numpy as np
import os

def parse_value_column(transcript_df):
    """
    Parse the 'value' column (dicts) into separate columns: offer_id, amount, reward.
    """
    # Extract keys from the dict column
    keys = transcript_df['value'].apply(lambda x: list(x.keys())[0]).unique()
    
    # Create new columns
    df = transcript_df.copy()
    df['offer_id'] = df['value'].apply(lambda x: x.get('offer_id', x.get('offer id')))
    df['amount'] = df['value'].apply(lambda x: x.get('amount', 0))
    df['reward'] = df['value'].apply(lambda x: x.get('reward', 0))
    
    return df

def build_customer_offer_matrix(transcript_df):
    """
    For each (customer, offer) pair, track: received=1, viewed=1, completed=1.
    """
    # Filter for offer-related events
    offer_events = ['offer received', 'offer viewed', 'offer completed']
    df_offers = transcript_df[transcript_df['event'].isin(offer_events)].copy()
    
    # Pivot to get events for each person-offer pair
    # We use 'max' to mark 1 if the event occurred at least once
    matrix = df_offers.pivot_table(
        index=['person', 'offer_id'],
        columns='event',
        values='time', # placeholder value to indicate presence
        aggfunc='count',
        fill_value=0
    ).reset_index()
    
    # Rename columns and ensure correct columns exist
    cols_map = {
        'offer received': 'received',
        'offer viewed': 'viewed',
        'offer completed': 'completed'
    }
    matrix = matrix.rename(columns=cols_map)
    
    # Ensure all target columns exist even if some events are missing in the sample
    for col in cols_map.values():
        if col not in matrix.columns:
            matrix[col] = 0
            
    # Convert to binary (1 if >0 else 0)
    for col in cols_map.values():
        matrix[col] = (matrix[col] > 0).astype(int)
        
    return matrix

def assign_treatment_control(customer_offer_df):
    """
    Treatment group (T=1): received=1 AND viewed=1
    Control group (T=0): received=1 AND viewed=0 (not exposed)
    Outcome (Y=1): completed=1
    Note: Informational offers don't have 'completed' events, but we follow the prompt's logic.
    """
    df = customer_offer_df[customer_offer_df['received'] == 1].copy()
    
    df['T'] = df['viewed']
    df['Y'] = df['completed']
    
    return df[['person', 'offer_id', 'T', 'Y']]

def merge_with_demographics(uplift_df, profile_df):
    """
    Merge uplift data with cleaned demographics.
    """
    # Clean profile data
    profile = profile_df.copy()
    
    # Clean age: replace 118 with NaN, then median impute
    profile['age'] = profile['age'].replace(118, np.nan)
    profile['age'] = profile['age'].fillna(profile['age'].median())
    
    # Drop rows with null income
    profile = profile.dropna(subset=['income'])
    
    # Encode gender as dummy variables (drop first)
    gender_dummies = pd.get_dummies(profile['gender'], prefix='gender', drop_first=True)
    profile = pd.concat([profile, gender_dummies], axis=1)
    
    # Parse became_member_on to extract membership_days
    # The format is YYYYMMDD
    profile['became_member_on'] = pd.to_datetime(profile['became_member_on'], format='%Y%m%d')
    days_since_latest = (profile['became_member_on'].max() - profile['became_member_on']).dt.days
    profile['membership_days'] = days_since_latest
    
    # Merge
    final_df = uplift_df.merge(profile, left_on='person', right_on='id', how='left')
    
    # Drop intermediate columns
    final_df = final_df.drop(columns=['id', 'became_member_on', 'gender'])
    
    # Final cleanup of any missing values after join
    final_df = final_df.dropna()
    
    return final_df

def build_feature_matrix(merged_df, offer_portfolio_df):
    """
    Combines customer and offer features into a final matrix X.
    """
    # 1. Prepare offer features
    portfolio = offer_portfolio_df.copy()
    
    # One-hot encode offer_type
    offer_type_dummies = pd.get_dummies(portfolio['offer_type'], prefix='type')
    portfolio = pd.concat([portfolio, offer_type_dummies], axis=1)
    
    # Binary columns for channels
    for ch in ['email', 'mobile', 'social', 'web']:
        portfolio[f'ch_{ch}'] = portfolio['channels'].apply(lambda x: 1 if ch in x else 0)
    
    # Drop original columns
    portfolio = portfolio.drop(columns=['offer_type', 'channels'])
    
    # 2. Merge with customer data
    final_df = merged_df.merge(portfolio, left_on='offer_id', right_on='id', how='left')
    
    # 3. Extract T and Y
    T = final_df['T']
    Y = final_df['Y']
    
    # 4. Construct X
    # Drop target, identifiers and intermediate join keys
    cols_to_drop = ['person', 'offer_id', 'T', 'Y', 'id']
    X = final_df.drop(columns=cols_to_drop)
    
    # Print columns
    print("\nFeature Matrix X Columns:")
    print(X.columns.tolist())
    
    return X, T, Y

def check_overlap(X, T):
    """
    Trains a propensity model and checks for overlap (positivity assumption).
    """
    from sklearn.linear_model import LogisticRegression
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    # 1. Train Propensity Model
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X, T)
    
    # 2. Predict probabilities
    propensity_scores = model.predict_proba(X)[:, 1]
    
    # 3. Plot Distributions
    plt.figure(figsize=(10, 6))
    sns.histplot(propensity_scores[T == 1], color='blue', label='Treatment (Exposed)', kde=True, alpha=0.5)
    sns.histplot(propensity_scores[T == 0], color='red', label='Control (Not Exposed)', kde=True, alpha=0.5)
    plt.axvline(0.05, color='black', linestyle='--')
    plt.axvline(0.95, color='black', linestyle='--')
    plt.title('Propensity Score Overlap Check')
    plt.xlabel('Propensity Score (P(T=1 | X))')
    plt.ylabel('Density')
    plt.legend()
    
    os.makedirs('outputs', exist_ok=True)
    plt.savefig('outputs/overlap_check.png')
    print("\nOverlap plot saved to outputs/overlap_check.png")
    
    # 4. Violation Checks
    min_score = propensity_scores.min()
    max_score = propensity_scores.max()
    
    print(f"Propensity Score Range: [{min_score:.4f}, {max_score:.4f}]")
    
    if min_score < 0.05 or max_score > 0.95:
        print("WARNING: Positivity violation detected! Some scores are outside [0.05, 0.95].")
        print("Causal inference estimates in these regions may be unreliable.")
    else:
        print("SUCCESS: Strong overlap detected. Positivity assumption holds.")

if __name__ == "__main__":
    # This block is for documentation/explanation when running the script directly
    print("Uplift Feature Engineering Module")
    print("Key Logic:")
    print("- Exposure-based Treatment: T=1 if viewed, T=0 if received but not viewed.")
    print("- Outcome: Y=1 if offer completed.")
    print("- Demographics: Age imputation, gender dummy encoding, membership tenure extraction.")
