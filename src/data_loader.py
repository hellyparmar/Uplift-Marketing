import os
import zipfile
import subprocess
import pandas as pd
import numpy as np

def download_data():
    """Download the Starbucks Rewards dataset from Kaggle."""
    dataset_id = "janiobachmann/starbucks-rewards-program-dataset"
    raw_dir = "data/raw"
    os.makedirs(raw_dir, exist_ok=True)
    
    zip_path = os.path.join("data", "starbucks-rewards-program-dataset.zip")
    
    if not any(f.endswith('.csv') or f.endswith('.json') for f in os.listdir(raw_dir)):
        print(f"Attempting to download dataset {dataset_id} from Kaggle...")
        try:
            subprocess.run(["kaggle", "datasets", "download", "-d", dataset_id, "-p", "data"], check=True)
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(raw_dir)
            os.remove(zip_path)
            print("Kaggle download and extraction complete.")
        except Exception as e:
            print(f"Kaggle download failed: {e}")
            print("Attempting fallback download from GitHub...")
            
            github_base = "https://raw.githubusercontent.com/reachanihere/Starbucks-Capstone/master/data/"
            files = ["portfolio.json", "profile.json", "transcript.json"]
            
            import requests
            try:
                for file in files:
                    url = github_base + file
                    print(f"Downloading {file} from {url}...")
                    response = requests.get(url)
                    response.raise_for_status()
                    with open(os.path.join(raw_dir, file), 'wb') as f:
                        f.write(response.content)
                print("GitHub fallback download complete.")
            except Exception as ge:
                print(f"Error downloading from GitHub: {ge}")
                print("Please manually place the files in data/raw/")

def load_data():
    """Load portfolio, profile, and transcript dataframes."""
    raw_dir = "data/raw"
    
    # Try loading CSV first, then JSON
    files = {
        'portfolio': ['portfolio.csv', 'portfolio.json'],
        'profile': ['profile.csv', 'profile.json'],
        'transcript': ['transcript.csv', 'transcript.json']
    }
    
    dfs = {}
    for name, options in files.items():
        loaded = False
        for opt in options:
            path = os.path.join(raw_dir, opt)
            if os.path.exists(path):
                if opt.endswith('.csv'):
                    dfs[name] = pd.read_csv(path)
                else:
                    dfs[name] = pd.read_json(path, lines=True)
                loaded = True
                break
        if not loaded:
            print(f"Warning: {name} file not found in {raw_dir}")
            dfs[name] = pd.DataFrame()
            
    return dfs

def print_summaries(dfs):
    """Print shape, dtypes, and head for each dataframe."""
    for name, df in dfs.items():
        if not df.empty:
            print(f"\n--- {name.upper()} ---")
            print(f"Shape: {df.shape}")
            print("\nDtypes:")
            print(df.dtypes)
            print("\nFirst 5 rows:")
            print(df.head())

def print_data_dictionary():
    """Print data dictionary summary."""
    print("\n--- DATA DICTIONARY ---")
    print("portfolio: offer metadata")
    print("  - id (string): offer id")
    print("  - offer_type (string): type of offer ie BOGO, discount, informational")
    print("  - difficulty (int): minimum required spend to complete an offer")
    print("  - reward (int): reward given for completing an offer")
    print("  - duration (int): time for offer to be open, in days")
    print("  - channels (list of strings)")
    print("\nprofile: customer demographics")
    print("  - age (int): age of the customer")
    print("  - became_member_on (int): date when customer created an app account")
    print("  - gender (str): gender of the customer (note: some are missing)")
    print("  - id (str): customer id")
    print("  - income (float): customer's reported income")
    print("\ntranscript: event log")
    print("  - person (str): customer id")
    print("  - event (str): record description (ie transaction, offer received, offer viewed, etc.)")
    print("  - value (dict): either an offer id or transaction amount depending on the record")
    print("  - time (int): time in hours since start of test")

def save_to_parquet(dfs):
    """Save dataframes as parquet files."""
    raw_dir = "data/raw"
    os.makedirs(raw_dir, exist_ok=True)
    for name, df in dfs.items():
        if not df.empty:
            path = os.path.join(raw_dir, f"{name}.parquet")
            df.to_parquet(path)
            print(f"Saved {name} to {path}")

if __name__ == "__main__":
    download_data()
    dfs = load_data()
    if all(not df.empty for df in dfs.values()):
        print_summaries(dfs)
        print_data_dictionary()
        save_to_parquet(dfs)
    else:
        print("Required data missing. Skipping summaries and parquet saving.")
