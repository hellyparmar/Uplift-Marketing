import subprocess
import sys
import os

def run_step(command, description):
    print(f"\n>>> {description}...")
    try:
        # Using sys.executable to ensure we use the same environment
        result = subprocess.run([sys.executable] + command.split(), check=True, capture_output=True, text=True)
        print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error during {description}:")
        print(e.stderr)
        return False

def main():
    print("=== Starbucks Uplift Modeling: Full Pipeline Execution ===\n")
    
    # Ensure raw data exists (instructional)
    if not os.path.exists('data/raw/transcript.json') and not os.path.exists('data/raw/transcript.parquet'):
        print("ALERT: Raw data not found in data/raw/. Please ensure Starbucks files are present.")
        print("Note: src/data_loader.py will try to download them.")

    steps = [
        ("src/data_loader.py", "Step 1: Loading and Cleaning Raw Data"),
        ("src/prepare_modeling_data.py", "Step 2: Engineering Features and Preparing Tensors"),
        ("src/models.py", "Step 3: Training Meta-Learners (S, T, X) & Evaluation"),
        ("src/roi_calculator.py", "Step 4: Running ROI Multi-Strategy Simulation")
    ]

    for script, desc in steps:
        if not run_step(script, desc):
            print(f"\nFAIL: Pipeline stopped at {script}")
            return

    print("\n=== Pipeline Execution Complete! ===")
    print("\nNext Steps for Verification:")
    print("1. Visuals: Check the 'outputs/' folder for Qini curves, SHAP plots, and ROI charts.")
    print("2. Reports: Open 'notebooks/02_Final_Report.ipynb' in Jupyter Lab for the full narrative.")
    print("3. Logs: Review the console output above for Mean CATE and AUUC scores.")

if __name__ == "__main__":
    main()
