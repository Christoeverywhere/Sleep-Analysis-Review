import pandas as pd
import sys
print("STEP 1: Imports successful.")

from sleep_pipeline_v2 import SleepPipeline
print("STEP 2: Pipeline module imported.")

try:
    pipe = SleepPipeline.load('.')
    print("STEP 3: Pipeline model loaded successfully.")
except Exception as e:
    print(f"CRITICAL ERROR at STEP 3: {e}")
    sys.exit(1)

try:
    eeg = pd.read_csv('EEG SLEEP SAMPLE DATA 15 MINS DRY(CH1) + GEL(CH2).csv')['Channel1'].values
    eog = pd.read_csv('EOG SLEEP SAMPLE DATA 15MINS DRY(ch1)+GEL(CH2).csv')['Channel1'].values
    print(f"STEP 4: Data loaded. EEG shape: {eeg.shape}, EOG shape: {eog.shape}")
except Exception as e:
    print(f"CRITICAL ERROR at STEP 4: {e}")
    sys.exit(1)

print("STEP 5: Starting analysis (this might take a moment)...")
result = pipe.analyze_session(eeg, eog)
print("STEP 6: Analysis complete. Printing results:")

print("\n" + "="*50)
print("       SLEEP REPORT")
print("="*50)
print(f"  Quality Score    : {result['quality_score']}/100 ({result['quality_label']})")
