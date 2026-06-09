"""
Sleep Wellness Detection Pipeline  v2.0
========================================
5-Stage classifier: Wake / N1 / N2 / N3 / REM

Trained on : Sleep-EDF (PhysioNet) — 3 subjects, 8,281 epochs
             EEG Fpz-Cz + EOG horizontal @ 100 Hz
Your device : EEG CH1 + EOG CH1 @ 500 Hz  (auto-resampled internally)

CV Accuracy : 94.9%  |  F1-macro : 81.6%

Usage (inference):
    from sleep_pipeline_v2 import SleepPipeline
    pipe = SleepPipeline.load('./model')
    result = pipe.analyze_session(eeg_array_500hz, eog_array_500hz)

Usage (retraining with more data):
    pipe = SleepPipeline()
    pipe.train_from_edf(psg_paths, hyp_paths)
    pipe.save('./model')
"""

import numpy as np
import pandas as pd
from scipy.signal import welch, resample_poly
from scipy.stats import kurtosis, skew
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
import joblib, json
from pathlib import Path
from collections import Counter

# ── Constants ──────────────────────────────────────────────────────────────────
FS_MODEL   = 100          # Hz — what the model was trained on (Sleep-EDF)
FS_DEVICE  = 500          # Hz — your hardware
EPOCH_SEC  = 30
EPOCH_SAMPLES_MODEL  = FS_MODEL  * EPOCH_SEC   # 3000
EPOCH_SAMPLES_DEVICE = FS_DEVICE * EPOCH_SEC   # 15000

STAGE_NAMES = {0: 'Wake', 1: 'N1', 2: 'N2', 3: 'N3', 4: 'REM'}
STAGE_IDS   = {v: k for k, v in STAGE_NAMES.items()}

STAGE_MAP_EDF = {
    'Sleep stage W': 0,
    'Sleep stage 1': 1,
    'Sleep stage 2': 2,
    'Sleep stage 3': 3,
    'Sleep stage 4': 3,   # R&K stage 4 = AASM N3
    'Sleep stage R': 4,
    'Sleep stage ?': -1,
    'Movement time': -1,
}

EEG_BANDS = {
    'delta': (0.5,  4),
    'theta': (4,    8),
    'alpha': (8,   13),
    'beta' : (13,  30),
    'gamma': (30,  45),
}


# ── Signal utilities ───────────────────────────────────────────────────────────
def downsample(signal: np.ndarray, from_fs: int, to_fs: int) -> np.ndarray:
    """Resample signal from from_fs → to_fs using polyphase filter."""
    if from_fs == to_fs:
        return signal
    from math import gcd
    g = gcd(from_fs, to_fs)
    return resample_poly(signal, to_fs // g, from_fs // g)


# ── Feature extraction ─────────────────────────────────────────────────────────
def _band_power(signal: np.ndarray, fs: int, band: tuple) -> float:
    freqs, psd = welch(signal, fs=fs, nperseg=min(256, len(signal)))
    idx = np.logical_and(freqs >= band[0], freqs <= band[1])
    return float(np.trapezoid(psd[idx], freqs[idx]))


def extract_features(epoch_eeg: np.ndarray, epoch_eog: np.ndarray, fs: int = FS_MODEL) -> dict:
    """
    Extract 25 features from one 30-second epoch.
    Input signals should be at fs Hz (default 100 Hz = model training rate).
    Your 500 Hz device signals are resampled automatically before calling this.
    """
    feats = {}
    total = _band_power(epoch_eeg, fs, (0.5, 45)) + 1e-10

    for name, rng in EEG_BANDS.items():
        bp = _band_power(epoch_eeg, fs, rng)
        feats[f'eeg_{name}_power'] = bp
        feats[f'eeg_{name}_rel']   = bp / total

    feats['eeg_delta_theta_ratio'] = feats['eeg_delta_power'] / (feats['eeg_theta_power'] + 1e-10)
    feats['eeg_alpha_theta_ratio'] = feats['eeg_alpha_power'] / (feats['eeg_theta_power'] + 1e-10)
    feats['eeg_slow_wave_ratio']   = (feats['eeg_delta_power'] + feats['eeg_theta_power']) / total

    feats['eeg_mean']     = float(np.mean(epoch_eeg))
    feats['eeg_std']      = float(np.std(epoch_eeg))
    feats['eeg_kurtosis'] = float(kurtosis(epoch_eeg))
    feats['eeg_skew']     = float(skew(epoch_eeg))
    feats['eeg_rms']      = float(np.sqrt(np.mean(epoch_eeg ** 2)))

    feats['eog_mean']    = float(np.mean(epoch_eog))
    feats['eog_std']     = float(np.std(epoch_eog))
    feats['eog_max_abs'] = float(np.max(np.abs(epoch_eog)))
    feats['eog_rms']     = float(np.sqrt(np.mean(epoch_eog ** 2)))

    eog_diff = np.abs(np.diff(epoch_eog))
    slow  = float(np.sum(eog_diff < np.percentile(eog_diff, 75)))
    rapid = float(np.sum(eog_diff > np.percentile(eog_diff, 90)))
    feats['eog_slow_movements']  = slow
    feats['eog_rapid_movements'] = rapid
    feats['eog_movement_ratio']  = rapid / (slow + 1e-10)

    return feats


def signals_to_features(
    eeg: np.ndarray,
    eog: np.ndarray,
    input_fs: int = FS_DEVICE,
) -> pd.DataFrame:
    """
    Resample device signals to 100 Hz, slice into 30-sec epochs, extract features.
    input_fs: sampling rate of the incoming signals (default 500 for your device).
    """
    if input_fs != FS_MODEL:
        eeg = downsample(eeg, input_fs, FS_MODEL)
        eog = downsample(eog, input_fs, FS_MODEL)

    min_len  = min(len(eeg), len(eog))
    n_epochs = min_len // EPOCH_SAMPLES_MODEL
    rows = []
    for i in range(n_epochs):
        s, e = i * EPOCH_SAMPLES_MODEL, (i + 1) * EPOCH_SAMPLES_MODEL
        rows.append(extract_features(eeg[s:e], eog[s:e], FS_MODEL))
    return pd.DataFrame(rows)


# ── Quality scoring ────────────────────────────────────────────────────────────
def _quality_score(stage_counts: dict, total_epochs: int) -> tuple:
    """
    Compute 0–100 sleep quality score based on stage percentages.
    Weights based on clinical sleep quality research.
    """
    if total_epochs == 0:
        return 0.0, 'Poor'

    wake_pct  = stage_counts.get(0, 0) / total_epochs
    n1_pct    = stage_counts.get(1, 0) / total_epochs
    n2_pct    = stage_counts.get(2, 0) / total_epochs
    n3_pct    = stage_counts.get(3, 0) / total_epochs
    rem_pct   = stage_counts.get(4, 0) / total_epochs
    sleep_pct = 1 - wake_pct

    # Ideal targets: N2 ~50%, N3 ~20%, REM ~20-25%, N1 <5%
    n3_score  = min(n3_pct  / 0.20, 1.0) * 25   # up to 25 pts
    rem_score = min(rem_pct / 0.20, 1.0) * 25   # up to 25 pts
    n2_score  = min(n2_pct  / 0.50, 1.0) * 20   # up to 20 pts
    eff_score = min(sleep_pct / 0.85, 1.0) * 20 # up to 20 pts (sleep efficiency)
    frag_penalty = min(n1_pct / 0.10, 1.0) * 10 # penalty for excess N1

    score = n3_score + rem_score + n2_score + eff_score - frag_penalty
    score = max(0.0, min(100.0, score))
    label = 'Excellent' if score >= 80 else 'Good' if score >= 60 else 'Fair' if score >= 40 else 'Poor'
    return round(score, 1), label


def _recommendations(stage_counts: dict, total_epochs: int, sleep_onset_epoch: int) -> list:
    recs = []
    if total_epochs == 0:
        return ['No sleep detected in this session.']

    wake_pct  = stage_counts.get(0, 0) / total_epochs
    n3_pct    = stage_counts.get(3, 0) / total_epochs
    rem_pct   = stage_counts.get(4, 0) / total_epochs
    sleep_pct = 1 - wake_pct
    onset_min = sleep_onset_epoch * EPOCH_SEC / 60

    if sleep_pct < 0.70:
        recs.append(f"Sleep efficiency is low ({sleep_pct*100:.0f}%). Aim for >85%. Avoid screens 1hr before bed.")
    if n3_pct < 0.10:
        recs.append("Deep sleep (N3) is below 10%. Exercise during the day and keep a cool bedroom to increase deep sleep.")
    elif n3_pct > 0.25:
        recs.append(f"Deep sleep (N3) is excellent at {n3_pct*100:.0f}% — great physical recovery.")
    if rem_pct < 0.15:
        recs.append("REM sleep is below 15%. Alcohol, sleep deprivation, or stress can suppress REM. Reduce evening alcohol.")
    elif rem_pct >= 0.20:
        recs.append(f"REM sleep is healthy at {rem_pct*100:.0f}% — good for memory and emotional processing.")
    if onset_min > 30:
        recs.append(f"Sleep onset took {onset_min:.0f} mins (>30 min may indicate insomnia). Try a consistent bedtime.")
    elif onset_min <= 15:
        recs.append(f"Sleep onset was fast ({onset_min:.0f} mins) — good.")
    if wake_pct > 0.15:
        recs.append(f"Frequent waking detected ({wake_pct*100:.0f}% of session). Check for sleep apnea or environmental disruptions.")
    if not recs:
        recs.append("Sleep architecture looks healthy. Maintain your current sleep schedule.")
    return recs

# ── Main Pipeline Class ────
class SleepPipeline:
    def __init__(self):
        self.model = Pipeline([
            ('scaler', StandardScaler()),
            ('rf', RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42))
        ])
        
    @classmethod
    def load(cls, path_dir):
        """Loads the pre-trained pipeline and configuration."""
        instance = cls()
        path = Path(path_dir)
        instance.model = joblib.load(path / 'sleep5_model.pkl')
        return instance

    def analyze_session(self, eeg: np.ndarray, eog: np.ndarray, input_fs: int = FS_DEVICE) -> dict:
        """Processes continuous EEG/EOG signals and predicts sleep stages."""
        # 1. Transform raw signals to feature matrix
        df_feats = signals_to_features(eeg, eog, input_fs=input_fs)
        if df_feats.empty:
            return {
                'quality_score': 0.0, 'quality_label': 'Poor', 'total_mins': 0.0,
                'sleep_mins': 0.0, 'sleep_efficiency': 0.0, 'sleep_onset_mins': 0.0,
                'stage_summary': {}, 'recommendations': ['No data to analyze.']
            }
            
        # 2. Predict stages
        preds = self.model.predict(df_feats)
        
        # 3. Calculate metrics
        total_epochs = len(preds)
        counts = Counter(preds)
        
        total_mins = total_epochs * EPOCH_SEC / 60
        wake_mins = counts.get(0, 0) * EPOCH_SEC / 60
        sleep_mins = total_mins - wake_mins
        efficiency = round((sleep_mins / total_mins) * 100, 1) if total_mins > 0 else 0.0
        
        # Find sleep onset (first non-wake epoch)
        sleep_onset_epoch = 0
        for idx, p in enumerate(preds):
            if p != 0:
                sleep_onset_epoch = idx
                break
        sleep_onset_mins = sleep_onset_epoch * EPOCH_SEC / 60
        
        # Format structures
        stage_summary = {STAGE_NAMES[i]: counts.get(i, 0) * EPOCH_SEC / 60 for i in range(5)}
        q_score, q_label = _quality_score(counts, total_epochs)
        recs = _recommendations(counts, total_epochs, sleep_onset_epoch)
        
        return {
            'quality_score': q_score,
            'quality_label': q_label,
            'total_mins': total_mins,
            'sleep_mins': sleep_mins,
            'sleep_efficiency': efficiency,
            'sleep_onset_mins': sleep_onset_mins,
            'stage_summary': stage_summary,
            'recommendations': recs
        }
