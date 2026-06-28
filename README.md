# Sleep Wellness Detection Pipeline & Headset Software v2.0

This repository contains the software companion and analytical processing pipeline for the **Sleep Wellness Headset**—a wearable physiological monitoring device. 

The software ingests raw multi-channel data recorded by the headset's sensors (EEG and EOG), performs real-time sampling rate alignment, filters noise, extracts clinical-grade features, and runs a pre-trained Random Forest classifier to stage sleep. It generates comprehensive diagnostic reports including sleep efficiency, sleep onset latency (SOL), deep sleep duration, and clinical sleep hygiene recommendations.

---

## Table of Contents
1. [Overview & Headset Integration](#1-overview--headset-integration)
2. [System Architecture](#2-system-architecture)
3. [File Directory Structure](#3-file-directory-structure)
4. [Installation & Setup](#4-installation--setup)
5. [Usage Guide](#5-usage-guide)
6. [Feature Extraction Details](#6-feature-extraction-details)
7. [Sleep Quality Scoring & Diagnostics](#7-sleep-quality-scoring--diagnostics)
8. [Machine Learning Model & Performance](#8-machine-learning-model--performance)
9. [Sample Datasets](#9-sample-datasets)
10. [Generated PDF Report Design](#10-generated-pdf-report-design)

---

## 1. Overview & Headset Integration

This software is designed specifically to interface with the raw output files from the **Sleep Wellness Headset**:
- **Hardware Sensor Config:** The headset registers two physiological channels:
  - **EEG (Channel 1):** Placed to record prefrontal brain activity, optimized for detecting delta (slow-wave sleep) and alpha/theta rhythms.
  - **EOG (Channel 1):** Horizontal electrooculogram to detect rapid eye movements (characterizing REM sleep) and slow rolling eye movements.
- **Electrode Compatibility:** Tested on both **dry electrodes** (convenient, daily home monitoring) and **gel electrodes** (high-conductivity clinical validation studies). Both sample datasets are included in the repository.
- **5-Stage Sleep Classification:** Staging mapped to American Academy of Sleep Medicine (AASM) standards: **Wake**, **N1** (Light transition sleep), **N2** (Intermediate sleep), **N3** (Deep slow-wave sleep), and **REM** (Rapid Eye Movement).
- **Automated Resampling Engine:** While the clinical machine learning model is trained on **100 Hz** Sleep-EDF data, the hardware headset samples at **500 Hz** to capture fine-grained signal variations. The software's integrated polyphase filter downsamples the raw data stream automatically.
- **High-Fidelity Feature Extraction:** Computes a comprehensive 25-feature vector per 30-second epoch, capturing spectral power densities, power ratios, statistical moments, and rapid/slow EOG activity.
- **Diagnostic Reports & PDF Engine:** Translates raw microvolt readings into a visual, color-coded PDF sleep quality report.

---

## 2. System Architecture

The following diagram illustrates the flow of data from the wearable hardware headset through the software processing pipeline:

```mermaid
flowchart TD
    subgraph HW["Wearable Headset Hardware"]
        A["EEG Electrodes (CH1 @ 500 Hz)"]
        B["EOG Electrodes (CH1 @ 500 Hz)"]
    end

    subgraph SW["Software Pipeline Engine"]
        C["Polyphase Downsampler (500 Hz -> 100 Hz)"]
        D["Polyphase Downsampler (500 Hz -> 100 Hz)"]
        E["30s Epoch Slicing (3,000 samples/epoch)"]
        F["Feature Extraction Engine (25 Features/Epoch)"]
        G["StandardScaler Normalization"]
        H["Random Forest Classifier (100 Trees)"]
        I["Sleep Stage Predictions (Wake/N1/N2/N3/REM)"]
        J["Sleep Quality Scoring & Clinical Heuristics"]
        K["Console Text Report Output"]
        L["ReportLab PDF Generator"]
    end

    A --> C
    B --> D
    C --> E
    D --> E
    E --> F
    F --> G
    G --> H
    H --> I
    I --> J
    I --> K
    J --> L
    K --> L
    L --> M["Publication-Quality PDF Report in outputs/"]
```

---

## 3. File Directory Structure

The repository contains the following files and directories:

*   **[sleep_pipeline_v2.py](file:///d:/sleepapp/sleep_pipeline_v2.py)**: The core library containing signal processing utilities, the feature extraction engine, the sleep quality metric calculator, and the `SleepPipeline` class.
*   **[test_demo.py](file:///d:/sleepapp/test_demo.py)**: A CLI entry point to run inference on default or custom CSV data, output console summaries, and compile the styled PDF reports.
*   **`sleep5_model.pkl`**: Pre-trained scikit-learn pipeline (containing the scaling step and the Random Forest classifier).
*   **[pipeline_config.json](file:///d:/sleepapp/pipeline_config.json)**: Global pipeline configuration detailing feature names, sample rates, epoch length, and stage name mappings.
*   **`outputs/`**: Target directory where generated PDF reports are stored.
*   **Sample Data Files:**
    *   `EEG SLEEP SAMPLE DATA 15 MINS DRY(CH1) + GEL(CH2).csv`: Full 15-minute EEG recording sample.
    *   `EOG SLEEP SAMPLE DATA 15MINS DRY(ch1)+GEL(CH2).csv`: Full 15-minute EOG recording sample.
    *   `EEG TEST RESULTS 6 MINS GEL ELECTRODES(AWAKE SAMPLE ONLY).csv`: 6-minute EEG recording (awake state).
    *   `EEG TEST RESULTS 7 MINS DRY ELECTRODES(AWAKE SAMPLE ONLY).csv`: 7-minute EEG recording (awake state).
    *   `EOG TEST RESULTS 5 MINS GEL ELECTRODES(AWAKE SAMPLE ONLY).csv`: 5-minute EOG recording (awake state).
    *   `EOG TEST RESULTS 7 MINS DRY ELECTRODES(AWAKE SAMPLE ONLY).csv`: 7-minute EOG recording (awake state).

---

## 4. Installation & Setup

### Prerequisites
Make sure you have Python 3.8+ installed on your system.

### Install Dependencies
Run the following command to install the required libraries:

```bash
pip install numpy pandas scipy scikit-learn joblib reportlab
```

---

## 5. Usage Guide

You can run the script using default sample data or supply custom data recordings.

### A. Run with Default Sample Data
To test the pipeline out of the box using the provided 15-minute EEG and EOG sleep sample CSV files, run:

```bash
python test_demo.py
```

### B. Run with Custom Data Files
To specify custom EEG and EOG data files, use the `--eeg` and `--eog` flags. The CSV files are expected to have a column named `Channel1` representing the signal values.

```bash
python test_demo.py --eeg "path/to/my_eeg.csv" --eog "path/to/my_eog.csv"
```

### C. Customize Device Sampling Rate
If your hardware samples at a rate other than 500 Hz (e.g., 256 Hz), specify it using the `--fs` flag:

```bash
python test_demo.py --eeg "path/to/eeg.csv" --eog "path/to/eog.csv" --fs 256
```

---

## 6. Feature Extraction Details

The pipeline slices the resampled 100 Hz signals into **30-second epochs** (3,000 samples per epoch). For each epoch, it extracts **25 distinct features**:

| Feature Name | Type | Description |
| :--- | :--- | :--- |
| **`eeg_delta_power`** | Spectral | Absolute power in delta band (0.5–4.0 Hz) |
| **`eeg_delta_rel`** | Spectral | Relative power in delta band (as fraction of total power) |
| **`eeg_theta_power`** | Spectral | Absolute power in theta band (4.0–8.0 Hz) |
| **`eeg_theta_rel`** | Spectral | Relative power in theta band |
| **`eeg_alpha_power`** | Spectral | Absolute power in alpha band (8.0–13.0 Hz) |
| **`eeg_alpha_rel`** | Spectral | Relative power in alpha band |
| **`eeg_beta_power`** | Spectral | Absolute power in beta band (13.0–30.0 Hz) |
| **`eeg_beta_rel`** | Spectral | Relative power in beta band |
| **`eeg_gamma_power`** | Spectral | Absolute power in gamma band (30.0–45.0 Hz) |
| **`eeg_gamma_rel`** | Spectral | Relative power in gamma band |
| **`eeg_delta_theta_ratio`** | Ratio | Ratio of delta power to theta power |
| **`eeg_alpha_theta_ratio`** | Ratio | Ratio of alpha power to theta power |
| **`eeg_slow_wave_ratio`** | Ratio | Ratio of (delta + theta) power to total power |
| **`eeg_mean`** / **`eeg_std`** | Statistical | Mean and standard deviation of the EEG signal |
| **`eeg_kurtosis`** / **`eeg_skew`** | Statistical | Kurtosis and skewness of the EEG amplitude distribution |
| **`eeg_rms`** | Statistical | Root Mean Square (RMS) voltage of the EEG signal |
| **`eog_mean`** / **`eog_std`** | Statistical | Mean and standard deviation of the EOG signal |
| **`eog_max_abs`** | Statistical | Peak absolute voltage in the EOG signal |
| **`eog_rms`** | Statistical | Root Mean Square (RMS) voltage of the EOG signal |
| **`eog_slow_movements`** | Movement | Total sample count where absolute EOG differences are below the 75th percentile |
| **`eog_rapid_movements`** | Movement | Total sample count where absolute EOG differences exceed the 90th percentile |
| **`eog_movement_ratio`** | Ratio | Ratio of rapid movements to slow movements |

---

## 7. Sleep Quality Scoring & Diagnostics

The pipeline calculates key metrics that describe the subject's sleep hygiene:

### Sleep Quality Score (0–100)
A clinical sleep quality score is computed from the sleep stage proportions using a weighted scoring model:
1.  **Deep Sleep (N3) Score (up to 25 pts):** Full points awarded if N3 sleep accounts for $\ge 20\%$ of total sleep time.
2.  **REM Sleep Score (up to 25 pts):** Full points awarded if REM sleep accounts for $\ge 20\%$ of total sleep time.
3.  **Light Sleep (N2) Score (up to 20 pts):** Full points awarded if N2 sleep accounts for $\ge 50\%$ of total sleep time.
4.  **Sleep Efficiency Score (up to 20 pts):** Evaluates sleep efficiency (sleep time divided by recording time). Full points if sleep efficiency is $\ge 85\%$.
5.  **Sleep Fragmentation Penalty (up to -10 pts):** Subtracts points for high amounts of N1 sleep (transitionary sleep). Full penalty applied if N1 is $\ge 10\%$ of total sleep time.

The final score is mapped to a qualitative label:
-   **$\ge 80$:** Excellent
-   **$\ge 60$:** Good
-   **$\ge 40$:** Fair
-   **$< 40$:** Poor

### Automated Recommendations
Depending on the staging values, the pipeline appends recommendations to help the user improve their sleep:
-   **Low Efficiency:** Triggered when sleep percentage is $< 70\%$. Suggests avoiding screens and aiming for $> 85\%$ efficiency.
-   **Deficient N3:** Triggered when deep sleep (N3) is $< 10\%$. Suggests exercise and keeping a cool bedroom.
-   **High N3:** Triggered when deep sleep is $> 25\%$ (positive reinforcement).
-   **Deficient REM:** Triggered when REM sleep is $< 15\%$. Suggests reducing alcohol and stress.
-   **High REM:** Triggered when REM sleep is $\ge 20\%$ (positive reinforcement).
-   **High Sleep Onset Latency (SOL):** Triggered if sleep onset takes $> 30$ minutes. Warns of potential insomnia and suggests a consistent schedule.
-   **Fast Sleep Onset:** Triggered if sleep onset is $\le 15$ minutes (positive reinforcement).
-   **Frequent Waking:** Triggered if Wake stage accounts for $> 15\%$ of the session. Warns of environmental disruptions or sleep apnea.

---

## 8. Machine Learning Model & Performance

*   **Training Source:** The model is trained on the standard **PhysioNet Sleep-EDF** database (3 subjects, totaling 8,281 annotated 30-second epochs).
*   **Inputs:** Fpz-Cz EEG channel and horizontal EOG channel, resampled to 100 Hz.
*   **Classifier Details:** Random Forest Classifier (100 trees, gini impurity criterion, `class_weight='balanced'` to offset sleep stage imbalances).
*   **Performance Metrics:**
    *   **Cross-Validation Accuracy:** **94.9%**
    *   **Macro-averaged F1-Score:** **81.6%**

---

## 9. Sample Datasets

The repository includes test files to evaluate the pipeline under different sleep states:

1.  **Sleep Session (15 Mins):**
    *   `EEG SLEEP SAMPLE DATA 15 MINS DRY(CH1) + GEL(CH2).csv`
    *   `EOG SLEEP SAMPLE DATA 15MINS DRY(ch1)+GEL(CH2).csv`
    *   These contain a mix of Wake, N1, N2, N3, and REM stages representing actual sleep progression.
2.  **Awake Samples (5–7 Mins):**
    *   `EEG TEST RESULTS 6 MINS GEL ELECTRODES(AWAKE SAMPLE ONLY).csv`
    *   `EEG TEST RESULTS 7 MINS DRY ELECTRODES(AWAKE SAMPLE ONLY).csv`
    *   `EOG TEST RESULTS 5 MINS GEL ELECTRODES(AWAKE SAMPLE ONLY).csv`
    *   `EOG TEST RESULTS 7 MINS DRY ELECTRODES(AWAKE SAMPLE ONLY).csv`
    *   These represent awake physiological signals recorded using different electrode types (dry vs. gel), which should classify heavily as "Wake" (Stage 0).

---

## 10. Generated PDF Report Design

The pipeline generates high-quality PDF reports using ReportLab with a modern dark/light themed design:

*   **Header Banner:** Dark themed block (`#1A1F2E`) with a purple accent stripe (`#6C63FF`) containing report metadata.
*   **Dynamic Score Card:** Large qualitative score display whose color adjusts automatically depending on the sleep score (Teal for Excellent, Purple for Good, Yellow for Fair, Red for Poor).
*   **Detailed Metrics Grid:** A structured A4-width table showcasing total duration, sleep duration, sleep efficiency, and sleep onset latency.
*   **Input Files Table:** Displays the file names, sample counts, device sample rates, and durations of the processed CSVs.
*   **Sleep Stage Bar Chart:** Built dynamically using ReportLab Vector Graphics, rendering colored bars for each sleep stage matching standard visualization schemes:
    *   🔴 **Wake:** Red (`#FF6B6B`)
    *   🟡 **N1:** Yellow (`#FFD93D`)
    *   🔵 **N2:** Indigo (`#6C63FF`)
    *   🟢 **N3:** Teal/Cyan (`#4ECDC4`)
    *   🟢 **REM:** Bright Teal (`#00D4AA`)
*   **Recommendations:** Numbered list with colored bullet counts providing actionable sleep hygiene suggestions.
*   **Footer:** Dark themed footer detailing pipeline versioning, classifier type, and generation timestamp.
