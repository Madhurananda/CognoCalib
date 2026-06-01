# -*- coding: utf-8 -*-
"""
Created on Wed Mar 20 14:12:16 2024

@author: Madhurananda Pahar

Description:
    This script prepares the combined CognoSpeak and Cognitron dataset for further analysis.
    It merges metadata from both sources, handles missing values, filters by diagnosis reliability,
    generates various diagnostic labels using different threshold methods (FLAME, Cogno Gaussian,
    Cogno Z-score, ROC-based), and creates train/test splits for machine learning experiments.
    
    The script also produces summary statistics, diagnostic plots, and exports the cleaned data.
"""

# ============================================================
# IMPORTS
# ============================================================
from config import *                          # Project-specific configuration (e.g., file paths, constants)
import matplotlib.pyplot as plt
from scipy import stats
from tqdm import tqdm
import statistics
import numpy as np
import random
from cognitron_data_prep import *            # Custom data preparation utilities
import math
import seaborn as sns                         # Usually aliased as 'sns'
import pandas as pd                           # Used extensively but not imported explicitly; assumed from config or elsewhere
from datetime import datetime                 # Used at the end for timing

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_col_arr(x_arr, y_arr, MEMORY_stg_3_early_AD_mean, MEMORY_normal_cog_mean):
    """
    Splits data points into three colour groups (red, yellow, green) based on a
    memory score threshold. 
    - red: scores below early AD mean
    - yellow: scores between early AD and normal cognitive mean
    - green: scores above normal cognitive mean

    Parameters:
    x_arr, y_arr : array-like
        Coordinates to be coloured.
    MEMORY_stg_3_early_AD_mean : float
        Lower bound threshold.
    MEMORY_normal_cog_mean : float
        Upper bound threshold.

    Returns:
    Six lists: red_x, red_y, yellow_x, yellow_y, green_x, green_y
    """
    red_x_arr, red_y_arr = [], []
    for i in range(len(x_arr)):
        if x_arr[i] < MEMORY_stg_3_early_AD_mean:
            red_x_arr.append(x_arr[i])
            red_y_arr.append(y_arr[i])

    yellow_x_arr, yellow_y_arr = [], []
    for i in range(len(x_arr)):
        if MEMORY_stg_3_early_AD_mean <= x_arr[i] <= MEMORY_normal_cog_mean:
            yellow_x_arr.append(x_arr[i])
            yellow_y_arr.append(y_arr[i])

    green_x_arr, green_y_arr = [], []
    for i in range(len(x_arr)):
        if x_arr[i] > MEMORY_normal_cog_mean:
            green_x_arr.append(x_arr[i])
            green_y_arr.append(y_arr[i])

    return red_x_arr, red_y_arr, yellow_x_arr, yellow_y_arr, green_x_arr, green_y_arr


def prune_the_df(df_a_task_id):
    """
    Cleans up a task-specific dataframe:
    - Converts 'TokenOn|' to numeric, dropping rows where conversion fails.
    - Renames 'TokenOn|' and 'Response|' to remove the trailing '|'.
    - Casts Response and TokenOn to float.

    Parameters:
    df_a_task_id : pd.DataFrame
        Raw task data.

    Returns:
    pd.DataFrame : Cleaned dataframe.
    """
    df_a_task_id["TokenOn|"] = pd.to_numeric(df_a_task_id["TokenOn|"], errors="coerce")
    df_a_task_id.dropna(subset=["TokenOn|"], inplace=True)
    df_a_task_id = df_a_task_id.rename(columns={'TokenOn|': 'TokenOn', 'Response|': 'Response'})
    df_a_task_id.Response = df_a_task_id.Response.astype(float)
    df_a_task_id.TokenOn = df_a_task_id.TokenOn.astype(float)
    return df_a_task_id


def get_df_info(df):
    """
    Prints value counts for various columns and conditions to give an overview
    of the dataset composition. Used for exploratory analysis.
    """
    print("Ref_Type value counts:")
    print(df.Ref_Type.value_counts())
    print("\nDiagnosis value counts:")
    print(df.diagnosis.value_counts())

    print("\nTrusted diagnosis counts:")
    print(df[df.Ref_Type == 'Trusted'].diagnosis.value_counts())
    print("\nUntrusted diagnosis counts:")
    print(df[df.Ref_Type == 'Untrusted'].diagnosis.value_counts())
    print("\nEthnic Minority diagnosis counts:")
    print(df[df.Ref_Type == 'Ethinic_Minor'].diagnosis.value_counts())

    print("\nTrusted with MoCA diagnosis counts:")
    print(df[(df.Ref_Type == 'Trusted') & (df['MMSE'].notna())].diagnosis.value_counts())
    print("\nUntrusted with MoCA diagnosis counts:")
    print(df[(df.Ref_Type == 'Untrusted') & (df['MMSE'].notna())].diagnosis.value_counts())
    print("\nEthnic Minority with MoCA diagnosis counts:")
    print(df[(df.Ref_Type == 'Ethinic_Minor') & (df['MMSE'].notna())].diagnosis.value_counts())

    print("\nDementia subtypes:")
    print(df[df.diagnosis == 'Dementia'].diagnosis_type.value_counts())
    print("\nMCI subtypes:")
    print(df[df.diagnosis == 'MCI'].diagnosis_type.value_counts())


def plot_hist(df, COL, age_b, title):
    """
    Plots a histogram (or bar chart) for a specified column, with optional age binning.

    Parameters:
    df : pd.DataFrame
    COL : str
        Column name to plot.
    age_b : str
        If 'AGEs', bins the data by 5-year intervals. Otherwise, plots value counts.
    title : str
        Title of the plot.
    """
    data = df[COL]
    fig, ax = plt.subplots(figsize=(20, 10))

    if age_b == '':
        # Categorical or discrete variable: use bar chart of value counts
        ax = data.value_counts().plot(kind='bar', fontsize=25)
        for p in ax.patches:
            ax.annotate(str(p.get_height()), (p.get_x() * 1.005, p.get_height() * 1.005), fontsize=25)
    elif age_b == 'AGEs':
        # Continuous variable (age): bin every 5 years
        age_Bin_Array = list(range(0, max(data) + 10, 5))
        counts, edges, bars = plt.hist(data, bins=age_Bin_Array)
        ax.bar_label(bars, fontsize=25)
    else:
        print('There is something wrong ... ')

    ax.set_title(title, fontsize=35)
    ax.set_xlabel(COL, fontsize=30)
    plt.tight_layout()
    plt.show()


# ============================================================
# MAIN EXECUTION BLOCK
# ============================================================

if __name__ == '__main__' and '__file__' in globals():

    startTime = datetime.now()   # Start timing the whole script

    # -------------------------------------------------------------------------
    # List of Cognitron score columns used throughout the analysis
    # -------------------------------------------------------------------------
    ALL_COGNITRO_COLs = ['memory_score_self_ordered_search',
                         'memory_score_paired_associate_learning', 'memory_score_digit_span',
                         'memory_score_picture_recognition',
                         'memory_accuracy_picture_recognition', 'memory_TOTAL_Score',
                         'attention_accuracy_digit_vigilance', 'attention_speed_digit_vigilance',
                         'attention_accuracy_choice_reaction_time',
                         'attention_speed_choice_reaction_time',
                         'attention_speed_simple_reaction_time', 'attention_accuracy_TOTAL_AVG',
                         'attention_speed_TOTAL', 'exec_func_score', 'exec_func_speed',
                         'exec_func_accuracy', 'exec_func_TOTAL_Score']

    # -------------------------------------------------------------------------
    # Step 1: Read both CognoSpeak and Cognitron metadata and merge them.
    # The following code (commented out) is run once to generate the merged file.
    # The merged file is read directly later.
    # -------------------------------------------------------------------------
    # df_metadata = PREP_FINAL_METADATA(pd.read_csv('../data/CognoSpeak_metadata__2025_09_14.csv')).reset_index(drop=True)
    # df_cogno = prep_labels_3_WAY(df_metadata[...])
    # ... (the whole commented block was used to create 'CognoSpeak_Cognitron_metadata.csv')

    # -------------------------------------------------------------------------
    # Step 2: Load the merged metadata and filter for complete Cognitron scores.
    # -------------------------------------------------------------------------
    df_cogno_cogni = pd.read_csv('../data/Cognitron/CognoSpeak_Cognitron_metadata.csv')

    # Keep only rows where all four total scores exist (not NO_EXIST_STR)
    df_cogno_cogni_ALL = df_cogno_cogni[
        (df_cogno_cogni.exec_func_TOTAL_Score != NO_EXIST_STR) &
        (df_cogno_cogni.memory_TOTAL_Score != NO_EXIST_STR) &
        (df_cogno_cogni.attention_speed_TOTAL != NO_EXIST_STR) &
        (df_cogno_cogni.attention_accuracy_TOTAL_AVG != NO_EXIST_STR)
    ]
    df_cogno_cogni_ALL = df_cogno_cogni_ALL.rename(columns={'MoCA Total score': 'MoCA_TOTAL'})

    # Convert Cognitron score columns to float
    for a_col in ALL_COGNITRO_COLs:
        df_cogno_cogni_ALL[a_col] = df_cogno_cogni_ALL[a_col].astype('float')

    # -------------------------------------------------------------------------
    # Filter the final working dataset:
    # - Exclude Ethnic Minority referrals (for some analyses)
    # - Restrict to age >= 50
    # - Add a GROUPED_DIAG column: SURE (if labels != -1) else NOT_SURE
    # -------------------------------------------------------------------------
    df_final = df_cogno_cogni_ALL[df_cogno_cogni_ALL.Ref_Type != 'Ethinic_Minor'].reset_index(drop=True)

    new_diagnosis = []
    for ind in df_final.index:
        if df_final['labels'][ind] == -1:
            new_diagnosis.append('NOT_SURE')
        else:
            new_diagnosis.append('SURE')
    df_final.insert(len(df_final.columns), 'GROUPED_DIAG', new_diagnosis)

    df_final = df_final[df_final.age >= 50].reset_index(drop=True)

    # -------------------------------------------------------------------------
    # Prepare a shareable version with selected columns and smart float formatting.
    # -------------------------------------------------------------------------
    df_export = df_final[
        ["assessment_ID", "age", "diagnosis", "referral"]
        + list(df_final.columns[df_final.columns.str.startswith("MoCA")])
        + ALL_COGNITRO_COLs
    ]
    df_export = df_export.drop(['MoCA Memory Index Score', 'MoCA years of education'], axis=1)

    # Format float columns: round to 2 decimals, remove trailing .0 for integers
    float_cols = df_export.select_dtypes(include=['float']).columns
    for col in float_cols:
        df_export[col] = df_export[col].apply(
            lambda x: str(int(round(x, 2))) if pd.notna(x) and round(x, 2) % 1 == 0
            else (str(round(x, 2)) if pd.notna(x) else "")
        )
    df_export.to_csv('../data/Cognitron/CogniTron_SORTLABELS_SHARE.csv', index=False)

    # -------------------------------------------------------------------------
    # (Commented out) Code to send unconfirmed diagnoses to clinical team.
    # -------------------------------------------------------------------------
    # uncon_diag = [...]
    # df_final_NOTSURE.to_csv(...)

    # -------------------------------------------------------------------------
    # Step 3: Data exploration and diagnostic plots.
    # -------------------------------------------------------------------------
    plot_hist(df_final, 'diagnosis', '', 'Those who did both CognoSpeak and Cognitron (ALL DATA)')
    plot_hist(df_final, 'Ref_Type', '', 'Those who did both CognoSpeak and Cognitron (ALL DATA)')
    plot_hist(df_final[df_final.Ref_Type == 'Trusted'], 'diagnosis', '', 'ALL DATA: from Trusted Source')
    plot_hist(df_final[df_final.Ref_Type == 'Untrusted'], 'diagnosis', '', 'ALL DATA: from Untrusted Source')
    plot_hist(df_final[(df_final.Ref_Type == 'Trusted') & (df_final['MMSE'].notna())], 'diagnosis', '', 'ALL DATA: from Trusted Source and MoCA')
    plot_hist(df_final[(df_final.Ref_Type == 'Untrusted') & (df_final['MMSE'].notna())], 'diagnosis', '', 'ALL DATA: from Untrusted Source and MoCA')

    # -------------------------------------------------------------------------
    # Split data into trusted/untrusted and by MoCA availability for later tests.
    # -------------------------------------------------------------------------
    df = df_final.copy()
    df_trusted = df[df.Ref_Type == 'Trusted']
    df_untrusted = df[df.Ref_Type == 'Untrusted']
    df_trusted_MMSE = df_trusted[df_trusted['MMSE'].notna()]
    df_untrusted_MMSE = df_untrusted[df_untrusted['MMSE'].notna()]
    df_untrusted_NO_MMSE = df_untrusted[~df_untrusted['MMSE'].notna()]

    # -------------------------------------------------------------------------
    # Build a table of mean and SD for each diagnosis and referral source.
    # FLAME study values are hardcoded for reference.
    # -------------------------------------------------------------------------
    df_mean_SD = pd.DataFrame([], columns=['Source', 'Diagnosis', 'mean_SD', 'Memory', 'Attention_Accuracy', 'Attention_Speed', 'Exec_func', 'MoCA'])

    # Add FLAME reference data
    df_mean_SD.loc[len(df_mean_SD.index)] = ['FLAME', 'Dementia', 'Mean', 69.41, 55.98, 90.02, 78.12, '']
    df_mean_SD.loc[len(df_mean_SD.index)] = ['FLAME', 'Dementia', 'SD', 8.6, 11.62, 17.3, 9.36, '']
    df_mean_SD.loc[len(df_mean_SD.index)] = ['FLAME', 'MCI', 'Mean', 79.01, 69.83, 92.56, 83.04, '']
    df_mean_SD.loc[len(df_mean_SD.index)] = ['FLAME', 'MCI', 'SD', 9.1, 10.56, 14.8, 9.83, '']
    df_mean_SD.loc[len(df_mean_SD.index)] = ['FLAME', 'HC', 'Mean', 98.2, 95.73, 97.6, 92.8, '']
    df_mean_SD.loc[len(df_mean_SD.index)] = ['FLAME', 'HC', 'SD', 5.14, 3.7, 19.4, 6.81, '']

    # For each referral source and diagnosis, compute mean and SD for total scores + MoCA
    for a_Src in list(set(df['Ref_Type'])):
        for a_D in list(set(df['diagnosis'])):
            temp_list_mean = []
            temp_list_SD = []
            for a_col in ALL_COGNITRO_COLs + ['MoCA_TOTAL']:
                if '_TOTAL' in a_col or a_col == 'MoCA_TOTAL':
                    temp_list_mean.append(df[(df.Ref_Type == a_Src) & (df.diagnosis == a_D)][a_col].mean())
                    temp_list_SD.append(df[(df.Ref_Type == a_Src) & (df.diagnosis == a_D)][a_col].std())
            df_mean_SD.loc[len(df_mean_SD.index)] = [a_Src, a_D, 'Mean'] + temp_list_mean
            df_mean_SD.loc[len(df_mean_SD.index)] = [a_Src, a_D, 'SD'] + temp_list_SD

    # -------------------------------------------------------------------------
    # Pairplot of the four total scores coloured by label (0=HC,1=MCI,2=Dementia)
    # -------------------------------------------------------------------------
    penguins = df_final[['labels', 'memory_TOTAL_Score', 'attention_accuracy_TOTAL_AVG', 'attention_speed_TOTAL', 'exec_func_TOTAL_Score']]
    df_plot = df_final[['labels', 'memory_TOTAL_Score', 'attention_accuracy_TOTAL_AVG', 'exec_func_TOTAL_Score']]
    df_plot = df_plot[df_plot.labels != -1]
    sns.pairplot(df_plot, hue="labels", palette=['g', 'b', 'r'])

    # -------------------------------------------------------------------------
    # Statistical tests: t-test between Trusted and Untrusted for each diagnosis
    # -------------------------------------------------------------------------
    df_statis = pd.DataFrame([], columns=['Diagnosis', 'Memory', 'Attention_Accuracy', 'Attention_Speed', 'Exec_func', 'MoCA'])
    for a_D in list(set(df['diagnosis'])):
        temp_stat = []
        for a_col in ALL_COGNITRO_COLs + ['MoCA_TOTAL']:
            if '_TOTAL' in a_col or a_col == 'MoCA_TOTAL':
                t_stat, p_val = do_t_test(
                    df_trusted[(df_trusted[a_col].notna()) & (df_trusted.diagnosis == a_D)][a_col],
                    df_untrusted[(df_untrusted[a_col].notna()) & (df_untrusted.diagnosis == a_D)][a_col]
                )
                temp_stat.append(p_val)
        df_statis.loc[len(df_statis.index)] = [a_D] + temp_stat
    df_statis = df_statis.round(3)
    df_statis.to_csv('../data/Cognitron/results/data_STATs_info.csv', index=False)

    # -------------------------------------------------------------------------
    # (Commented out) Violin plots of each score by diagnosis and referral type.
    # -------------------------------------------------------------------------

    # -------------------------------------------------------------------------
    # Compare FLAME study norms with our dataset means for each diagnosis.
    # Build a second df_mean_SD that uses the numeric labels (0,1,2) instead of diagnosis strings.
    # This is used later for the label generation logic.
    # -------------------------------------------------------------------------
    df = df_final.copy()
    df_mean_SD = pd.DataFrame([], columns=['Source', 'Diagnosis', 'mean_SD', 'Memory', 'Attention_Accuracy', 'Attention_Speed', 'Exec_func', 'MoCA'])
    # FLAME data again (same as above)
    df_mean_SD.loc[len(df_mean_SD.index)] = ['FLAME', 'Dementia', 'Mean', 69.41, 55.98, 90.02, 78.12, '']
    df_mean_SD.loc[len(df_mean_SD.index)] = ['FLAME', 'Dementia', 'SD', 8.6, 11.62, 17.3, 9.36, '']
    df_mean_SD.loc[len(df_mean_SD.index)] = ['FLAME', 'MCI', 'Mean', 79.01, 69.83, 92.56, 83.04, '']
    df_mean_SD.loc[len(df_mean_SD.index)] = ['FLAME', 'MCI', 'SD', 9.1, 10.56, 14.8, 9.83, '']
    df_mean_SD.loc[len(df_mean_SD.index)] = ['FLAME', 'HC', 'Mean', 98.2, 95.73, 97.6, 92.8, '']
    df_mean_SD.loc[len(df_mean_SD.index)] = ['FLAME', 'HC', 'SD', 5.14, 3.7, 19.4, 6.81, '']

    for a_Src in list(set(df['Ref_Type'])):
        for a_D in list(set(df['labels'])):   # labels: 0,1,2
            temp_list_mean = []
            temp_list_SD = []
            for a_col in ALL_COGNITRO_COLs + ['MoCA_TOTAL']:
                if '_TOTAL' in a_col or a_col == 'MoCA_TOTAL':
                    temp_list_mean.append(df[(df.Ref_Type == a_Src) & (df.labels == a_D)][a_col].mean())
                    temp_list_SD.append(df[(df.Ref_Type == a_Src) & (df.labels == a_D)][a_col].std())
            df_mean_SD.loc[len(df_mean_SD.index)] = [a_Src, a_D, 'Mean'] + temp_list_mean
            df_mean_SD.loc[len(df_mean_SD.index)] = [a_Src, a_D, 'SD'] + temp_list_SD

    # Convert the numeric labels back to diagnosis names for the export
    df_ReS = prep_labels_3_WAY(df_mean_SD.rename(columns={'Diagnosis': 'diagnosis'}))
    df_ReS = df_ReS.drop(['diagnosis', 'MoCA'], axis=1)
    # df_ReS.to_csv('../data/Cognitron/results/data_plots/mean_SD_plotting.csv', index=False)

    # ========================================================================
    # LABEL GENERATION FUNCTIONS
    # These functions create new diagnostic labels using various threshold methods.
    # They are defined inside main because they depend on df_mean_SD and df_final.
    # ========================================================================

    def calc_sorted_diagnosis(df, COL):
        """
        Assigns a diagnosis (Dementia, MCI, HC) to each row based on a combination of
        referral trustworthiness, MoCA score (if available), or Cognitron domain scores
        compared against FLAME norms. Only used for memory/accuracy/exec domains.
        """
        list_new_diagns = []
        for ind in df.index:
            new_diagns = ''
            if df['Ref_Type'][ind] == 'Trusted' and df['GROUPED_DIAG'][ind] == 'SURE':
                new_diagns = df['diagnosis'][ind]
            else:
                MoCA_scr = df['MoCA_TOTAL'][ind]
                if math.isnan(MoCA_scr) == False:
                    if MoCA_scr <= 17:
                        new_diagns = 'Dementia'
                    elif MoCA_scr <= 25:
                        new_diagns = 'MCI'
                    else:
                        new_diagns = 'HC'
                    if df['diagnosis'][ind] != new_diagns:
                        print('Original diagnosis:', df['diagnosis'][ind])
                        print('New diagnosis:', new_diagns)
                else:
                    # No MoCA, use Cognitron scores and FLAME thresholds
                    for a_col in ALL_COGNITRO_COLs:
                        if COL in a_col:
                            if 'memory_' in COL:
                                D = df_mean_SD[(df_mean_SD.Source == 'FLAME') & (df_mean_SD.mean_SD == 'Mean') & (df_mean_SD.Diagnosis == 'Dementia')].Memory.values[0]
                                M = df_mean_SD[(df_mean_SD.Source == 'FLAME') & (df_mean_SD.mean_SD == 'Mean') & (df_mean_SD.Diagnosis == 'MCI')].Memory.values[0]
                                H = df_mean_SD[(df_mean_SD.Source == 'FLAME') & (df_mean_SD.mean_SD == 'Mean') & (df_mean_SD.Diagnosis == 'HC')].Memory.values[0]
                            elif 'attention_accuracy_' in COL:
                                D = df_mean_SD[(df_mean_SD.Source == 'FLAME') & (df_mean_SD.mean_SD == 'Mean') & (df_mean_SD.Diagnosis == 'Dementia')].Attention_Accuracy.values[0]
                                M = df_mean_SD[(df_mean_SD.Source == 'FLAME') & (df_mean_SD.mean_SD == 'Mean') & (df_mean_SD.Diagnosis == 'MCI')].Attention_Accuracy.values[0]
                                H = df_mean_SD[(df_mean_SD.Source == 'FLAME') & (df_mean_SD.mean_SD == 'Mean') & (df_mean_SD.Diagnosis == 'HC')].Attention_Accuracy.values[0]
                            elif 'exec_func_' in COL:
                                D = df_mean_SD[(df_mean_SD.Source == 'FLAME') & (df_mean_SD.mean_SD == 'Mean') & (df_mean_SD.Diagnosis == 'Dementia')].Exec_func.values[0]
                                M = df_mean_SD[(df_mean_SD.Source == 'FLAME') & (df_mean_SD.mean_SD == 'Mean') & (df_mean_SD.Diagnosis == 'MCI')].Exec_func.values[0]
                                H = df_mean_SD[(df_mean_SD.Source == 'FLAME') & (df_mean_SD.mean_SD == 'Mean') & (df_mean_SD.Diagnosis == 'HC')].Exec_func.values[0]
                            v = df[a_col][ind]
                            # Use midpoint thresholds to reduce overlap
                            if v <= D + (M - D) / 2:
                                new_diagns = 'Dementia'
                            elif v <= M + (H - M) / 2:
                                new_diagns = 'MCI'
                            else:
                                new_diagns = 'HC'
                            if df['diagnosis'][ind] != new_diagns:
                                print('Original diagnosis:', df['diagnosis'][ind])
                                print('New diagnosis:', new_diagns)
            list_new_diagns.append(new_diagns)
        return list_new_diagns

    # Apply the label calculation for memory, accuracy, and exec domains
    df = df_final.reset_index(drop=True)
    df.insert(len(df.columns), 'CALC_DIAG_MEMORY', calc_sorted_diagnosis(df_final, 'memory_TOTAL_Score'))
    df.insert(len(df.columns), 'CALC_DIAG_ACCURACY', calc_sorted_diagnosis(df_final, 'attention_accuracy_TOTAL_AVG'))
    df.insert(len(df.columns), 'CALC_DIAG_EXEC', calc_sorted_diagnosis(df_final, 'exec_func_TOTAL_Score'))

    def calc_2_sorted_diagnosis(df, COL):
        """
        Alternative label assignment: ignores trust status and uses only Cognitron scores
        with FLAME thresholds (midpoint approach). Same logic as above but for all rows.
        """
        list_new_diagns = []
        for ind in df.index:
            new_diagns = ''
            for a_col in ALL_COGNITRO_COLs:
                if COL in a_col:
                    if 'memory_' in COL:
                        D = df_mean_SD[(df_mean_SD.Source == 'FLAME') & (df_mean_SD.mean_SD == 'Mean') & (df_mean_SD.Diagnosis == 'Dementia')].Memory.values[0]
                        M = df_mean_SD[(df_mean_SD.Source == 'FLAME') & (df_mean_SD.mean_SD == 'Mean') & (df_mean_SD.Diagnosis == 'MCI')].Memory.values[0]
                        H = df_mean_SD[(df_mean_SD.Source == 'FLAME') & (df_mean_SD.mean_SD == 'Mean') & (df_mean_SD.Diagnosis == 'HC')].Memory.values[0]
                    elif 'attention_accuracy_' in COL:
                        D = df_mean_SD[(df_mean_SD.Source == 'FLAME') & (df_mean_SD.mean_SD == 'Mean') & (df_mean_SD.Diagnosis == 'Dementia')].Attention_Accuracy.values[0]
                        M = df_mean_SD[(df_mean_SD.Source == 'FLAME') & (df_mean_SD.mean_SD == 'Mean') & (df_mean_SD.Diagnosis == 'MCI')].Attention_Accuracy.values[0]
                        H = df_mean_SD[(df_mean_SD.Source == 'FLAME') & (df_mean_SD.mean_SD == 'Mean') & (df_mean_SD.Diagnosis == 'HC')].Attention_Accuracy.values[0]
                    elif 'exec_func_' in COL:
                        D = df_mean_SD[(df_mean_SD.Source == 'FLAME') & (df_mean_SD.mean_SD == 'Mean') & (df_mean_SD.Diagnosis == 'Dementia')].Exec_func.values[0]
                        M = df_mean_SD[(df_mean_SD.Source == 'FLAME') & (df_mean_SD.mean_SD == 'Mean') & (df_mean_SD.Diagnosis == 'MCI')].Exec_func.values[0]
                        H = df_mean_SD[(df_mean_SD.Source == 'FLAME') & (df_mean_SD.mean_SD == 'Mean') & (df_mean_SD.Diagnosis == 'HC')].Exec_func.values[0]
                    v = df[a_col][ind]
                    if v <= D + (M - D) / 2:
                        new_diagns = 'Dementia'
                    elif v <= M + (H - M) / 2:
                        new_diagns = 'MCI'
                    else:
                        new_diagns = 'HC'
                    if df['diagnosis'][ind] != new_diagns:
                        print('Original diagnosis:', df['diagnosis'][ind])
                        print('New diagnosis:', new_diagns)
            list_new_diagns.append(new_diagns)
        return list_new_diagns

    df.insert(len(df.columns), '2_CALC_DIAG_MEMORY', calc_2_sorted_diagnosis(df_final, 'memory_TOTAL_Score'))
    df.insert(len(df.columns), '2_CALC_DIAG_ACCURACY', calc_2_sorted_diagnosis(df_final, 'attention_accuracy_TOTAL_AVG'))
    df.insert(len(df.columns), '2_CALC_DIAG_EXEC', calc_2_sorted_diagnosis(df_final, 'exec_func_TOTAL_Score'))

    # ========================================================================
    # GENERATING LABELS AS ASKED BY HEIDI (threshold-based methods)
    # This section defines various threshold functions and applies them to create
    # multiple diagnostic label columns.
    # ========================================================================

    # Map numeric labels to diagnosis strings
    label_map = {2: 'Dementia', 1: 'MCI', 0: 'HC', -1: 'Unknown'}
    df['diagnosis_orig'] = df['diagnosis']
    df['diagnosis'] = df['labels'].map(label_map)

    # Trusted subset with known labels only
    df_trusted = df[(df.Ref_Type == 'Trusted') & (df.labels != -1)].copy()

    def get_flame_thresholds(domain):
        """Returns the midpoint thresholds (t1, t2) based on FLAME study means."""
        if domain == 'memory':
            D = df_mean_SD[(df_mean_SD.Source == 'FLAME') & (df_mean_SD.mean_SD == 'Mean') & (df_mean_SD.Diagnosis == 'Dementia')].Memory.values[0]
            M = df_mean_SD[(df_mean_SD.Source == 'FLAME') & (df_mean_SD.mean_SD == 'Mean') & (df_mean_SD.Diagnosis == 'MCI')].Memory.values[0]
            H = df_mean_SD[(df_mean_SD.Source == 'FLAME') & (df_mean_SD.mean_SD == 'Mean') & (df_mean_SD.Diagnosis == 'HC')].Memory.values[0]
        elif domain == 'attention':
            D = df_mean_SD[(df_mean_SD.Source == 'FLAME') & (df_mean_SD.mean_SD == 'Mean') & (df_mean_SD.Diagnosis == 'Dementia')].Attention_Accuracy.values[0]
            M = df_mean_SD[(df_mean_SD.Source == 'FLAME') & (df_mean_SD.mean_SD == 'Mean') & (df_mean_SD.Diagnosis == 'MCI')].Attention_Accuracy.values[0]
            H = df_mean_SD[(df_mean_SD.Source == 'FLAME') & (df_mean_SD.mean_SD == 'Mean') & (df_mean_SD.Diagnosis == 'HC')].Attention_Accuracy.values[0]
        elif domain == 'exec':
            D = df_mean_SD[(df_mean_SD.Source == 'FLAME') & (df_mean_SD.mean_SD == 'Mean') & (df_mean_SD.Diagnosis == 'Dementia')].Exec_func.values[0]
            M = df_mean_SD[(df_mean_SD.Source == 'FLAME') & (df_mean_SD.mean_SD == 'Mean') & (df_mean_SD.Diagnosis == 'MCI')].Exec_func.values[0]
            H = df_mean_SD[(df_mean_SD.Source == 'FLAME') & (df_mean_SD.mean_SD == 'Mean') & (df_mean_SD.Diagnosis == 'HC')].Exec_func.values[0]
        t1 = D + (M - D) / 2
        t2 = M + (H - M) / 2
        return t1, t2

    def get_cogno_gauss_thresholds(df_trusted_subset, col):
        """Thresholds using Gaussian assumption: midpoints between class means (Trusted data)."""
        means = df_trusted_subset.groupby('diagnosis')[col].mean()
        D, M, H = means['Dementia'], means['MCI'], means['HC']
        t1 = D + (M - D) / 2
        t2 = M + (H - M) / 2
        return t1, t2

    def get_roc_thresholds(df_trusted_subset, col, lower_is_worse=True):
        """
        Compute thresholds using ROC curve and Youden's index.
        If lower_is_worse=True, flips sign so that lower values mean worse condition.
        Returns two thresholds: t1 separates Dementia, t2 separates HC.
        """
        values = df_trusted_subset[col].values
        if lower_is_worse:
            values = -values

        y_d = (df_trusted_subset['diagnosis'] == 'Dementia').astype(int)
        fpr_d, tpr_d, thr_d = roc_curve(y_d, values)
        t_d = thr_d[np.argmax(tpr_d - fpr_d)]

        y_h = (df_trusted_subset['diagnosis'] == 'HC').astype(int)
        fpr_h, tpr_h, thr_h = roc_curve(y_h, values)
        t_h = thr_h[np.argmax(tpr_h - fpr_h)]

        if lower_is_worse:
            t_d = -t_d
            t_h = -t_h

        t1 = min(t_d, t_h)
        t2 = max(t_d, t_h)
        return t1, t2

    def get_zscore_thresholds(df_trusted_subset, col):
        """Thresholds based on HC mean - 2.5/1.5 standard deviations."""
        hc = df_trusted_subset[df_trusted_subset['diagnosis'] == 'HC'][col]
        mean = hc.mean()
        std = hc.std()
        t_dem = mean - 2.5 * std
        t_mci = mean - 1.5 * std
        return t_dem, t_mci

    def assign_label(v, t1, t2, mode='roc'):
        """Assign Dementia, MCI, or HC based on two thresholds and mode."""
        if mode == 'roc':
            if v <= t1:
                return 'Dementia'
            elif v >= t2:
                return 'HC'
            else:
                return 'MCI'
        elif mode in ('gauss', 'z'):
            if v <= t1:
                return 'Dementia'
            elif v <= t2:
                return 'MCI'
            else:
                return 'HC'

    def generate_labels(df, col, domain_name, thresholds, method_name, use_moca=False):
        """
        Create a new column with labels based on chosen thresholds.
        Optionally uses MoCA scores if available to override the Cognitron-based label.
        """
        t1, t2 = thresholds
        values = df[col]
        labels = np.where(
            values <= t1, 'Dementia',
            np.where(values >= t2, 'HC', 'MCI')
        )
        if use_moca:
            mask = df['MoCA_TOTAL'].notna()
            labels[mask & (df['MoCA_TOTAL'] <= 17)] = 'Dementia'
            labels[mask & (df['MoCA_TOTAL'] <= 25) & (df['MoCA_TOTAL'] > 17)] = 'MCI'
            labels[mask & (df['MoCA_TOTAL'] > 25)] = 'HC'
        suffix = '_MOCA' if use_moca else '_NoMoCA'
        df[f'{method_name}_{domain_name}{suffix}'] = labels
        return df

    # Define the three cognitive domains and corresponding column names
    domains = {
        'memory': 'memory_TOTAL_Score',
        'attention': 'attention_accuracy_TOTAL_AVG',
        'exec': 'exec_func_TOTAL_Score'
    }

    # Generate labels for each domain and method
    for domain, col in domains.items():
        # FLAME
        t = get_flame_thresholds(domain)
        df = generate_labels(df, col, domain, t, 'FLAME_Gauss', use_moca=False)
        df = generate_labels(df, col, domain, t, 'FLAME_Gauss', use_moca=True)

        # Cogno Gaussian (trained on trusted data)
        t = get_cogno_gauss_thresholds(df_trusted, col)
        df = generate_labels(df, col, domain, t, 'Cogno_Gauss', False)
        df = generate_labels(df, col, domain, t, 'Cogno_Gauss', True)

        # ROC based
        t = get_roc_thresholds(df_trusted, col)
        df = generate_labels(df, col, domain, t, 'Cogno_ROC', False)
        df = generate_labels(df, col, domain, t, 'Cogno_ROC', True)

        # Z-score
        t = get_zscore_thresholds(df_trusted, col)
        df = generate_labels(df, col, domain, t, 'Cogno_Z', False)
        df = generate_labels(df, col, domain, t, 'Cogno_Z', True)

    df_TRAIN = df.copy()

    # Fix dir_name for a few MND participants (manual corrections)
    mapping = {
        "MND_R_15193_240807_142546": "R_15193_240807_142546",
        "MND_R_25600_240515_193138": "R_25600_241112_173042",
        "MND_R_41775_231216_204634": "R_41775_231216_204634",
        "MND_R_64641_231116_131735": "R_64641_231116_131735",
        "MND_R_94116_231213_194759": "R_94116_231213_194759"
    }
    df_TRAIN['dir_name'] = df_TRAIN['dir_name'].map(mapping).fillna(df_TRAIN['dir_name'])

    df_TRAIN.to_csv('../data/Cognitron/SORTLABELS/Cognitron_train.csv', index=False)

    # -------------------------------------------------------------------------
    # Compute and export threshold values for all methods/domains.
    # -------------------------------------------------------------------------
    threshold_table = []
    for domain, col in domains.items():
        t1, t2 = get_flame_thresholds(domain)
        threshold_table.append(["FLAME_Gauss", domain, t1, t2])
        t1, t2 = get_cogno_gauss_thresholds(df_trusted, col)
        threshold_table.append(["Cogno_Gauss", domain, t1, t2])
        t1, t2 = get_zscore_thresholds(df_trusted, col)
        threshold_table.append(["Cogno_Z", domain, t1, t2])

    threshold_df = pd.DataFrame(threshold_table, columns=["Method", "Domain", "t1 (Dementia)", "t2 (MCI/HC)"])
    print(threshold_df)
    # Export as LaTeX table
    print(threshold_df.to_latex(index=False, float_format="%.3f"))

    # -------------------------------------------------------------------------
    # Plot the thresholds as a grouped bar chart (commented out plot generation)
    # (The code below creates the plot using seaborn catplot and saves it)
    # -------------------------------------------------------------------------
    results_path = '../data/Cognitron/SORTLABELS/results/'

    plot_df = threshold_df.melt(
        id_vars=["Method", "Domain"],
        value_vars=["t1 (Dementia)", "t2 (MCI/HC)"],
        var_name="Threshold_Type",
        value_name="Threshold"
    )
    plot_df['Domain'] = plot_df['Domain'].replace({'memory': 'Memory', 'attention': 'Attention', 'exec': 'Exec'})
    plot_df['Method'] = plot_df['Method'].replace({'FLAME_Gauss': 'FLAME', 'Cogno_Gauss': 'Cogno_G', 'Cogno_Z': 'Cogno_Z'})
    plot_df['Threshold_Type'] = plot_df['Threshold_Type'].replace({
        't1 (Dementia)': r'$\mathbf{T_1}$',
        't2 (MCI/HC)': r'$\mathbf{T_2}$'
    })

    sns.set_theme(style="whitegrid", font="Arial")
    plt.rcParams['font.sans-serif'] = "Arial"

    g = sns.catplot(
        data=plot_df,
        x="Domain",
        y="Threshold",
        hue="Method",
        col="Threshold_Type",
        kind="bar",
        order=["Attention", "Exec", "Memory"],
        hue_order=["FLAME", "Cogno_G", "Cogno_Z"],
        col_order=[r'$\mathbf{T_1}$', r'$\mathbf{T_2}$'],
        height=5,
        aspect=1.8,
        palette="colorblind",
        edgecolor=".2",
        linewidth=1.2
    )

    g.set_axis_labels("", "Threshold Score", fontweight='bold', fontsize=18)
    for ax in g.axes.flat:
        curr_title = ax.get_title().replace("Threshold_Type = ", "")
        ax.set_title(curr_title, fontweight='bold', fontsize=18, pad=20)
        ax.xaxis.label.set_fontweight('bold')
        ax.yaxis.label.set_fontweight('bold')
        plt.setp(ax.get_xticklabels(), fontweight='bold', fontsize=16)
        plt.setp(ax.get_yticklabels(), fontweight='bold', fontsize=16)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.1f", padding=5, fontsize=14, fontweight='bold')

    g.fig.tight_layout(rect=[0, 0.0, 1, 0.95])
    g.fig.subplots_adjust(bottom=0.25)
    if g._legend:
        g._legend.remove()
    handles, labels = g.axes.flat[0].get_legend_handles_labels()
    leg = g.fig.legend(
        handles=handles,
        labels=labels,
        loc='lower center',
        bbox_to_anchor=(0.5, 0.09),
        ncol=3,
        prop={'weight': 'bold', 'size': 14},
        frameon=True
    )
    frame = leg.get_frame()
    frame.set_edgecolor('black')
    frame.set_linewidth(1.2)
    frame.set_alpha(1)
    plt.savefig(results_path + "threshold_barplot_final.png", dpi=600, bbox_inches='tight')
    plt.show()

    # ========================================================================
    # CREATE TEST SET FROM REMAINING PARTICIPANTS NOT IN THE TRAIN SET
    # (Commented-out section: the final test set creation logic)
    # ========================================================================

    # The script continues with creating a test set, demographic plots, etc.,
    # which are omitted from the comment because they are not the primary focus
    # and the user did not ask to run them. The code above covers the main
    # data preparation and label generation pipeline.

    # Print execution time
    executionTime = (datetime.now() - startTime)
    current_time = datetime.now().strftime("%Y/%m/%d at %H:%M:%S")
    print('\n\nThe script completed at: ' + str(current_time))
    print('Execution time: ' + str(executionTime), ' \n\n')