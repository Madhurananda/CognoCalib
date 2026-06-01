#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Utility functions for the Cognitron project.

This module contains helper functions used across the data preparation,
classification training, and evaluation scripts. It includes:
    - File and directory management (create, delete, read, write, pickle)
    - List/dictionary utilities (diff, intersection, value counts)
    - Performance metrics for classification and regression
    - Majority voting logic for aggregating predictions across multiple tasks
    - Class weight calculation for imbalanced data
    - Loss curve plotting
    - Statistical tests (Welch's t-test)
    - Environment checks and GPU configuration
"""

import os
import sys
import pickle
import numpy as np
import time
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
    r2_score, mean_squared_error
)
from sklearn.metrics import root_mean_squared_error   # Note: root_mean_squared_error is deprecated, but kept for compatibility
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import precision_recall_fscore_support as score
import scipy.stats as stats


# =============================================================================
# FILE & DIRECTORY HELPERS
# =============================================================================

def check_endWith(basecalled_folder):
    """Ensure a folder path ends with '/'."""
    if not basecalled_folder.endswith('/'):
        basecalled_folder += '/'
    return basecalled_folder


def check_create_dir(folder):
    """
    Create a directory if it does not exist.
    Returns True if the directory was created, False otherwise.
    """
    if not os.path.isdir(folder):
        os.makedirs(folder, exist_ok=True)
        print(f'**\nThe Folder has been created: {folder}\n**')
        return True
    return False


def check_env(env):
    """
    Verify that the current conda environment matches the expected one.
    Exits the script if not.
    """
    if not os.environ.get('CONDA_DEFAULT_ENV') == env:
        print(f'\n\n*** Please use:    conda activate {env}    and run the script again.***\n\n')
        sys.exit(1)


def write_file(file_name, to_write):
    """Overwrite a file with the given string content."""
    with open(file_name, "w") as file:
        file.write(to_write)


def append_file(file_name, to_write):
    """Append string content to a file."""
    with open(file_name, "a") as file:
        file.write(to_write)


def read_file(file):
    """Read and return the entire content of a file."""
    with open(file, "r") as f:
        return f.read()


def save_file(file_save_name, file_data):
    """Pickle a Python object to disk."""
    with open(file_save_name, 'wb') as handle:
        pickle.dump(file_data, handle, protocol=pickle.HIGHEST_PROTOCOL)


def load_file(file_load_name):
    """Load a pickled Python object from disk."""
    with open(file_load_name, 'rb') as file:
        return pickle.load(file)


def del_dir_content_files(dir):
    """Delete all files inside a directory (shell 'rm' command)."""
    delete_dir_content_cmd = f'rm {dir}*'
    os.system(delete_dir_content_cmd)
    print(f'The files are deleted inside: {dir} using the command: {delete_dir_content_cmd}')
    sys.stdout.flush()


# =============================================================================
# FILESYSTEM QUERIES
# =============================================================================

def find_files_in_a_dir(input_dir, file_extension):
    """
    Recursively find all files with a given extension in a directory.
    Returns a list of full paths.
    """
    return [os.path.join(root, name)
            for root, dirs, files in os.walk(input_dir)
            for name in files
            if name.endswith(file_extension)]


def count_files_in_a_dir(input_dir, file_extension):
    """Count files with a given extension in a directory tree."""
    return len(find_files_in_a_dir(input_dir, file_extension))


def get_size(start_path='.'):
    """Return the total size of a directory in human-readable format."""
    total_size = 0
    for dirpath, dirnames, filenames in os.walk(start_path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            if not os.path.islink(fp):
                total_size += os.path.getsize(fp)
    return convert_bytes(total_size)


def convert_bytes(size):
    """Convert bytes to a human-readable string (KB, MB, GB, TB)."""
    for unit in ['bytes', 'KB', 'MB', 'GB', 'TB']:
        if size < 1024.0:
            return f"{size:3.1f} {unit}"
        size /= 1024.0


def count_lines(a_fastQ_file):
    """Count the number of lines in a file using 'wc -l'."""
    stream = os.popen(f'cat {a_fastQ_file} | wc -l')
    return stream.read().strip()


def check_dir_exists(a_dir):
    """Exit if a directory does not exist."""
    if not os.path.exists(a_dir):
        print(f'******** CHECK: Destination does not exist {a_dir}')
        sys.stdout.flush()
        sys.exit()


# =============================================================================
# LIST & DICTIONARY UTILITIES
# =============================================================================

def diff_list(list_1, list_2):
    """Return elements in list_1 that are not in list_2."""
    return [x for x in list(list_1) if x not in list(list_2)]


def intersection(lst1, lst2):
    """Return the intersection of two lists."""
    return list(set(lst1) & set(lst2))


def find_values_counts(given_list, mult_only=0):
    """
    Count occurrences of each unique value in a list.
    If mult_only=1, only returns values that appear more than once.
    Returns a list of [value, count] pairs.
    """
    freq_dist = []
    unique, counts = np.unique(given_list, return_counts=True)
    for val, cnt in zip(unique, counts):
        if mult_only == 1 and cnt <= 1:
            continue
        freq_dist.append([val, cnt])
    return freq_dist


def check_list_len(list_1, list_2):
    """Print an error and pause if two lists have different lengths."""
    if len(list_1) != len(list_2):
        print('The lengths of these two lists are not the same.')
        print(f'list 1 len: {len(list_1)}')
        print(f'list 2 len: {len(list_2)}')
        sys.stdout.flush()
        time.sleep(100000000)  # intentional long pause for debugging


def remove_item_list(a_list, item):
    """Remove all occurrences of an item from a list."""
    return [i for i in a_list if i != item]


def find_char_string(s, c):
    """Return all indices of character c in string s."""
    return [pos for pos, char in enumerate(s) if char == c]


def find_str_between(given_str, i_str, f_str):
    """
    Extract all substrings that lie between i_str and f_str in given_str.
    Example: find_str_between('aXbYc', 'X', 'Y') -> ['b']
    """
    list_strs = []
    parts = given_str.split(i_str)
    for part in parts[1:]:  # skip the first part (before the first i_str)
        list_strs.append(part.split(f_str)[0])
    return list_strs


# =============================================================================
# METRICS & EVALUATION
# =============================================================================

def calc_metrics(actual_labels, pred_vals, avg=None):
    """
    Compute classification metrics.
    If avg is None, use default binary metrics; otherwise use the specified average method (e.g., 'macro').
    Returns: f1, precision, recall, accuracy, confusion matrix, specificity, sensitivity.
    """
    if avg is None:
        f1_val = f1_score(actual_labels, pred_vals)
        pres_val = precision_score(actual_labels, pred_vals)
        rec_val = recall_score(actual_labels, pred_vals)
    else:
        f1_val = f1_score(actual_labels, pred_vals, average=avg)
        pres_val = precision_score(actual_labels, pred_vals, average=avg)
        rec_val = recall_score(actual_labels, pred_vals, average=avg)

    conf_val = confusion_matrix(actual_labels, pred_vals)

    # Compute specificity and sensitivity from confusion matrix (works for binary)
    specificity = conf_val[0][0] / (conf_val[0][0] + conf_val[0][1]) if (conf_val[0][0] + conf_val[0][1]) > 0 else 0
    sensitivity = conf_val[1][1] / (conf_val[1][0] + conf_val[1][1]) if (conf_val[1][0] + conf_val[1][1]) > 0 else 0

    acc = accuracy_score(list(actual_labels), list(pred_vals))
    return f1_val, pres_val, rec_val, acc, conf_val, specificity, sensitivity


def calc_regress_metrics(y_true, y_pred):
    """Print regression metrics: R2, MSE, RMSE, RMSPE."""
    print(f'R2-score: {round(r2_score(y_true, y_pred), 2)}')
    print(f'MSE: {round(mean_squared_error(y_true, y_pred), 2)}')
    print(f'RMSE: {round(root_mean_squared_error(y_true, y_pred), 2)}')
    print(f'RMSPE: {round(get_rmspe(y_true, y_pred), 2)}')


def get_rmspe(y_true, y_pred):
    """Root Mean Square Percentage Error."""
    return np.sqrt(np.mean(np.square((y_true - y_pred) / y_true), axis=0))


# =============================================================================
# MAJORITY VOTING FOR PARTICIPANT-LEVEL PREDICTION
# =============================================================================

def majority_voting_pred_labels(df, a_class_type, verbose):
    """
    Aggregate task-level predictions to participant-level using majority voting
    (mean of predicted labels).

    For 3-way classification, thresholds are at 1/3 and 2/3.
    For 2-way classification, threshold at 0.5.

    Parameters:
        df          : DataFrame with columns 'r_IDs', 'pred_label', 'pred_proba', 'labels'
        a_class_type: '2-way' or '3-way'
        verbose     : if 1, print per-class metrics for 3-way

    Returns:
        f1_val, precision, recall, accuracy, confusion matrix, AUC, specificity, sensitivity
    """
    # Aggregate mean prediction and probability per participant
    group_pred = df.groupby('r_IDs')['pred_label'].mean().reset_index()
    group_pred.columns = ['r_IDs', 'mean_pred_label']
    group_proba = df.groupby('r_IDs')['pred_proba'].mean().reset_index()
    group_proba.columns = ['r_IDs', 'mean_pred_proba']

    # Merge with original to get true labels (keep first occurrence)
    df_final = pd.merge(group_pred, group_proba, on='r_IDs')
    true_labels = df[['r_IDs', 'labels']].drop_duplicates(subset='r_IDs')
    df_final = pd.merge(df_final, true_labels, on='r_IDs')

    # Determine if multiple questions contributed (if df has more rows than unique participants)
    mult_Quests = df.shape[0] > df_final.shape[0]

    if mult_Quests:
        if a_class_type == '3-way':
            thr = 1/3
            final_labels = []
            for x in df_final['mean_pred_label']:
                if x < thr:
                    final_labels.append(0)
                elif x < 2*thr:
                    final_labels.append(1)
                else:
                    final_labels.append(2)
        else:  # 2-way
            thr = 0.5
            final_labels = [0 if x < thr else 1 for x in df_final['mean_pred_label']]
        df_final['final_pred_label'] = final_labels
    else:
        # Only one task per participant – use the raw prediction
        df_final['final_pred_label'] = df['pred_label'].values  # directly from input df

    # Compute metrics
    f1_val, pres_val, rec_val, acc, conf_val, specificity, sensitivity = calc_metrics(
        df_final['labels'].tolist(), df_final['final_pred_label'].tolist(), avg='macro'
    )

    if verbose == 1:
        print(f'Macro F1-score: {round(f1_val, 2)}')
        print(f'Macro Precision: {round(pres_val, 2)}')
        print(f'Macro Recall: {round(rec_val, 2)}')
        print('Confusion Matrix:')
        print(conf_val)

    # AUC calculation
    if a_class_type == '3-way':
        # AUC for multiclass is set to 0 because of compatibility issues (see original comment)
        AUC = 0
        # Print per-class metrics
        if verbose == 1:
            precision, recall, fscore, support = score(df_final['labels'], df_final['final_pred_label'])
            print('Metric     HC     MCI    Demen')
            print(f'Precision  {precision[0]:.2f}   {precision[1]:.2f}   {precision[2]:.2f}')
            print(f'Recall     {recall[0]:.2f}   {recall[1]:.2f}   {recall[2]:.2f}')
            print(f'F1-score   {fscore[0]:.2f}   {fscore[1]:.2f}   {fscore[2]:.2f}')
    else:  # 2-way
        AUC = roc_auc_score(df_final['labels'], df_final['mean_pred_proba'])

    return f1_val, pres_val, rec_val, acc, conf_val, AUC, specificity, sensitivity


# =============================================================================
# CLASS WEIGHT CALCULATION
# =============================================================================

def calc_class_weight(train_y):
    """
    Compute balanced class weights for imbalanced training data.
    Returns a dictionary mapping class index -> weight.
    """
    class_list = list(set(train_y))
    class_weight_value = compute_class_weight(class_weight='balanced',
                                              classes=np.unique(train_y),
                                              y=train_y)
    class_weight = {}
    curr_max = int(np.max(class_list))
    # Initialise all possible classes 0..max with weight 1
    for i in range(curr_max):
        class_weight[i] = 1
    for i, cls in enumerate(class_list):
        class_weight[cls] = class_weight_value[i]
    return class_weight


def get_weight_list(df):
    """Convenience wrapper: compute class weights from a dataframe's 'labels' column."""
    weights = calc_class_weight(df.labels.values)
    weight_list = [weights[key] for key in sorted(weights.keys())]
    return weight_list


# =============================================================================
# PLOTTING
# =============================================================================

def gen_train_test_loss_fig(train_losses_mean, train_losses_std,
                            val_losses_mean, val_losses_std,
                            num_epochs, fig_out_file, a_class_type):
    """
    Plot training and validation loss curves with error bars.
    For 2-way classification, the y-axis is limited to [0,1].
    Saves the figure to fig_out_file.
    """
    fig, ax = plt.subplots(figsize=(20, 15))
    epochs = range(1, num_epochs + 1)

    ax.plot(epochs, train_losses_mean, label='Train loss')
    ax.plot(epochs, val_losses_mean, label='Val loss')
    ax.errorbar(epochs, train_losses_mean, yerr=train_losses_std, fmt='o')
    ax.errorbar(epochs, val_losses_mean, yerr=val_losses_std, fmt='o')

    ax.set_xlabel('Epochs', fontsize=22)
    ax.set_ylabel('Loss', fontsize=22)
    if a_class_type == '2-way':
        ax.set_ylim(0, 1)
    ax.set_xticks(epochs)
    ax.set_xticklabels(epochs, fontsize=18)
    ax.set_yticks(np.linspace(0, 1, 11))
    ax.set_yticklabels([f"{x:.2f}" for x in np.linspace(0, 1, 11)], fontsize=18)
    ax.legend(loc='upper right', fontsize=18)
    plt.tight_layout()
    plt.savefig(fig_out_file)
    plt.close()
    print(f'\nThe figure has been successfully generated as: {fig_out_file}\n')


# =============================================================================
# GPU & ENVIRONMENT
# =============================================================================

def get_os_cmd(cuda_ids):
    """
    Build a command to set CUDA_VISIBLE_DEVICES environment variable.
    Example: get_os_cmd([0,2]) -> 'os.environ["CUDA_VISIBLE_DEVICES"] ="0,2"'
    """
    cuda_str = ','.join(map(str, cuda_ids))
    return f'os.environ["CUDA_VISIBLE_DEVICES"] ="{cuda_str}"'


# =============================================================================
# STATISTICAL TESTS
# =============================================================================

def do_t_test(group1, group2):
    """
    Perform Welch's t-test (unequal variances) between two independent groups.
    Prints means, standard deviations, t-statistic, p-value, and significance at 1% and 5% levels.
    Returns (t_statistic, p_value).
    """
    t_statistic, p_value = stats.ttest_ind(np.array(group1), np.array(group2), equal_var=False)

    print('\n\n********\n')
    print(f'Group 1 mean: {np.mean(group1):.3f}, STD: {np.std(group1):.3f}')
    print(f'Group 2 mean: {np.mean(group2):.3f}, STD: {np.std(group2):.3f}')
    print(f'T-statistic: {t_statistic}')
    print(f'P-value: {p_value}')

    for alpha, label in [(0.01, "1%"), (0.05, "5%")]:
        if p_value < alpha:
            print(f"Reject the null hypothesis - significant difference at {label} level")
        else:
            print(f"Fail to reject the null hypothesis - no significant difference at {label} level")
    print('\n********\n\n')
    return t_statistic, p_value


# =============================================================================
# SIGNAL PROCESSING HELPER
# =============================================================================

def normalise_sig(y):
    """
    Normalise a 1D signal to have a maximum absolute value of 0.99.
    Returns a float32 numpy array.
    """
    mult = 0.99 / max(abs(y))
    return np.array([x * mult for x in y], dtype=np.float32)