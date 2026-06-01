#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Sep 16 11:21:10 2025

@author: madhupahar

Description:
    This script fine‑tunes transformer‑based language models (BART, DistilBERT, RoBERTa)
    for cognitive impairment classification using the Cognitron dataset.
    
    It supports:
    - Multiple ASR transcript sources (Whisper, wav2vec2, NeMo)
    - 2‑way (Dementia vs HC) and 3‑way (Dementia vs MCI vs HC) classification
    - Various calculated label sets (FLAME, Cogno Gaussian, ROC, Z‑score)
    - Optional pre‑training on self‑supervised / auxiliary labels (APPLY_TL flag)
    - Early stopping and class‑balanced loss weighting
    - Majority voting over all tasks/questions for final participant‑level metrics
    
    The results (F1, precision, recall, accuracy, confusion matrix, AUC, specificity, sensitivity)
    are appended to a CSV file for later analysis.
"""

# ============================================================
# IMPORTS
# ============================================================
import os, sys, time, glob
from main import *                    # Project‑wide imports (includes pandas, numpy, utility functions)
from config import *                  # Configuration constants (e.g., paths, DEM_CAT, UNKN_CAT, NO_EXIST_STR)
check_env('torch_gpu')               # Verify/activate GPU environment (custom function)

from datetime import datetime
from tqdm import tqdm
from natsort import natsorted
from multiprocessing.pool import ThreadPool, Pool
from multiprocessing import cpu_count
import numpy as np

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    BertTokenizer, BertModel, get_linear_schedule_with_warmup,
    RobertaTokenizerFast, RobertaForSequenceClassification,
    DistilBertTokenizerFast, DistilBertForSequenceClassification,
    BartTokenizerFast, BartForSequenceClassification
)

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score
)
from sklearn.utils.class_weight import compute_class_weight
import pandas as pd
import config_classifiers          # Contains CV_SCORER, N_FOLDS, etc.
import re
import matplotlib.pyplot as plt
import random

# ============================================================
# UTILITY: SET RANDOM SEED FOR REPRODUCIBILITY
# ============================================================
def set_seed(seed=42):
    """
    Fixes the random seeds for Python, NumPy, and PyTorch (CPU & GPU)
    to ensure reproducible results across runs.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# HELPER: CONVERT CALCULATED DIAGNOSIS TO 2‑WAY LABELS
# ============================================================
def prep_CALC_labels_2_WAY(df_metadata, calc_diag, calc_lbl):
    """
    Maps a calculated diagnosis column to binary labels:
    0 -> HC
    1 -> MCI / any dementia
    -1 -> unknown (excluded later)

    Parameters:
        df_metadata : pd.DataFrame
        calc_diag : str – column name of the calculated diagnosis (e.g., 'CALC_DIAG_MEMORY')
        calc_lbl  : str – name of the new label column (e.g., 'labels_mem')

    Returns:
        df_meta_final : pd.DataFrame with new column added
    """
    if calc_lbl in df_metadata.columns:
        df_metadata = df_metadata.drop([calc_lbl], axis=1)

    df_meta_final = df_metadata.reset_index(drop=True)
    df_meta_final[calc_lbl] = df_meta_final[calc_diag]

    df_meta_final.loc[df_meta_final[calc_lbl] == 'HC', calc_lbl] = 0
    df_meta_final.loc[df_meta_final[calc_lbl] == 'MCI', calc_lbl] = 1
    for a_cat in DEM_CAT:          # All dementia sub‑categories get label 1
        df_meta_final.loc[df_meta_final[calc_lbl] == a_cat, calc_lbl] = 1
    for a_cat in UNKN_CAT:
        df_meta_final.loc[df_meta_final[calc_lbl] == a_cat, calc_lbl] = -1

    return df_meta_final


# ============================================================
# HELPER: CONVERT CALCULATED DIAGNOSIS TO 3‑WAY LABELS
# ============================================================
def prep_CALC_labels_3_WAY(df_metadata, calc_diag, calc_lbl):
    """
    Maps a calculated diagnosis column to ternary labels:
    0 -> HC
    1 -> MCI
    2 -> any dementia
    -1 -> unknown (excluded later)

    Parameters:
        df_metadata : pd.DataFrame
        calc_diag : str
        calc_lbl  : str

    Returns:
        df_meta_final : pd.DataFrame with new column added
    """
    if calc_lbl in df_metadata.columns:
        df_metadata = df_metadata.drop([calc_lbl], axis=1)

    df_meta_final = df_metadata.reset_index(drop=True)
    df_meta_final[calc_lbl] = df_meta_final[calc_diag]

    df_meta_final.loc[df_meta_final[calc_lbl] == 'HC', calc_lbl] = 0
    df_meta_final.loc[df_meta_final[calc_lbl] == 'MCI', calc_lbl] = 1
    for a_cat in DEM_CAT:
        df_meta_final.loc[df_meta_final[calc_lbl] == a_cat, calc_lbl] = 2
    for a_cat in UNKN_CAT:
        df_meta_final.loc[df_meta_final[calc_lbl] == a_cat, calc_lbl] = -1

    return df_meta_final


# ============================================================
# PYTORCH DATASET CLASS FOR TEXT CLASSIFICATION
# ============================================================
class TextClassificationDataset(Dataset):
    """
    A PyTorch Dataset that tokenizes text and returns tensors suitable
    for transformer models.
    """
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        encoding = self.tokenizer(
            text,
            return_tensors='pt',
            max_length=self.max_length,
            padding='max_length',
            truncation=True
        )
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(label)
        }


# ============================================================
# EARLY STOPPING CLASS
# ============================================================
class EarlyStopping:
    """
    Stops training when a monitored metric (e.g., validation F1) fails to improve
    for a given number of epochs (patience). Saves the best model state.
    """
    def __init__(self, patience=3, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.best_score = -np.inf
        self.counter = 0
        self.best_model_state = None

    def step(self, current_score, model):
        """
        Call after each evaluation. Returns True if training should stop.
        """
        if current_score > self.best_score + self.min_delta:
            self.best_score = current_score
            self.counter = 0
            self.best_model_state = {k: v.cpu() for k, v in model.state_dict().items()}
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                return True
            return False


# ============================================================
# TRAINING FUNCTION
# ============================================================
def train(model, data_loader, optimizer, scheduler, device, weight_tensor):
    """
    One epoch of training for a transformer classifier.

    Parameters:
        model         : HuggingFace model (with .logits)
        data_loader   : PyTorch DataLoader
        optimizer
        scheduler     : learning rate scheduler
        device
        weight_tensor : class weights for CrossEntropyLoss

    Returns:
        f1_val, precision, recall, confusion_matrix,
        mean_loss, std_loss, list of probabilities for the positive class
    """
    model.train()
    predictions = []
    actual_labels = []
    lossess = []
    probabilities = []

    for batch in data_loader:
        optimizer.zero_grad()
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)

        # Weighted cross‑entropy loss
        loss = nn.CrossEntropyLoss(weight=weight_tensor)(outputs.logits, labels).to(device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        lossess.append(loss.item())
        optimizer.step()
        scheduler.step()

        _, preds = torch.max(outputs.logits, dim=1)
        probs = torch.softmax(outputs.logits, dim=1)[:, 1]   # probability of class 1

        predictions.extend(preds.cpu().tolist())
        actual_labels.extend(labels.cpu().tolist())
        probabilities.extend(probs.cpu().tolist())

    # Compute metrics (macro‑averaged)
    f1_val, pres_val, rec_val, conf_val, AUC, specificity, sensitivity = \
        calc_metrics(actual_labels, predictions, avg='macro')
    return f1_val, pres_val, rec_val, conf_val, np.mean(lossess), np.std(lossess), probabilities


# ============================================================
# EVALUATION FUNCTION
# ============================================================
def evaluate(model, data_loader, device):
    """
    Evaluates the model on a validation/test set.

    Returns:
        f1_val, precision, recall, confusion_matrix,
        mean_loss, std_loss, list of predictions, list of probabilities for class 1
    """
    model.eval()
    predictions = []
    actual_labels = []
    lossess = []
    probabs = []

    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)

            loss = nn.CrossEntropyLoss()(outputs.logits, labels)
            lossess.append(loss.item())

            _, preds = torch.max(outputs.logits, dim=1)
            probs = torch.softmax(outputs.logits, dim=1)[:, 1]

            predictions.extend(preds.cpu().tolist())
            probabs.extend(probs.cpu().tolist())
            actual_labels.extend(labels.cpu().tolist())

    f1_val, pres_val, rec_val, conf_val, AUC, specificity, sensitivity = \
        calc_metrics(actual_labels, predictions, avg='macro')
    return f1_val, pres_val, rec_val, conf_val, np.mean(lossess), np.std(lossess), predictions, probabs


# ============================================================
# CLASS WEIGHT CALCULATION
# ============================================================
def calc_class_weight(train_y):
    """
    Computes balanced class weights for imbalanced datasets.
    Returns a dictionary mapping class index -> weight.
    Missing classes get weight 1.0.
    """
    class_list = list(set(train_y))
    class_weight_value = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(train_y),
        y=train_y
    )
    class_weight = {}
    # Initialise all possible classes (0..max_class) with weight 1
    curr_max = int(np.max(class_list))
    for i in range(curr_max):
        class_weight[i] = 1
    # Override with computed weights
    for i in range(len(class_list)):
        class_weight[class_list[i]] = class_weight_value[i]
    return class_weight


# ============================================================
# REMOVE ROWS WITH EMPTY TEXT
# ============================================================
def remove_empty_vals(df):
    """
    Filters out rows where 'text_info' is NaN or empty.
    """
    if len(df[~df['text_info'].notna()]) > 0:
        print('CHECK: this has empty strings, has been excluded from experiments ...')
        print(df[~df['text_info'].notna()])
        df = df[df['text_info'].notna()]
    return df


# ============================================================
# MAIN EXPERIMENT BLOCK
# ============================================================
if __name__ == '__main__' and '__file__' in globals():

    # -----------------------------------------------------------------
    # Argument parsing
    #   sys.argv[1] : comma‑separated GPU IDs (e.g., "0,1")
    #   sys.argv[2] : "1" if apply transfer learning (pre‑train), else "0"
    # -----------------------------------------------------------------
    if len(sys.argv) < 2:
        print('Please use : python CognoSpeak_LLM.py test [where test is the name of the test]')
        sys.exit()

    set_seed(42)

    data_dir = '../data/Cognitron/SORTLABELS/'
    cuda_ids = sys.argv[1].split(',')
    APPLY_TL = sys.argv[2]        # "1" = do pre‑training + fine‑tuning, "0" = fine‑tune from scratch

    if not isinstance(cuda_ids, list):
        print("Please input cuda ids as a list like: 0 or 1,3 etc. and make sure all the GPU IDs are correct.")
        sys.exit()

    # Set CUDA_VISIBLE_DEVICES environment variable
    cuda_ids.sort()
    os_cmd = get_os_cmd(cuda_ids)  # custom function from config
    try:
        exec(os_cmd)
    except:
        print("Please input cuda ids as a list like: 0 or 1,3 etc. and make sure all the GPU IDs are correct.")
        print('Setting CUDA_VISIBLE_DEVICES environment command:', os_cmd)
        sys.exit()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    BASE_DIR = '..'
    feat_path = BASE_DIR + '/data/Cognitron/SORTLABELS/feats/'
    results_path = BASE_DIR + '/data/Cognitron/SORTLABELS/results/'
    N_FOLDS = config_classifiers.N_FOLDS   # not used here (fixed train/test split)
    VERBOSE = 0                            # 0: silent, 1: loss only, 2: full metrics

    # Hyperparameters
    max_length = 512
    num_epochs = 20
    batch_size = 64

    # Question types (individual tasks + aggregated)
    all_q_lists = ['Q' + str(i) for i in range(1, 15)]
    l_q_types = all_q_lists  # will be extended with Memory_Task, Fluency_Task, etc. in loop

    # Classification modes
    l_class_ways = ['2-way', '3-way']

    # Models to try
    l_classes = ['BART', 'DistilBERT', 'RoBERTa']

    # Learning rates to try
    l_LR = [0.0001, 0.00005, 0.00001, 0.000005]

    # -----------------------------------------------------------------
    # Results dataframe – accumulates results across experiments
    # -----------------------------------------------------------------
    df_RESULTS = pd.DataFrame([], columns=[
        'ASR', 'Experiment', 'classifier', 'class_type', 'Learning_rate',
        'Question', 'F1-value', 'Precision', 'Recall', 'Accuracy',
        'Conf_Mat', 'AUC', 'Specificity', 'Sensitivity'
    ])

    result_out_name = results_path + 'Cognitron_LLM_seq_results__' + \
                      datetime.today().strftime('%Y_%m_%d') + '__' + \
                      datetime.today().strftime('%H_%M_%S') + '.csv'

    # -----------------------------------------------------------------
    # Load train and test dataframes (pre‑split)
    # -----------------------------------------------------------------
    df_TRAIN = pd.read_csv(data_dir + 'Cognitron_train.csv')
    df_TEST = pd.read_csv(data_dir + 'final_testset.csv')

    df_TRAIN.insert(len(df_TRAIN.columns), 'TR_TST', ['TRAIN'] * len(df_TRAIN))
    df_TEST.insert(len(df_TEST.columns), 'TR_TST', ['TEST'] * len(df_TEST))

    # Check for columns only in one set
    diff_list(df_TRAIN.columns, df_TEST.columns)

    df_meta_final = pd.concat([df_TRAIN, df_TEST], ignore_index=True, sort=False)

    # -----------------------------------------------------------------
    # LABEL GROUPS mapping (same as in previous scripts)
    # -----------------------------------------------------------------
    LABEL_GROUPS = {
        'FLAME_Gauss_memory_MOCA': 'labels_mem',
        'FLAME_Gauss_memory_NoMoCA': 'labels_mem',
        'Cogno_Gauss_memory_MOCA': 'labels_mem',
        'Cogno_Gauss_memory_NoMoCA': 'labels_mem',
        'Cogno_ROC_memory_MOCA': 'labels_mem',
        'Cogno_ROC_memory_NoMoCA': 'labels_mem',
        'Cogno_Z_memory_MOCA': 'labels_mem',
        'Cogno_Z_memory_NoMoCA': 'labels_mem',
        # ... (same for attention and exec)
        'FLAME_Gauss_attention_MOCA': 'labels_att',
        # ... (continues)
    }
    # Full list of experiments: BASE (original labels) + all calculated label sets
    list_given_tokens = ['BASE'] + list(LABEL_GROUPS.keys())

    # -----------------------------------------------------------------
    # ASR types loop
    # -----------------------------------------------------------------
    asr_list = ['Whisp_Med', 'W2V2', 'NeMo']

    for asr_type in asr_list:
        # Determine transcript directory
        if asr_type == 'W2V2':
            text_source_dir = ASR_trans_out_wav2vec2_16kHz
        elif asr_type == 'NeMo':
            text_source_dir = ASR_trans_out_nemo_16kHz
        elif asr_type == 'Whisp_Med':
            text_source_dir = ASR_trans_out_whp_med_44kHz

        # -----------------------------------------------------------------
        # Load / generate text features (transcripts) for this ASR engine
        # -----------------------------------------------------------------
        df_feat_name = feat_path + 'CognoSpeak_LLM_TEXT__' + asr_type + '.csv'
        if os.path.exists(df_feat_name):
            df_feat = pd.read_csv(df_feat_name, low_memory=False)
        else:
            # Build a new DataFrame with text info extracted from transcript files
            df_feat = pd.DataFrame([], columns=['dir_name', 'Q_type', 'text_info'])
            df_meta_final = df_meta_final.reset_index(drop=True)
            for ind in tqdm(df_meta_final.index):
                for q_type in l_q_types:
                    try:
                        # Locate transcript file (two possible naming conventions)
                        if len(df_meta_final['dir_name'][ind].split('_')) == 5:
                            a_txt = glob.glob(
                                text_source_dir + df_meta_final['dir_name'][ind] + '/' +
                                df_meta_final['dir_name'][ind].replace(df_meta_final['dir_name'][ind].split('_')[0]+'_', '') +
                                '*_' + q_type + '*.txt'
                            )[0]
                        elif len(df_meta_final['dir_name'][ind].split('_')) == 4:
                            a_txt = glob.glob(
                                text_source_dir + df_meta_final['dir_name'][ind] + '/' +
                                df_meta_final['dir_name'][ind] + '*_' + q_type + '*.txt'
                            )[0]
                        else:
                            print('Problem with dir name:', df_meta_final['dir_name'][ind])
                            sys.stdout.flush()
                            time.sleep(100000000)

                        # Parse transcript to extract patient speech
                        text_info = ''
                        for a_part in read_file(a_txt).split('\n'):
                            if a_part.strip():
                                txt_speech = a_part.split('\t')[-1].replace('Pat:', '').replace('(Buzzer sounds)', '').strip()
                                text_info += txt_speech
                    except:
                        text_info = ''

                    df_feat.loc[len(df_feat.index)] = [df_meta_final['dir_name'][ind], q_type, text_info]

            # Merge back metadata
            df_feat = df_feat.merge(df_meta_final, on='dir_name', how='inner')
            df_feat.to_csv(df_feat_name, index=False)

        print('Feature extraction done.')
        sys.stdout.flush()

        # -----------------------------------------------------------------
        # Nested loops over classification mode, model, learning rate, question, and label token
        # -----------------------------------------------------------------
        for a_class_type in l_class_ways:
            for class_name in l_classes:
                for learning_rate in l_LR:
                    for Q_2_consider in l_q_types + ['Memory_Task', 'Fluency_Task', 'Picture_Description', 'ALL']:

                        for given_token in list_given_tokens:
                            # Skip a specific combination if needed (original logic)
                            if given_token == 'Cogno_ROC_memory_NoMoCA':
                                continue

                            # ---- Apply the correct label mapping ----
                            if given_token == 'BASE':
                                if a_class_type == '2-way':
                                    num_classes = 2
                                    df_feat = prep_labels_2_WAY(df_feat)
                                else:
                                    num_classes = 3
                                    df_feat = prep_labels_3_WAY(df_feat)
                            else:
                                print(f"\n***** Experiment using: {given_token}")
                                label_col = given_token
                                new_label_name = LABEL_GROUPS[given_token]
                                if a_class_type == '2-way':
                                    num_classes = 2
                                    df_feat = prep_CALC_labels_2_WAY(df_feat, label_col, new_label_name)
                                else:
                                    num_classes = 3
                                    df_feat = prep_CALC_labels_3_WAY(df_feat, label_col, new_label_name)

                            print('\n----------------------')
                            print('Classifier:', class_name)
                            print('Learning rate:', learning_rate)
                            print('Question selected:', Q_2_consider)

                            save_Token = f"{given_token}_{Q_2_consider}_{class_name}_{max_length}_{batch_size}_{learning_rate}"

                            # -------------------------------------------------------------
                            # OPTIONAL: PRE‑TRAINING ON SELF‑SUPERVISED LABELS
                            # -------------------------------------------------------------
                            if APPLY_TL == '1':
                                # The pre‑training uses the 'FOLD_1' column that must exist in df_feat
                                # (populated by an earlier step not shown in this script).
                                df_pretrain = df_feat[df_feat['FOLD_1'] == 'PRETRAIN'].copy()
                                df_pretrain = df_pretrain.drop('labels', axis=1).reset_index(drop=True)
                                # Create binary labels: HC -> 0, others -> 1
                                LaBl_ls = []
                                for idx in df_pretrain.index:
                                    if df_pretrain['diagnosis'][idx] == 'HC':
                                        LaBl_ls.append(0)
                                    else:
                                        LaBl_ls.append(1)
                                df_pretrain['labels'] = LaBl_ls

                                pretrain_texts = list(df_pretrain.text_info)
                                pretrain_labels = [int(y) for y in list(df_pretrain.labels)]

                                # Class weights for pre‑training
                                weights = calc_class_weight(pretrain_labels)
                                weight_list = [weights[key] for key in sorted(weights.keys())]
                                weight_tensor = torch.FloatTensor(weight_list).to(device)

                                # Load model and tokenizer for pre‑training
                                if class_name == 'BART':
                                    model_id = "facebook/bart-base"
                                    tokenizer = BartTokenizerFast.from_pretrained(model_id)
                                    model = BartForSequenceClassification.from_pretrained(model_id, num_labels=num_classes)
                                elif class_name == 'RoBERTa':
                                    model_id = "roberta-base"
                                    tokenizer = RobertaTokenizerFast.from_pretrained(model_id)
                                    model = RobertaForSequenceClassification.from_pretrained(model_id, num_labels=num_classes)
                                elif class_name == 'DistilBERT':
                                    model_id = 'distilbert-base-uncased'
                                    tokenizer = DistilBertTokenizerFast.from_pretrained(model_id)
                                    model = DistilBertForSequenceClassification.from_pretrained(model_id, num_labels=num_classes)

                                model = nn.DataParallel(model)
                                model.to(device)

                                pretrain_dataset = TextClassificationDataset(pretrain_texts, pretrain_labels, tokenizer, max_length)
                                pretrain_dataloader = DataLoader(pretrain_dataset, batch_size=batch_size, shuffle=True)

                                optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
                                total_steps = len(pretrain_dataloader) * num_epochs
                                scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

                                for epoch in range(num_epochs):
                                    f1_val, pres_val, recall_val, report, m_loss, s_loss, probabilities = \
                                        train(model, pretrain_dataloader, optimizer, scheduler, device, weight_tensor)
                                    if VERBOSE == 2:
                                        print(f"Epoch {epoch+1}/{num_epochs} – Train F1: {f1_val:.2f}, Loss: {m_loss:.4f} ± {s_loss:.4f}")
                                    elif VERBOSE == 1:
                                        print(f"Epoch {epoch+1} – Mean Train loss: {m_loss:.4f}")

                                # Save pre‑trained model
                                model_save_name = results_path + 'models/' + save_Token + '__PRETRAIN.' + class_name
                                torch.save(model.state_dict(), model_save_name)

                            # -------------------------------------------------------------
                            # MAIN TRAINING / FINE‑TUNING ON TARGET LABELS
                            # -------------------------------------------------------------
                            # Remove unknown labels (-1)
                            df_feat = df_feat[df_feat.labels != -1]

                            # Split into train/test based on TR_TST column and task filter
                            if Q_2_consider == 'ALL':
                                df_train = df_feat[df_feat['TR_TST'] == 'TRAIN']
                                df_test = df_feat[df_feat['TR_TST'] == 'TEST']
                            elif Q_2_consider == 'Memory_Task':
                                df_train = df_feat[(df_feat['TR_TST'] == 'TRAIN') &
                                                   (df_feat.Q_type.isin(['Q4','Q5','Q6','Q7','Q8']))]
                                df_test = df_feat[(df_feat['TR_TST'] == 'TEST') &
                                                  (df_feat.Q_type.isin(['Q4','Q5','Q6','Q7','Q8']))]
                            elif Q_2_consider == 'Fluency_Task':
                                df_train = df_feat[(df_feat['TR_TST'] == 'TRAIN') &
                                                   (df_feat.Q_type.isin(['Q10','Q11']))]
                                df_test = df_feat[(df_feat['TR_TST'] == 'TEST') &
                                                  (df_feat.Q_type.isin(['Q10','Q11']))]
                            elif Q_2_consider == 'Picture_Description':
                                df_train = df_feat[(df_feat['TR_TST'] == 'TRAIN') &
                                                   (df_feat.Q_type.isin(['Q12','Q13']))]
                                df_test = df_feat[(df_feat['TR_TST'] == 'TEST') &
                                                  (df_feat.Q_type.isin(['Q12','Q13']))]
                            else:
                                df_train = df_feat[(df_feat['TR_TST'] == 'TRAIN') &
                                                   (df_feat.Q_type == Q_2_consider)]
                                df_test = df_feat[(df_feat['TR_TST'] == 'TEST') &
                                                  (df_feat.Q_type == Q_2_consider)]

                            # For non‑BASE experiments, ensure test set uses original labels
                            if given_token != 'BASE':
                                new_label_name = LABEL_GROUPS[given_token]
                                if 'labels' in df_train.columns:
                                    df_train = df_train.drop('labels', axis=1)
                                df_train = df_train.rename(columns={new_label_name: 'labels'})
                                if new_label_name in df_test.columns:
                                    df_test = df_test.drop(new_label_name, axis=1)
                                if a_class_type == '2-way':
                                    df_test = prep_labels_2_WAY(df_test)

                            df_train = remove_empty_vals(df_train)
                            df_test = remove_empty_vals(df_test)

                            print('Train label distribution:', find_values_counts(df_train.labels))
                            print('Test label distribution:', find_values_counts(df_test.labels))

                            train_texts = list(df_train.text_info)
                            train_labels = [int(y) for y in list(df_train.labels)]
                            val_texts = list(df_test.text_info)
                            val_labels = [int(y) for y in list(df_test.labels)]

                            # Compute class weights for the target task
                            weights = calc_class_weight(train_labels)
                            weight_list = [weights[i] for i in sorted(weights.keys())]
                            weight_tensor = torch.FloatTensor(weight_list).to(device)

                            # Instantiate the model again (could be re‑loaded if APPLY_TL)
                            if class_name == 'BART':
                                model_id = "facebook/bart-base"
                                tokenizer = BartTokenizerFast.from_pretrained(model_id)
                                model = BartForSequenceClassification.from_pretrained(model_id, num_labels=num_classes)
                            elif class_name == 'RoBERTa':
                                model_id = "roberta-base"
                                tokenizer = RobertaTokenizerFast.from_pretrained(model_id)
                                model = RobertaForSequenceClassification.from_pretrained(model_id, num_labels=num_classes)
                            elif class_name == 'DistilBERT':
                                model_id = 'distilbert-base-uncased'
                                tokenizer = DistilBertTokenizerFast.from_pretrained(model_id)
                                model = DistilBertForSequenceClassification.from_pretrained(model_id, num_labels=num_classes)

                            model = nn.DataParallel(model)
                            model.to(device)

                            train_dataset = TextClassificationDataset(train_texts, train_labels, tokenizer, max_length)
                            val_dataset = TextClassificationDataset(val_texts, val_labels, tokenizer, max_length)
                            train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
                            val_dataloader = DataLoader(val_dataset, batch_size=batch_size)

                            optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
                            total_steps = len(train_dataloader) * num_epochs
                            scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

                            # Load pre‑trained weights if requested
                            if APPLY_TL == '1':
                                model.load_state_dict(torch.load(model_save_name))

                            early_stopper = EarlyStopping(patience=3)

                            train_losses_mean = []
                            train_losses_std = []
                            val_losses_mean = []
                            val_losses_std = []

                            for epoch in range(num_epochs):
                                f1_val, pres_val, recall_val, report, m_loss, s_loss, _ = \
                                    train(model, train_dataloader, optimizer, scheduler, device, weight_tensor)
                                train_losses_mean.append(m_loss)
                                train_losses_std.append(s_loss)

                                f1_val, pres_val, recall_val, report, m_loss, s_loss, preds, probs = \
                                    evaluate(model, val_dataloader, device)
                                val_losses_mean.append(m_loss)
                                val_losses_std.append(s_loss)

                                if VERBOSE >= 1:
                                    print(f"Epoch {epoch+1} – Val F1: {f1_val:.2f}, Loss: {m_loss:.4f}")

                                if early_stopper.step(f1_val, model):
                                    print(f"Early stopping at epoch {epoch+1}")
                                    break

                            # -------------------------------------------------------------
                            # FINAL EVALUATION USING MAJORITY VOTING
                            # -------------------------------------------------------------
                            # Build dataframe with test predictions and true labels
                            df_final_test = df_test[['dir_name', 'labels']].copy()
                            df_final_test.insert(len(df_final_test.columns), 'pred_label', preds)
                            df_final_test.insert(len(df_final_test.columns), 'pred_proba', list(probs))
                            df_final_test = df_final_test.rename(columns={'dir_name': 'r_IDs'})

                            # Compute participant‑level metrics via majority voting
                            f1_val, pres_val, rec_val, acc, conf_val, AUC, specificity, sensitivity = \
                                majority_voting_pred_labels(df_final_test, a_class_type, 0)

                            print('F1-score:', round(f1_val, 2))
                            print('Precision:', round(pres_val, 2))
                            print('Recall:', round(rec_val, 2))
                            print('Accuracy:', round(acc, 2))
                            print('AUC:', round(AUC, 2))
                            print('Specificity:', round(specificity, 2))
                            print('Sensitivity:', round(sensitivity, 2))
                            print('Confusion Matrix:\n', conf_val)

                            # Save results to CSV
                            class_name_save_out = class_name + ('_TL' if APPLY_TL == '1' else '')
                            df_RESULTS.loc[len(df_RESULTS.index)] = [
                                asr_type, given_token, class_name_save_out, a_class_type,
                                learning_rate, Q_2_consider,
                                round(f1_val, 2), round(pres_val, 2), round(rec_val, 2),
                                round(acc, 2), conf_val, AUC,
                                round(specificity, 2), round(sensitivity, 2)
                            ]
                            df_RESULTS.to_csv(result_out_name, index=False)

    print('ALL EXPERIMENTS DONE')

    executionTime = (datetime.now() - startTime)
    current_time = datetime.now().strftime("%Y/%m/%d at %H:%M:%S")
    print('\nThe script completed at:', current_time)
    print('Execution time:', executionTime)