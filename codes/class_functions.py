#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Sep 15 12:11:44 2025

@author: madhupahar

Description:
    This script contains utility functions for deep learning experiments on the Cognitron dataset.
    It provides:
    - Cross-validation data splitting (normal and ID-based)
    - Generation of image-like feature tensors (stacked ComParE, NLP-BoW, TF-IDF)
    - Dataset creation for PyTorch
    - Several CNN architectures (ConvNeuralNet, CNNNet, Net)
    - LSTM classifier
    - Training and evaluation loops with macro F1, loss, etc.
    - Parallel feature extraction using openSMILE (eGeMAPSv02, ComParE_2016)
    - NLP feature extraction (BoW and TF-IDF) from ASR transcripts
    - Merging of multiple feature sets into a combined TEXT_AUDIO feature set
"""

# ============================================================
# IMPORTS
# ============================================================
from main import *                                   # Project-wide constants and functions (e.g., config, N_DIM, etc.)
import glob                                          # For pattern matching file paths
import math, librosa, opensmile                      # Audio processing and feature extraction
from tqdm import tqdm                                # Progress bars
from multiprocessing.pool import ThreadPool, Pool    # Parallel processing
from multiprocessing import cpu_count
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer  # NLP features
from sklearn.model_selection import StratifiedKFold, PredefinedSplit, GridSearchCV, RandomizedSearchCV
import torch
import torch.nn as nn
from torch.autograd import Variable
from torch.nn import Linear, ReLU, CrossEntropyLoss, Sequential, Conv2d, MaxPool2d, Module, Softmax, BatchNorm2d, Dropout
from torch.optim import Adam, SGD
from torch.utils.data import DataLoader
from datasets import Dataset                         # HuggingFace Datasets library
import torch.optim as optim


# ============================================================
# CROSS-VALIDATION DATA PREPARATION
# ============================================================

def prep_cross_val_data(df_train_test, df_pretrain, N_FOLDS, meta_csv_out):
    """
    Prepares a metadata CSV with nested cross-validation fold assignments.
    For each fold, a 'FOLD_<i>' column is added indicating TRAIN or TEST.
    If a df_pretrain DataFrame is provided, its rows are labeled as PRETRAIN for all folds.

    Parameters:
    df_train_test : pd.DataFrame
        Data with known labels (not -1).
    df_pretrain : pd.DataFrame or int (0 if no pre-training data)
        Data with unknown labels (labels == -1) used for pre-training only.
    N_FOLDS : int
        Number of stratified folds.
    meta_csv_out : str
        Path to save the resulting CSV.

    Returns:
    pd.DataFrame with added FOLD_* columns.
    """
    df_train_test = df_train_test.reset_index(drop=True)

    X = list(df_train_test.dir_name)
    y = list(df_train_test.labels)

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True)
    print(skf)
    for i, (train_index, test_index) in enumerate(skf.split(X, y)):
        print(f"Fold {i}:")
        print(f"  Train: index={train_index}")
        print(f"  Test:  index={test_index}")

        # Create a column with TRAIN or TEST for each row
        skf_labels = ['TRAIN' if idx in train_index else 'TEST' for idx in range(len(df_train_test))]
        df_train_test.insert(len(df_train_test.columns), 'FOLD_' + str(i + 1), skf_labels)

    # If pretraining data exists, label it as PRETRAIN for all folds
    if df_pretrain != 0:
        df_pretrain = df_pretrain.reset_index(drop=True)
        for i in range(N_FOLDS):
            df_pretrain.insert(len(df_pretrain.columns), 'FOLD_' + str(i + 1), ['PRETRAIN'] * len(df_pretrain))
        df_meta_final_2_way = pd.concat([df_train_test, df_pretrain], ignore_index=True, sort=False)
    else:
        df_meta_final_2_way = df_train_test.copy()

    df_meta_final_2_way.to_csv(meta_csv_out, index=False)
    return df_meta_final_2_way


def prep_cross_val_data_ID_based(df_train_test, df_pretrain, N_FOLDS, meta_csv_out):
    """
    Similar to prep_cross_val_data but splitting is done at the participant (research_ID) level.
    This prevents the same participant's tasks from appearing in both train and test splits.

    Parameters:
    df_train_test : pd.DataFrame
        Data with known labels, must contain 'research_ID'.
    df_pretrain : pd.DataFrame or int
        Pre-training data with unknown labels.
    N_FOLDS : int
        Number of stratified folds.
    meta_csv_out : str
        Path to save the resulting CSV.

    Returns:
    pd.DataFrame with fold assignments merged back into the original dataframe.
    """
    df_train_test = df_train_test.reset_index(drop=True)

    # Keep only one row per research_ID to create the fold assignment
    df_temp = df_train_test.drop_duplicates(subset="research_ID", keep='first').reset_index(drop=True)

    X = list(df_temp.research_ID)
    y = list(df_temp.labels)

    df_temp = df_temp[['research_ID']]  # only keep the ID

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True)
    print(skf)
    for i, (train_index, test_index) in enumerate(skf.split(X, y)):
        print(f"Fold {i}:")
        print(f"  Train: index={train_index}")
        print(f"  Test:  index={test_index}")

        skf_labels = ['TRAIN' if idx in train_index else 'TEST' for idx in range(len(df_temp))]
        df_temp.insert(len(df_temp.columns), 'FOLD_' + str(i + 1), skf_labels)

    if df_pretrain != 0:
        df_pretrain = df_pretrain.reset_index(drop=True)
        for i in range(N_FOLDS):
            df_pretrain.insert(len(df_pretrain.columns), 'FOLD_' + str(i + 1), ['PRETRAIN'] * len(df_pretrain))
        df_meta_final_2_way = pd.concat([df_temp, df_pretrain], ignore_index=True, sort=False)
    else:
        df_meta_final_2_way = df_temp.copy()

    # Merge the fold assignments back with the full dataframe (all tasks for each ID)
    df_meta_final_2_way = df_train_test.merge(df_temp, on='research_ID', how='inner')
    df_meta_final_2_way.to_csv(meta_csv_out, index=False)
    return df_meta_final_2_way


# ============================================================
# FEATURE TENSOR GENERATION FOR CNN MODELS
# ============================================================

def gen_X_y_images(df):
    """
    Converts a dataframe of feature vectors into 2D image-like tensors by stacking
    normalised ComParE, NLP-BoW, and TF-IDF features and padding with zeros to form
    an N_DIM x N_DIM array.

    Parameters:
    df : pd.DataFrame
        Contains columns for ComParE_2016_feat_names, NLP_BoW_feat_names, TF_IDF_feat_names, and 'labels'.

    Returns:
    X_vals : np.ndarray of shape (n_samples, N_DIM, N_DIM)
    y_vals : np.ndarray of labels as integers
    """
    df = df.reset_index(drop=True)

    X_vals = []
    y_vals = []

    for ind in df.index:
        # Extract and normalise each feature group
        norm_mat_ComParE = normalise_array(np.array(df[ComParE_2016_feat_names].loc[ind]))
        norm_mat_NLPBoW = normalise_array(np.array(df[NLP_BoW_feat_names].loc[ind]))
        norm_mat_TFIDF = normalise_array(np.array(df[TF_IDF_feat_names].loc[ind]))

        # Concatenate horizontally and pad to a square shape
        norm_mat_ALL = np.hstack((norm_mat_ComParE, norm_mat_NLPBoW, norm_mat_TFIDF, to_fill_zeros))
        norm_mat_ALL = norm_mat_ALL.reshape(1, N_DIM, N_DIM)

        X_vals.append(norm_mat_ALL)
        y_vals.append(df['labels'][ind])

    X_vals = np.float32(np.array(X_vals).reshape(len(df), N_DIM, N_DIM))
    y_vals = np.float32(np.array(y_vals).astype(int))

    return X_vals, y_vals


def gen_datadict(df):
    """
    Creates a HuggingFace Dataset from the dataframe's features, returning a Dataset object.
    The transformation to image-like tensors is identical to gen_X_y_images.

    Parameters:
    df : pd.DataFrame

    Returns:
    Dataset object with 'images' and 'labels' fields.
    """
    df = df.reset_index(drop=True)

    X_vals = []
    y_vals = []

    for ind in df.index:
        norm_mat_ComParE = normalise_array(np.array(df[ComParE_2016_feat_names].loc[ind]))
        norm_mat_NLPBoW = normalise_array(np.array(df[NLP_BoW_feat_names].loc[ind]))
        norm_mat_TFIDF = normalise_array(np.array(df[TF_IDF_feat_names].loc[ind]))
        norm_mat_ALL = np.hstack((norm_mat_ComParE, norm_mat_NLPBoW, norm_mat_TFIDF, to_fill_zeros))
        norm_mat_ALL = norm_mat_ALL.reshape(1, N_DIM, N_DIM)
        X_vals.append(norm_mat_ALL)
        y_vals.append(df['labels'][ind])

    data_dict = {}
    data_dict['images'] = X_vals
    data_dict['labels'] = y_vals

    return Dataset.from_dict(data_dict)


# ============================================================
# CNN MODEL DEFINITIONS
# ============================================================

class ConvNeuralNet(nn.Module):
    """
    A simple CNN with one convolutional layer, max‑pooling, dropout, and two fully connected layers.
    Input: 1 x N_DIM x N_DIM (grayscale-like)
    """
    def __init__(self, num_classes):
        super(ConvNeuralNet, self).__init__()
        self.conv_layer1 = nn.Conv2d(in_channels=1, out_channels=64, kernel_size=1)
        self.max_pool1 = nn.MaxPool2d(kernel_size=1, stride=1)
        self.dropout = nn.Dropout(0.2)
        # The size after conv+pool is 64 x N_DIM x N_DIM → flattened size = 64 * N_DIM * N_DIM
        self.fc1 = nn.Linear(1048576, 16)   # Hardcoded for N_DIM=128
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(16, num_classes)

    def forward(self, x):
        out = self.conv_layer1(x)
        out = self.max_pool1(out)
        out = self.dropout(out)
        out = out.reshape(out.size(0), -1)
        out = self.fc1(out)
        out = self.relu1(out)
        out = self.fc2(out)
        return out


class CNNNet(torch.nn.Module):
    """
    A deeper CNN architecture inspired by EEG / time‑frequency processing.
    Three sequential blocks with conv, batch norm, ReLU, and max pooling, followed by a dense classifier.
    Designed for an input of shape (batch, 1, channels, samples).
    """
    def __init__(self, channels=19, samples=1000.0, outputs=4):
        super(CNNNet, self).__init__()
        # Block 1
        self.seq1 = torch.nn.Sequential(
            torch.nn.Conv2d(1, 32, kernel_size=(1, 20), stride=1),
            torch.nn.Conv2d(32, 32, kernel_size=(3, 1), stride=1),
            torch.nn.BatchNorm2d(32, eps=0.001, momentum=0.99),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(kernel_size=[1, 5], stride=[1, 2])
        )
        samples = (samples - 20) + 1
        samples = (samples - 1) + 1
        channels = channels - 3 + 1
        samples = math.floor((samples - 5) / 2 + 1)

        # Block 2
        self.seq2 = torch.nn.Sequential(
            torch.nn.Conv2d(32, 64, kernel_size=(1, 20)),
            torch.nn.BatchNorm2d(64, eps=0.001, momentum=0.99),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(kernel_size=[1, 7], stride=[1, 2])
        )
        samples = (samples - 20) + 1
        samples = math.floor((samples - 7) / 2 + 1)

        # Block 3
        self.seq3 = torch.nn.Sequential(
            torch.nn.Conv2d(64, 64, kernel_size=(1, 10)),
            torch.nn.BatchNorm2d(64, eps=0.001, momentum=0.99),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(kernel_size=[1, 5], stride=[1, 2])
        )
        samples = (samples - 10) + 1
        samples = math.floor((samples - 5) / 2 + 1)

        # Fully connected layers
        self.fc = torch.nn.Sequential(
            torch.nn.Dropout1d(p=0.5),
            torch.nn.Linear(channels * 64 * samples, 32),
            torch.nn.BatchNorm1d(32, eps=0.001, momentum=0.99),
            torch.nn.ReLU(),
            torch.nn.Dropout1d(p=0.3),
            torch.nn.Linear(32, outputs),
            torch.nn.Softmax()
        )

    def forward(self, x):
        x = self.seq1(x)
        x = self.seq2(x)
        x = self.seq3(x)
        x = torch.flatten(x, 1, -1)
        x = self.fc(x)
        return x


class Net(Module):
    """
    A compact CNN with two conv-bn-relu-maxpool blocks and a linear classifier.
    Input: 1 x 64 x 64 (hardcoded)
    """
    def __init__(self):
        super(Net, self).__init__()
        self.cnn_layers = Sequential(
            Conv2d(1, 4, kernel_size=3, stride=1, padding=1),
            BatchNorm2d(4),
            ReLU(inplace=True),
            MaxPool2d(kernel_size=2, stride=2),
            Conv2d(4, 4, kernel_size=3, stride=1, padding=1),
            BatchNorm2d(4),
            ReLU(inplace=True),
            MaxPool2d(kernel_size=2, stride=2),
        )
        self.linear_layers = Sequential(
            Linear(4 * 32 * 32, 2)   # After two 2x2 poolings, size is 16x16 if input is 64x64; error in comment, but kept as original
        )

    def forward(self, x):
        x = self.cnn_layers(x)
        x = x.view(x.size(0), -1)
        x = self.linear_layers(x)
        return x


# ============================================================
# TRAINING AND EVALUATION LOOPS
# ============================================================

def train(model, data_loader, optimizer, device):
    """
    One epoch of training. Returns macro F1 metrics, average loss, and loss std.

    Parameters:
    model : torch.nn.Module
    data_loader : DataLoader
    optimizer : torch.optim
    device : torch.device

    Returns:
    Tuple: (metrics_dict, mean_loss, std_loss)
    """
    model.train()
    predictions = []
    actual_labels = []
    lossess = []

    for batch in data_loader:
        optimizer.zero_grad()
        x_vals = Variable(batch[0]).to(device)
        labels = Variable(batch[1]).to(device)
        outputs = model(x_vals)

        labels = torch.as_tensor(labels, dtype=torch.long)
        loss = nn.CrossEntropyLoss(weight=weight_tensor)(outputs, labels).to(device)  # weight_tensor must be defined globally
        loss.backward()
        lossess.append(loss.cpu().tolist())
        optimizer.step()

        _, preds = torch.max(outputs, dim=1)
        predictions.extend(preds.cpu().tolist())
        actual_labels.extend(labels.cpu().tolist())

    return calc_metrics(actual_labels, predictions, avg='macro'), np.mean(lossess), np.std(lossess)


def evaluate(model, data_loader, device):
    """
    Evaluates the model on a dataset. Returns macro F1 metrics, loss stats, predictions, and probabilities.

    Parameters:
    model : torch.nn.Module
    data_loader : DataLoader
    device : torch.device

    Returns:
    Tuple: (metrics_dict, mean_loss, std_loss, predictions_list, probabilities_list)
    """
    model.eval()
    predictions = []
    actual_labels = []
    lossess = []
    probabs = []

    with torch.no_grad():
        for batch in data_loader:
            x_vals = Variable(batch[0]).to(device)
            labels = Variable(batch[1]).to(device)
            outputs = model(x_vals)

            labels = torch.as_tensor(labels, dtype=torch.long)
            loss = nn.CrossEntropyLoss()(outputs, labels)
            lossess.append(loss.cpu().tolist())

            _, preds = torch.max(outputs, dim=1)
            probs = torch.softmax(outputs, dim=1)[:, 1]
            predictions.extend(preds.cpu().tolist())
            probabs.extend(probs.cpu().tolist())
            actual_labels.extend(labels.cpu().tolist())

    return calc_metrics(actual_labels, predictions, avg='macro'), np.mean(lossess), np.std(lossess), predictions, probabs


# ============================================================
# LSTM CLASSIFIER
# ============================================================

class LSTMClassifier(nn.Module):
    """
    A unidirectional LSTM followed by a linear layer for classification.

    Parameters:
    input_size : int
    hidden_size : int
    num_layers : int
    output_size : int
    """
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(LSTMClassifier, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])   # take the last timestep
        return out


# ============================================================
# FEATURE EXTRACTION UTILITIES
# ============================================================

def do_extract_opnesmile(args):
    """
    Worker function for parallel openSMILE feature extraction.
    Extracts features for a single participant across all question types.

    Parameters:
    args : tuple
        (ind, smile, fT_avg, l_q_types, df_meta_final, audio_source_dir)

    Returns:
    pd.DataFrame with columns ['dir_name', 'Q_type'] + smile.feature_names,
    possibly with extra 'bin_no' for frame‑level features.
    """
    ind, smile, fT_avg, l_q_types, df_meta_final, audio_source_dir = args

    # Initialise temporary dataframe for this participant
    df_temp_feat = pd.DataFrame([], columns=['dir_name', 'Q_type'] + smile.feature_names)
    if 'EACH_FRAME__' in fT_avg:
        df_temp_feat.insert(2, 'bin_no', '')
        FEAT_AVG_LEN = int(fT_avg.split('__')[-1])

    for q_type in l_q_types:
        # Skip aggregated task types
        if q_type in ['Memory_Task', 'Fluency_Task', 'Picture_Description', 'ALL']:
            continue

        # Parse the audio file path based on dir_name format
        if len(df_meta_final['dir_name'][ind].split('_')) == 5:
            an_audio = glob.glob(
                audio_source_dir + df_meta_final['dir_name'][ind] + '/' +
                df_meta_final['dir_name'][ind].replace(df_meta_final['dir_name'][ind].split('_')[0] + '_', '') +
                '*_' + q_type + '*.wav'
            )[0]
        elif len(df_meta_final['dir_name'][ind].split('_')) == 4:
            an_audio = glob.glob(
                audio_source_dir + df_meta_final['dir_name'][ind] + '/' +
                df_meta_final['dir_name'][ind] + '*_' + q_type + '*.wav'
            )[0]
        else:
            print('There is something wrong with the dir name:', df_meta_final['dir_name'][ind])
            sys.stdout.flush()
            sys.exit(0)

        sig, sampl_rate = librosa.load(an_audio, sr=None)

        if fT_avg == 'ENTIRE_AUDIO':
            df_os_feat = smile.process_signal(sig, sampl_rate).reset_index(drop=True)
            df_os_feat.insert(0, 'dir_name', df_meta_final['dir_name'][ind])
            df_os_feat.insert(1, 'Q_type', q_type)
            df_temp_feat = pd.concat([df_temp_feat, df_os_feat], ignore_index=True, sort=False)
        else:
            samle_LEN = FEAT_AVG_LEN * sampl_rate
            for i in range(math.ceil(len(sig) / samle_LEN)):
                sig_part = sig[i * samle_LEN : (i + 1) * samle_LEN]
                df_os_feat = smile.process_signal(sig_part, sampl_rate).reset_index(drop=True)
                df_os_feat.insert(0, 'dir_name', df_meta_final['dir_name'][ind])
                df_os_feat.insert(1, 'Q_type', q_type)
                df_os_feat.insert(2, 'bin_no', i)
                df_temp_feat = pd.concat([df_temp_feat, df_os_feat], ignore_index=True, sort=False)

    return df_temp_feat


def get_feature_name(df_feat, openSmile_feat):
    """
    Returns a list of feature column names based on the feature type.
    For openSMILE features (ComParE_2016, eGeMAPSv02), returns the names from the openSMILE object.
    For NLP-BoW, returns columns starting with 'BoW_f__'.
    For TF-IDF, columns starting with 'TFIDF_f__'.
    For TEXT_AUDIO, returns all columns except 'dir_name' and 'Q_type'.

    Parameters:
    df_feat : pd.DataFrame
    openSmile_feat : str

    Returns:
    list of feature names
    """
    if openSmile_feat == 'ComParE_2016' or openSmile_feat == 'eGeMAPSv02':
        smile = opensmile.Smile(
            feature_set=opensmile.FeatureSet.ComParE_2016 if openSmile_feat == 'ComParE_2016' else opensmile.FeatureSet.eGeMAPSv02,
            feature_level=opensmile.FeatureLevel.Functionals,
        )
        feat_names = list(smile.feature_names)
    elif openSmile_feat == 'NLP-BoW':
        feat_names = [x for x in df_feat.columns if x.startswith('BoW_f__')]
    elif openSmile_feat == 'TF-IDF':
        feat_names = [x for x in df_feat.columns if x.startswith('TFIDF_f__')]
    elif openSmile_feat == 'TEXT_AUDIO':
        feat_names = diff_list(df_feat.columns, ['dir_name', 'Q_type'])
    return feat_names


def generate_features(df_meta_final, openSmile_feat, fT_avg, N_jobs, df_feat_name, l_q_types, audio_source_dir, text_source_dir):
    """
    Master function for generating feature CSV files.
    Depending on openSmile_feat, it either:
    - Extracts openSMILE acoustic features (parallelised)
    - Generates NLP bag-of-words or TF-IDF features from transcript files
    - Merges existing feature files to create a combined TEXT_AUDIO feature set

    The resulting dataframe is saved to df_feat_name.

    Parameters:
    df_meta_final : pd.DataFrame   - Metadata for all participants.
    openSmile_feat : str           - One of 'ComParE_2016', 'eGeMAPSv02', 'NLP-BoW', 'TF-IDF', 'TEXT_AUDIO'.
    fT_avg : str                   - 'ENTIRE_AUDIO' or 'EACH_FRAME__<sec>'.
    N_jobs : int                   - Number of parallel workers.
    df_feat_name : str             - Path to save the feature CSV.
    l_q_types : list               - List of question types (e.g., ['Q1', 'Q2', ...]).
    audio_source_dir : str         - Directory containing audio files.
    text_source_dir : str          - Directory containing transcript text files.

    Returns:
    Tuple (df_feat, feat_names)
    """
    if openSmile_feat == 'ComParE_2016' or openSmile_feat == 'eGeMAPSv02':
        # Initialise the openSMILE feature extractor
        smile = opensmile.Smile(
            feature_set=opensmile.FeatureSet.ComParE_2016 if openSmile_feat == 'ComParE_2016' else opensmile.FeatureSet.eGeMAPSv02,
            feature_level=opensmile.FeatureLevel.Functionals,
        )
        feat_names = list(smile.feature_names)

        # Empty dataframe to hold results
        df_feat = pd.DataFrame([], columns=['dir_name', 'Q_type'] + smile.feature_names)
        if 'EACH_FRAME__' in fT_avg:
            df_feat.insert(2, 'bin_no', '')

        df_meta_final = df_meta_final.reset_index(drop=True)

        # Prepare arguments for parallel processing
        inputs = zip(
            range(len(df_meta_final)),
            [smile] * len(df_meta_final),
            [fT_avg] * len(df_meta_final),
            [l_q_types] * len(df_meta_final),
            [df_meta_final] * len(df_meta_final),
            [audio_source_dir] * len(df_meta_final)
        )

        n_jobs = min(N_jobs, len(df_meta_final), cpu_count())
        print('n_jobs:', n_jobs)
        sys.stdout.flush()

        results = tqdm(Pool(n_jobs).imap_unordered(do_extract_opnesmile, inputs), total=len(df_meta_final))
        for result in results:
            df_feat = pd.concat([df_feat, result], ignore_index=True, sort=False)

        # Merge with metadata and save
        df_feat = df_feat.merge(df_meta_final, on='dir_name', how='inner')
        df_feat.to_csv(df_feat_name, index=False)

    elif openSmile_feat in ['NLP-BoW', 'TF-IDF']:
        corpus = []
        list_anyon_IDs = []
        list_q_type = []

        df_meta_final = df_meta_final.reset_index(drop=True)
        for ind in tqdm(df_meta_final.index):
            for q_type in l_q_types:
                if q_type in ['Memory_Task', 'Fluency_Task', 'Picture_Description', 'ALL']:
                    continue

                # Locate transcript file
                if len(df_meta_final['dir_name'][ind].split('_')) == 5:
                    a_txt = glob.glob(
                        text_source_dir + df_meta_final['dir_name'][ind] + '/' +
                        df_meta_final['dir_name'][ind].replace(df_meta_final['dir_name'][ind].split('_')[0] + '_', '') +
                        '*_' + q_type + '*.txt'
                    )[0]
                elif len(df_meta_final['dir_name'][ind].split('_')) == 4:
                    a_txt = glob.glob(
                        text_source_dir + df_meta_final['dir_name'][ind] + '/' +
                        df_meta_final['dir_name'][ind] + '*_' + q_type + '*.txt'
                    )[0]
                else:
                    print('There is something wrong with the dir name:', df_meta_final['dir_name'][ind])
                    sys.stdout.flush()
                    time.sleep(100000000)

                # Parse the text content
                text_info = ''
                for a_part in read_file(a_txt).split('\n'):
                    if a_part.strip():
                        txt_speech = a_part.split('\t')[-1].replace('Pat:', '').replace('(Buzzer sounds)', '').strip()
                        text_info += txt_speech

                corpus.append(text_info)
                list_anyon_IDs.append(df_meta_final['dir_name'][ind])
                list_q_type.append(q_type)

        # Vectorize
        if openSmile_feat == 'NLP-BoW':
            vectorizer = CountVectorizer()
            X = vectorizer.fit_transform(corpus)
            feat_names = ['BoW_f__' + x for x in vectorizer.get_feature_names_out()]
        else:  # TF-IDF
            vectorizer = TfidfVectorizer()
            X = vectorizer.fit_transform(corpus)
            feat_names = ['TFIDF_f__' + x for x in vectorizer.get_feature_names_out()]

        # Build dataframe
        df_feat = pd.DataFrame(X.toarray(), columns=feat_names)
        df_feat.insert(0, 'dir_name', list_anyon_IDs)
        df_feat.insert(1, 'Q_type', list_q_type)
        df_feat.insert(2, 'text_info', corpus)
        df_feat = df_feat.merge(df_meta_final, on='dir_name', how='inner')
        df_feat.to_csv(df_feat_name, index=False)

    elif openSmile_feat == 'TEXT_AUDIO':
        # Combine four precomputed feature sets into one big dataframe
        feat_names = []
        feature_files = {
            'eGeMAPSv02': df_feat_name.replace('TEXT_AUDIO', 'eGeMAPSv02'),
            'ComParE_2016': df_feat_name.replace('TEXT_AUDIO', 'ComParE_2016'),
            'NLP-BoW': df_feat_name.replace('TEXT_AUDIO', 'NLP-BoW'),
            'TF-IDF': df_feat_name.replace('TEXT_AUDIO', 'TF-IDF')
        }
        # Read each and keep only feature columns + identifiers
        dfs = {}
        feat_names_dict = {}
        for key, path in feature_files.items():
            dfs[key] = pd.read_csv(path, low_memory=False)
            feat_names_dict[key] = get_feature_name(dfs[key], key)
            dfs[key] = dfs[key][['dir_name', 'Q_type'] + feat_names_dict[key]]

        # Merge all into one dataframe
        df_feat = dfs['eGeMAPSv02'].merge(dfs['ComParE_2016'], on=['dir_name', 'Q_type'], how='inner') \
                                   .merge(dfs['NLP-BoW'], on=['dir_name', 'Q_type'], how='inner') \
                                   .merge(dfs['TF-IDF'], on=['dir_name', 'Q_type'], how='inner')
        df_feat.to_csv(df_feat_name, index=False)

        feat_names = (feat_names_dict['eGeMAPSv02'] + feat_names_dict['ComParE_2016'] +
                      feat_names_dict['NLP-BoW'] + feat_names_dict['TF-IDF'])

    return df_feat, feat_names