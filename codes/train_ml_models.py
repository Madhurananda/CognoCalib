# -*- coding: utf-8 -*-
"""
Created on Wed Mar 20 14:12:16 2024

@author: Madhurananda Pahar

Description:
    This script trains and evaluates several classifiers (Logistic Regression, SVM, MLP, etc.)
    on the Cognitron dataset for cognitive impairment classification.
    
    It supports:
    - Multiple label sets (base diagnosis, calculated labels from memory/attention/executive function)
    - 2-way (Dementia vs HC) and 3-way (Dementia vs MCI vs HC) classification
    - Different acoustic and textual feature sets (eGeMAPSv02, ComParE_2016, NLP-BoW, TF-IDF)
    - Feature averaging types (entire audio or each frame)
    - Multiple ASR engine transcripts (Whisper, wav2vec2, NeMo)
    
    The script uses a predefined train/test split and performs majority voting
    across all available tasks/questions for each participant to produce final predictions.
    Results are saved incrementally to a CSV file.
"""

# ============================================================
# IMPORTS
# ============================================================
from config import *                               # Project-specific configuration (paths, constants like NO_EXIST_STR, DEM_CAT, etc.)
import matplotlib.pyplot as plt
from scipy import stats
from tqdm import tqdm
import statistics
import numpy as np
import random
from cognitron_data_prep import *                 # Custom data preparation utilities (e.g., prep_labels_2_WAY, prep_labels_3_WAY)
from class_functions import *                     # Custom class functions (e.g., get_all_data_info, majority_voting_pred_labels, etc.)
import config_classifiers                         # Configuration for classifiers (e.g., CV_SCORER, N_FOLDS)
import classifiers                                # Custom classifier training functions (cv_param_estimation_LR, etc.)

# Scikit-learn metrics
from sklearn.metrics import cohen_kappa_score, make_scorer, accuracy_score
from sklearn.preprocessing import binarize, scale, robust_scale
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold, PredefinedSplit, GridSearchCV, RandomizedSearchCV
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.svm import SVR, SVC, LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.multiclass import OutputCodeClassifier, OneVsOneClassifier, OneVsRestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn import linear_model
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline

# Suppress warnings for cleaner output
import warnings
warnings.filterwarnings("ignore")


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def prep_CALC_labels_2_WAY(df_metadata, calc_diag, calc_lbl):
    """
    Converts a calculated diagnosis column into binary labels for 2-way classification:
    HC -> 0, MCI and all dementia categories -> 1, unknown -> -1.
    
    Parameters:
    df_metadata : pd.DataFrame
        Dataframe containing the calculated diagnosis column.
    calc_diag : str
        Column name of the calculated diagnosis (e.g., 'CALC_DIAG_MEMORY').
    calc_lbl : str
        Name for the new label column (e.g., 'labels_mem').
    
    Returns:
    pd.DataFrame with the new label column added.
    """
    if calc_lbl in df_metadata.columns:
        df_metadata = df_metadata.drop([calc_lbl], axis=1)
    
    df_meta_final = df_metadata.reset_index(drop=True)
    df_meta_final[calc_lbl] = df_meta_final[calc_diag]
    
    df_meta_final.loc[df_meta_final[calc_lbl] == 'HC', calc_lbl] = 0
    df_meta_final.loc[df_meta_final[calc_lbl] == 'MCI', calc_lbl] = 1
    
    for a_cat in DEM_CAT:
        df_meta_final.loc[df_meta_final[calc_lbl] == a_cat, calc_lbl] = 1
    
    for a_cat in UNKN_CAT:
        df_meta_final.loc[df_meta_final[calc_lbl] == a_cat, calc_lbl] = -1
    
    return df_meta_final


def prep_CALC_labels_3_WAY(df_metadata, calc_diag, calc_lbl):
    """
    Converts a calculated diagnosis column into ternary labels for 3-way classification:
    HC -> 0, MCI -> 1, dementia categories -> 2, unknown -> -1.
    
    Parameters:
    df_metadata : pd.DataFrame
        Dataframe containing the calculated diagnosis column.
    calc_diag : str
        Column name of the calculated diagnosis.
    calc_lbl : str
        Name for the new label column.
    
    Returns:
    pd.DataFrame with the new label column added.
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


def get_local_data_info(df):
    """
    Prints summary statistics (from get_all_data_info) for each unique label in the dataframe.
    """
    for a_lbL in list(set(df.labels)):
        get_all_data_info(df[df.labels == a_lbL], 'Label: ' + str(a_lbL))


def get_local_data_info_ALL(df):
    """
    Prints summary statistics for the entire dataframe.
    """
    get_all_data_info(df, 'Label: ALL')


def rename_df_cols_local(df):
    """
    Renames diagnosis-related columns to shorter, more convenient names for downstream analysis.
    """
    new_names = {
        'ORI_DIAGNOSIS': 'ORIGINAL',
        'CALC_DIAG_MEMORY': 'MEM_1',
        'CALC_DIAG_ACCURACY': 'ATTEN_1',
        'CALC_DIAG_EXEC': 'EXEC_1',
        '2_CALC_DIAG_MEMORY': 'MEM_2',
        '2_CALC_DIAG_ACCURACY': 'ATTEN_2',
        '2_CALC_DIAG_EXEC': 'EXEC_2'
    }
    df = df.rename(columns=new_names)
    return df


# ============================================================
# MAIN EXPERIMENT BLOCK
# ============================================================

if __name__ == '__main__' and '__file__' in globals():

    startTime = datetime.now()

    # Path to preprocessed train/test splits
    data_dir = '../data/Cognitron/SORTLABELS/'
    
    # Load the train and test datasets
    df_TRAIN = pd.read_csv(data_dir + 'Cognitron_train.csv')
    df_TEST = pd.read_csv(data_dir + 'final_testset.csv')

    # (Optional) Data exploration and demographic analysis – commented out for brevity.
    # Uncomment to view label distributions and ethnic composition.
    # get_local_data_info(df_TRAIN)
    # get_local_data_info(df_TEST)
    # get_local_data_info_ALL(pd.concat([df_TRAIN, df_TEST], ignore_index=True, sort=False))

    # -------------------------------------------------------------------------
    # Add a column to distinguish train vs test, then merge for unified feature extraction
    # -------------------------------------------------------------------------
    df_TRAIN.insert(len(df_TRAIN.columns), 'TR_TST', ['TRAIN'] * len(df_TRAIN))
    df_TEST.insert(len(df_TEST.columns), 'TR_TST', ['TEST'] * len(df_TEST))

    # Check for column differences (debugging utility)
    diff_list(df_TRAIN.columns, df_TEST.columns)

    # Combine train and test into one dataframe for feature generation
    df_meta_final = pd.concat([df_TRAIN, df_TEST], ignore_index=True, sort=False)

    # (Optional) Subsampling for quick testing – commented out
    # df_TRAIN = df_TRAIN[:50]
    # df_TEST = df_TEST[:50]

    # -------------------------------------------------------------------------
    # Experiment setup: number of parallel jobs (passed via command line)
    # -------------------------------------------------------------------------
    N_jobs = int(sys.argv[1])

    # Classifier and CV settings from config
    CV_SCORER = config_classifiers.CV_SCORER
    N_FOLDS = config_classifiers.N_FOLDS

    BASE_DIR = '..'  # Base directory relative to this script

    feat_path = BASE_DIR + '/data/Cognitron/SORTLABELS/feats/'
    results_path = BASE_DIR + '/data/Cognitron/SORTLABELS/results/'

    # -------------------------------------------------------------------------
    # Define task/question groups for feature extraction and classification
    # -------------------------------------------------------------------------
    all_q_lists = ['Q' + str(i) for i in range(1, 15)]

    # Paths to audio and transcript sources (different ASR engines)
    audio_source_dir = BASE_DIR + '/data/FINAL_EXTRACTED_AUDIO/'

    # List of task types to consider (individual questions, plus aggregated tasks)
    l_q_types = all_q_lists  # start with all individual questions; later add Memory_Task etc.

    # -------------------------------------------------------------------------
    # Classifier indices (as defined in the original script):
    # 1 = LR, 2 = KNN, 3 = SVC, 4 = MLP (sklearn), 5 = MLP_TF, 6 = TF_CNN, 8 = Bi_LSTM
    # Here we only run LR and MLP.
    # -------------------------------------------------------------------------
    class_idx_lists = [1, 4]

    # -------------------------------------------------------------------------
    # Feature sets to use
    # -------------------------------------------------------------------------
    l_feat_types = ['eGeMAPSv02', 'ComParE_2016', 'NLP-BoW', 'TF-IDF']

    # How to aggregate frame-level features: only whole audio ('ENTIRE_AUDIO') is used
    L_l_feat_types = ['ENTIRE_AUDIO']

    # Classification modes: 2-way (Dementia vs HC) and 3-way (Dementia vs MCI vs HC)
    l_class_ways = ['2-way', '3-way']

    # Training modes: 'simple' uses default hyperparameters, 'grid' does grid search (not used here)
    list_class_type = ['simple']

    # ASR transcript types to loop over
    asr_list = ['Whisp_Med', 'W2V2', 'NeMo']

    # ========================================================================
    # RESULTS DATAFRAME: stores all evaluation metrics
    # ========================================================================
    df_RESULTS = pd.DataFrame([], columns=[
        'ASR', 'Experiment', 'classifier', 'Question', 'model_train',
        'feature', 'feat_avg_type', 'class_type', 'avg_feat',
        'F1-value', 'Precision', 'Recall', 'Accuracy', 'Conf_Mat', 'AUC',
        'Specificity', 'Sensitivity'
    ])

    # Timestamped results file
    result_out_name = results_path + 'Cognitron_SORTLABELS__stan_class_results__' + \
                      datetime.today().strftime('%Y_%m_%d') + '__' + \
                      datetime.today().strftime('%H_%M_%S') + '.csv'

    # ========================================================================
    # LABEL GROUPS: map each calculated label column to a short name for grouping
    # ========================================================================
    LABEL_GROUPS = {
        # MEMORY
        'FLAME_Gauss_memory_MOCA': 'labels_mem',
        'FLAME_Gauss_memory_NoMoCA': 'labels_mem',
        'Cogno_Gauss_memory_MOCA': 'labels_mem',
        'Cogno_Gauss_memory_NoMoCA': 'labels_mem',
        'Cogno_ROC_memory_MOCA': 'labels_mem',
        'Cogno_ROC_memory_NoMoCA': 'labels_mem',
        'Cogno_Z_memory_MOCA': 'labels_mem',
        'Cogno_Z_memory_NoMoCA': 'labels_mem',
        # ATTENTION
        'FLAME_Gauss_attention_MOCA': 'labels_att',
        'FLAME_Gauss_attention_NoMoCA': 'labels_att',
        'Cogno_Gauss_attention_MOCA': 'labels_att',
        'Cogno_Gauss_attention_NoMoCA': 'labels_att',
        'Cogno_ROC_attention_MOCA': 'labels_att',
        'Cogno_ROC_attention_NoMoCA': 'labels_att',
        'Cogno_Z_attention_MOCA': 'labels_att',
        'Cogno_Z_attention_NoMoCA': 'labels_att',
        # EXEC
        'FLAME_Gauss_exec_MOCA': 'labels_exec',
        'FLAME_Gauss_exec_NoMoCA': 'labels_exec',
        'Cogno_Gauss_exec_MOCA': 'labels_exec',
        'Cogno_Gauss_exec_NoMoCA': 'labels_exec',
        'Cogno_ROC_exec_MOCA': 'labels_exec',
        'Cogno_ROC_exec_NoMoCA': 'labels_exec',
        'Cogno_Z_exec_MOCA': 'labels_exec',
        'Cogno_Z_exec_NoMoCA': 'labels_exec',
    }

    # List of experiments: 'BASE' (original labels) + all calculated label sets
    list_given_tokens = ['BASE'] + list(LABEL_GROUPS.keys())

    # ========================================================================
    # MAIN NESTED LOOPS OVER ASR, FEATURES, CLASSIFIERS, ETC.
    # ========================================================================
    for asr_type in asr_list:
        # Determine transcript directory based on ASR engine
        if asr_type == 'W2V2':
            text_source_dir = ASR_trans_out_wav2vec2_16kHz
        elif asr_type == 'NeMo':
            text_source_dir = ASR_trans_out_nemo_16kHz
        elif asr_type == 'Whisp_Med':
            text_source_dir = ASR_trans_out_whp_med_44kHz

        for a_class_type in l_class_ways:              # 2-way or 3-way classification
            for openSmile_feat in l_feat_types:         # Feature set
                for fT_avg in L_l_feat_types:           # Feature averaging type (only ENTIRE_AUDIO)

                    # Build filename for precomputed feature CSV (includes ASR type)
                    df_feat_name = feat_path + openSmile_feat + '_' + fT_avg + '_' + asr_type + '.csv'

                    # Load features if already computed; otherwise generate them
                    if os.path.exists(df_feat_name):
                        df_feat = pd.read_csv(df_feat_name, low_memory=False)
                        feat_names = get_feature_name(df_feat, openSmile_feat)
                    else:
                        if openSmile_feat == 'TEXT_AUDIO':
                            df_feat, feat_names = generate_features(
                                df_meta_final, openSmile_feat, fT_avg, N_jobs,
                                df_feat_name, l_q_types, audio_source_dir, text_source_dir
                            )
                        else:
                            df_feat, _ = generate_features(
                                df_meta_final, openSmile_feat, fT_avg, N_jobs,
                                df_feat_name, l_q_types, audio_source_dir, text_source_dir
                            )
                            feat_names = get_feature_name(df_feat, openSmile_feat)

                    # For TEXT_AUDIO, merge the features back with metadata
                    if openSmile_feat == 'TEXT_AUDIO':
                        df_feat = df_meta_final.merge(df_feat, on=['dir_name'], how='inner')

                    # Quick sanity checks
                    print('openSmile_feat:', openSmile_feat)
                    print('feature length:', len(feat_names))
                    print('Feature path:', df_feat_name)
                    sys.stdout.flush()

                    # Drop rows with NaN feature values
                    df_feat = df_feat.dropna(subset=feat_names, axis=0)

                    # Verify that the number of rows matches expectations (14 questions per participant)
                    expected_rows = df_meta_final.shape[0] * 14
                    if df_feat.shape[0] / 14 != df_meta_final.shape[0] and fT_avg == 'ENTIRE_AUDIO':
                        print("Warning: feature matrix size mismatch. Expected", expected_rows, "rows, got", df_feat.shape[0])
                        sys.stdout.flush()
                        # Optionally exit: sys.exit(0)
                    else:
                        print('Feature extraction complete for:', openSmile_feat)

                    # Keep a copy of the original features (before label modifications)
                    df_feat_ori = df_feat.copy()

                    # -------------------------------------------------------------------------
                    # Loop over tasks (individual questions and aggregated tasks)
                    # -------------------------------------------------------------------------
                    for Q_2_consider in l_q_types + ['Memory_Task', 'Fluency_Task', 'Picture_Description', 'ALL']:

                        for classifier_idx in class_idx_lists:
                            # Map classifier index to name
                            classifier_name = {1: 'LR', 2: 'KNN', 3: 'Linear_SVC', 4: 'MLP',
                                               5: 'MLP_TF', 6: 'TF_CNN', 8: 'Bi_LSTM'}[classifier_idx]

                            for class_type in list_class_type:

                                # For frame-level features, we may test both averaging and majority voting.
                                if 'EACH_FRAME__' in fT_avg:
                                    list_FEAT_BASED = [True, False]
                                else:
                                    list_FEAT_BASED = [False]

                                for FEAT_BASED in list_FEAT_BASED:

                                    for given_token in list_given_tokens:

                                        # ---- Apply the correct label mapping ----
                                        if given_token == 'BASE':
                                            if a_class_type == '2-way':
                                                df_feat = prep_labels_2_WAY(df_feat)
                                            else:
                                                df_feat = prep_labels_3_WAY(df_feat)
                                        else:
                                            print(f"\n***** Experiment using: {given_token}")
                                            label_col = given_token
                                            new_label_name = LABEL_GROUPS[given_token]
                                            if a_class_type == '2-way':
                                                df_feat = prep_CALC_labels_2_WAY(df_feat, label_col, new_label_name)
                                            else:
                                                df_feat = prep_CALC_labels_3_WAY(df_feat, label_col, new_label_name)

                                        # Remove unknown labels (-1) before training
                                        df_feat = df_feat[df_feat.labels != -1]

                                        # Print experiment info
                                        print('\n----------------------')
                                        print('Feature used:', openSmile_feat)
                                        print('Question selected:', Q_2_consider)
                                        print('Classifier:', classifier_name)
                                        print('Classification type:', a_class_type)
                                        print('Hyperparameter type:', class_type)
                                        print('Experiment:', given_token)
                                        if FEAT_BASED:
                                            print('Averaging features when necessary...')
                                        else:
                                            print('Using majority voting when necessary...')
                                        sys.stdout.flush()

                                        save_Token = f"{classifier_name}_{Q_2_consider}_{openSmile_feat}_{a_class_type}_{FEAT_BASED}"

                                        # -----------------------------------------------------------------
                                        # Split into train/test based on the TR_TST column and task filter
                                        # -----------------------------------------------------------------
                                        if Q_2_consider == 'ALL':
                                            df_train = df_feat[df_feat['TR_TST'] == 'TRAIN']
                                            df_test = df_feat[df_feat['TR_TST'] == 'TEST']
                                        elif Q_2_consider == 'Memory_Task':
                                            df_train = df_feat[(df_feat['TR_TST'] == 'TRAIN') &
                                                               (df_feat.Q_type.isin(['Q4', 'Q5', 'Q6', 'Q7', 'Q8']))]
                                            df_test = df_feat[(df_feat['TR_TST'] == 'TEST') &
                                                              (df_feat.Q_type.isin(['Q4', 'Q5', 'Q6', 'Q7', 'Q8']))]
                                        elif Q_2_consider == 'Fluency_Task':
                                            df_train = df_feat[(df_feat['TR_TST'] == 'TRAIN') &
                                                               (df_feat.Q_type.isin(['Q10', 'Q11']))]
                                            df_test = df_feat[(df_feat['TR_TST'] == 'TEST') &
                                                              (df_feat.Q_type.isin(['Q10', 'Q11']))]
                                        elif Q_2_consider == 'Picture_Description':
                                            df_train = df_feat[(df_feat['TR_TST'] == 'TRAIN') &
                                                               (df_feat.Q_type.isin(['Q12', 'Q13']))]
                                            df_test = df_feat[(df_feat['TR_TST'] == 'TEST') &
                                                              (df_feat.Q_type.isin(['Q12', 'Q13']))]
                                        else:
                                            df_train = df_feat[(df_feat['TR_TST'] == 'TRAIN') &
                                                               (df_feat.Q_type == Q_2_consider)]
                                            df_test = df_feat[(df_feat['TR_TST'] == 'TEST') &
                                                              (df_feat.Q_type == Q_2_consider)]

                                        # Rename for compatibility with downstream functions
                                        df_train = df_train.rename(columns={'dir_name': 'r_IDs'})
                                        df_test = df_test.rename(columns={'dir_name': 'r_IDs'})

                                        # For non-BASE experiments, ensure the test set keeps the original labels
                                        if given_token != 'BASE':
                                            new_label_name = LABEL_GROUPS[given_token]
                                            # TRAIN: use the calculated labels
                                            if 'labels' in df_train.columns:
                                                df_train = df_train.drop('labels', axis=1)
                                            df_train = df_train.rename(columns={new_label_name: 'labels'})
                                            # TEST: always use the original labels (for evaluation)
                                            if new_label_name in df_test.columns:
                                                df_test = df_test.drop(new_label_name, axis=1)
                                            if a_class_type == '2-way':
                                                df_test = prep_labels_2_WAY(df_test)

                                        print('Train label distribution:', find_values_counts(df_train.labels))
                                        print('Test label distribution:', find_values_counts(df_test.labels))

                                        # -------------------------------------------------------------
                                        # TRAIN THE CLASSIFIER
                                        # -------------------------------------------------------------
                                        if class_type == 'simple':
                                            if classifier_idx == 1:
                                                logreg = LogisticRegression(max_iter=int(1e+20), n_jobs=N_jobs,
                                                                            class_weight='balanced')
                                                trained_LRM = logreg.fit(robust_scale(np.array(df_train[feat_names])),
                                                                        list(df_train.labels.values))
                                            elif classifier_idx == 3:
                                                if a_class_type == '3-way':
                                                    X = robust_scale(np.array(df_train[feat_names]))
                                                    y = list(df_train.labels.values)
                                                    trained_LRM = OneVsRestClassifier(LinearSVC(random_state=0)).fit(X, y)
                                                else:
                                                    trained_LRM = SVC(probability=True).fit(
                                                        robust_scale(np.array(df_train[feat_names])),
                                                        list(df_train.labels.values))
                                            elif classifier_idx == 4:
                                                trained_LRM = MLPClassifier(
                                                    hidden_layer_sizes=(50,), alpha=0.00001,
                                                    random_state=1, max_iter=int(1e+20)
                                                ).fit(robust_scale(np.array(df_train[feat_names])),
                                                      list(df_train.labels.values))

                                        # (Optional) Grid search and regression modes are implemented but not used here.
                                        # They are omitted for brevity, but the code is retained in the original script.

                                        # -------------------------------------------------------------
                                        # PREDICT ON TEST SET AND EVALUATE
                                        # -------------------------------------------------------------
                                        test_preds = trained_LRM.predict(robust_scale(np.array(df_test[feat_names])))
                                        test_proba = trained_LRM.predict_proba(robust_scale(np.array(df_test[feat_names])))

                                        # Build a dataframe with test predictions
                                        df_final_test = df_test[['r_IDs', 'Q_type', 'labels']].copy()
                                        df_final_test.insert(len(df_final_test.columns), 'pred_label', list(test_preds))
                                        df_final_test.insert(len(df_final_test.columns), 'pred_proba', list(test_proba[:, 1]))

                                        # Perform majority voting across questions for each participant and compute metrics
                                        f1_val, pres_val, rec_val, acc, conf_val, AUC, specificity, sensitivity = \
                                            majority_voting_pred_labels(df_final_test, a_class_type, 0)

                                        # Print results to console
                                        print('F1-score:', round(f1_val, 2))
                                        print('Precision:', round(pres_val, 2))
                                        print('Recall:', round(rec_val, 2))
                                        print('Accuracy:', round(acc, 2))
                                        print('AUC:', round(AUC, 2))
                                        print('Specificity:', round(specificity, 2))
                                        print('Sensitivity:', round(sensitivity, 2))
                                        print('Confusion Matrix:\n', conf_val)

                                        # Save results incrementally
                                        df_RESULTS.loc[len(df_RESULTS.index)] = [
                                            asr_type, given_token, classifier_name, Q_2_consider, class_type,
                                            openSmile_feat, fT_avg, a_class_type, FEAT_BASED,
                                            round(f1_val, 2), round(pres_val, 2), round(rec_val, 2),
                                            round(acc, 2), conf_val, AUC, round(specificity, 2), round(sensitivity, 2)
                                        ]
                                        df_RESULTS.to_csv(result_out_name, index=False)

    print('ALL EXPERIMENTS DONE')

    executionTime = (datetime.now() - startTime)
    current_time = datetime.now().strftime("%Y/%m/%d at %H:%M:%S")
    print('\nThe script completed at: ' + str(current_time))
    print('Execution time: ' + str(executionTime), ' \n\n')