# -*- coding: utf-8 -*-
"""
Created on Wed Mar 20 14:12:16 2024

@author: Madhurananda Pahar

Description:
    This script generates a variety of plots and statistical analyses for the Cognitron paper.
    It includes:
    - Histogram + fitted normal distributions for cognitive scores (with confidence intervals)
    - Raincloud plots comparing clinical vs. non-clinical referral sources across domains
    - Bar charts comparing FLAME study norms with our clinical/non-clinical means
    - Label distribution bar charts (original, calculated, test set)
    - Heatmaps of classification F1 scores per question and method
    - Boxplots with paired t-test annotations comparing method performance
    - Bar plots comparing strategies with/without MoCA augmentation (2-way and 3-way)
    - Confusion matrices (2-way and 3-way)
    - TF-IDF distinctive word analysis (horizontal bar charts)
    
    Many of these figures were used in the paper or for exploratory analysis.
"""

# ============================================================
# IMPORTS
# ============================================================
from config import *                           # project-wide constants and settings
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm, ttest_ind, ttest_rel
from matplotlib.transforms import blended_transform_factory
import pandas as pd
import seaborn as sns
import ptitprince as pt                         # for raincloud plots
import statsmodels.stats.multitest as smm       # for Holm correction
from statannotations.Annotator import Annotator # for boxplot statistical annotations
import os, sys

# ============================================================
# PATHS
# ============================================================
results_path = '../data/Cognitron/SORTLABELS/results/'

# ============================================================
# 1. HISTOGRAMS WITH NORMAL CURVES AND CI BOUNDARIES
# ============================================================
def plot_hist_FINAL(data_dict_m, data_dict_a, data_dict_e):
    """
    Plots a 1×3 grid of histograms for Attention, Executive Function, and Memory.
    Overlays fitted normal curves and 95% confidence interval boundaries for
    the three diagnostic groups (Dementia, MCI, HC).
    """
    fig_out_file = '../data/Cognitron/results/histPLOT__FINAL.png'
    
    subplot_labels = ["Attention", "Executive Function", "Memory"]
    custom_colors = {"Dementia": "red", "MCI": "blue", "HC": "green"}
    all_sets = [data_dict_a, data_dict_e, data_dict_m]   # order: Attention, Exec, Memory
    
    fig, axes = plt.subplots(1, 3, figsize=(30, 5))
    
    for ax_idx, (ax, data_dict) in enumerate(zip(axes, all_sets)):
        all_data = np.concatenate(list(data_dict.values()))
        bins = np.linspace(all_data.min(), all_data.max(), 30)
        
        # vertical positions for CI labels (relative to axes)
        y_axes_pos_list = [0.87, 0.95, 1.03]
        trans = blended_transform_factory(ax.transData, ax.transAxes)
        
        for i, (label, data) in enumerate(data_dict.items()):
            color = custom_colors[label]
            # histogram
            n, bins_hist, patches = ax.hist(data, bins=bins, density=True,
                                            alpha=0.30, color=color)
            # fit normal distribution
            mu, sigma = norm.fit(data)
            x = np.linspace(all_data.min(), all_data.max(), 400)
            y = norm.pdf(x, mu, sigma)
            ax.plot(x, y, linewidth=2, color=color,
                    label=f"{label} (μ={mu:.2f}, σ={sigma:.2f})")
            
            # 95% CI boundaries
            ci_low = mu - 1.96 * sigma
            ci_high = mu + 1.96 * sigma
            x_fill = np.linspace(ci_low, ci_high, 200)
            ax.fill_between(x_fill, norm.pdf(x_fill, mu, sigma),
                            alpha=0.12, color=color)
            ax.axvline(ci_low, linestyle='--', linewidth=1.5, color=color)
            ax.axvline(ci_high, linestyle='--', linewidth=1.5, color=color)
            
            # CI numeric labels
            ax.text(ci_low, y_axes_pos_list[i], f"{ci_low:.2f}",
                    ha='center', va='bottom', color=color, fontsize=14,
                    transform=trans,
                    bbox=dict(facecolor='white', alpha=0.85,
                              edgecolor=color, boxstyle='round,pad=0.2'))
            ax.text(ci_high, y_axes_pos_list[i], f"{ci_high:.2f}",
                    ha='center', va='bottom', color=color, fontsize=14,
                    transform=trans,
                    bbox=dict(facecolor='white', alpha=0.85,
                              edgecolor=color, boxstyle='round,pad=0.2'))
        
        ax.set_xlabel(subplot_labels[ax_idx], fontsize=18, fontweight="bold")
        plt.setp(ax.get_xticklabels(), fontweight='bold')
        plt.setp(ax.get_yticklabels(), fontweight='bold')
        if ax_idx == 0:
            ax.set_ylabel("Density", fontsize=18, fontweight="bold")
        ax.legend(fontsize=14, loc='right', facecolor='lightyellow')
        ax.grid(alpha=0.25)
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(fig_out_file, dpi=600, bbox_inches='tight')
    plt.show()

# Load data for histograms
df = pd.read_csv('../data/Cognitron/results/data_plots/data_4_plotting.csv')

data_dict_m = {
    "Dementia": df[df.labels == 2]['memory_TOTAL_Score'],
    "MCI": df[df.labels == 1]['memory_TOTAL_Score'],
    "HC": df[df.labels == 0]['memory_TOTAL_Score']
}
data_dict_a = {
    "Dementia": df[df.labels == 2]['attention_accuracy_TOTAL_AVG'],
    "MCI": df[df.labels == 1]['attention_accuracy_TOTAL_AVG'],
    "HC": df[df.labels == 0]['attention_accuracy_TOTAL_AVG']
}
data_dict_e = {
    "Dementia": df[df.labels == 2]['exec_func_TOTAL_Score'],
    "MCI": df[df.labels == 1]['exec_func_TOTAL_Score'],
    "HC": df[df.labels == 0]['exec_func_TOTAL_Score']
}

plot_hist_FINAL(data_dict_m, data_dict_a, data_dict_e)

# ============================================================
# 2. RAINCLOUD PLOT: CLINICAL vs NON‑CLINICAL BY DIAGNOSIS
# ============================================================
df = pd.read_csv('../data/Cognitron/results/data_plots/data_4_plotting.csv')
label_map = {2: "Dementia", 1: "MCI", 0: "HC", -1: "Unknown"}
df["Diagnosis"] = df["labels"].map(label_map)
order = ["Dementia", "MCI", "HC", "Unknown"]

ref_map = {'Trusted': "CLINICAL", 'Untrusted': "NON-CLINICAL"}
df["Ref_Type"] = df["Ref_Type"].map(ref_map)

sns.set(style="white")
fig, axes = plt.subplots(1, 3, figsize=(22, 6), sharey=False)

y_vars = ["attention_accuracy_TOTAL_AVG", "exec_func_TOTAL_Score", "memory_TOTAL_Score"]
titles = ["Attention", "Executive Function", "Memory"]

def pval_to_stars(p):
    if p < 0.01: return '***'
    elif p < 0.05: return '**'
    elif p < 0.1: return '*'
    else: return 'ns'

palette = {"CLINICAL": "green", "NON-CLINICAL": "orange"}

for i, (ax, y, title) in enumerate(zip(axes, y_vars, titles)):
    pt.RainCloud(
        x="Diagnosis", y=y, hue="Ref_Type", data=df,
        palette=palette, width_viol=0.6, ax=ax,
        orient="v", move=0.2, alpha=0.6
    )
    if ax.get_legend() is not None:
        ax.get_legend().remove()
    
    ax.set_xlabel("Diagnosis", fontsize=15, fontweight="bold")
    if i == 0:
        ax.set_ylabel("Scores", fontsize=14, fontweight="bold")
    else:
        ax.set_ylabel("")
    
    ax.tick_params(axis='both', labelsize=12)
    ax.set_xticklabels(order, fontsize=13, fontweight="bold")
    plt.setp(ax.get_yticklabels(), fontweight='bold', fontsize=12)
    
    y_min, y_max = ax.get_ylim()
    y_offset = (y_max - y_min) * 0.02
    for idx, diag in enumerate(order):
        diag_data = df[df["Diagnosis"] == diag]
        if not diag_data.empty:
            g1 = diag_data[diag_data["Ref_Type"] == "CLINICAL"][y].dropna()
            g2 = diag_data[diag_data["Ref_Type"] == "NON-CLINICAL"][y].dropna()
            if not g1.empty and not g2.empty:
                t_stat, p_val = ttest_ind(g1, g2, nan_policy='omit')
                ax.text(x=idx, y=y_max + y_offset, s=pval_to_stars(p_val),
                        ha='center', fontsize=14, fontweight='bold', color='red')
    ax.set_title(title, fontsize=18, fontweight="bold", pad=25)

# Legend at bottom
handles, labels = axes[0].get_legend_handles_labels()
new_handles = handles[2:]
new_labels = labels[2:]
legend = fig.legend(new_handles, new_labels,
                    loc="lower center", bbox_to_anchor=(0.5, 0.02),
                    ncol=8, fontsize=15, frameon=True,
                    edgecolor='black', facecolor='white', framealpha=1)
for text in legend.get_texts():
    text.set_fontweight("bold")
plt.tight_layout(rect=[0, 0.08, 1, 0.95])
plt.savefig('../data/Cognitron/results/source_vs_domain.png', dpi=600, bbox_inches='tight')
plt.show()

# ============================================================
# 3. BAR CHART: FLAME vs CLINICAL vs NON‑CLINICAL MEANS
# ============================================================
df = pd.read_csv("../data/Cognitron/results/data_plots/mean_SD_plotting.csv")
label_map = {2: "Dementia", 1: "MCI", 0: "HC", -1: "Unknown"}
df["Labels_name"] = df["labels"].map(label_map)
ref_map = {'FLAME': "FLAME", 'Trusted': "CLINICAL", 'Untrusted': "NON-CLINICAL"}
df["Source"] = df["Source"].map(ref_map)

df_long = df.melt(id_vars=['Source', 'mean_SD', 'Labels_name'],
                  value_vars=['Memory', 'Attention_Accuracy', 'Attention_Speed', 'Exec_func'],
                  var_name='Domain', value_name='value')
df_long = df_long[df_long.Domain != 'Attention_Speed']
df_pivot = df_long.pivot_table(index=["Labels_name", "Source", "Domain"],
                               columns="mean_SD", values="value").reset_index()

diagnosis_order = ["Dementia", "MCI", "HC", "Unknown"]
sources_unique = ["FLAME", "CLINICAL", "NON-CLINICAL"]
custom_colors = {"FLAME": "#8CCAF7", "CLINICAL": "#A8E6A3", "NON-CLINICAL": "#F7A8A8"}
sns.set(style="whitegrid")

domain_order = ['Attention_Accuracy', 'Exec_func', 'Memory']
domains = [d for d in domain_order if d in df_pivot["Domain"].unique()]
title_map = {'Attention_Accuracy': 'Attention', 'Exec_func': 'Executive Function', 'Memory': 'Memory'}

fig, axes = plt.subplots(1, len(domains), figsize=(22, 5))
bar_width = 0.25
star_offset = 2.0

for idx, (ax, domain) in enumerate(zip(axes, domains)):
    data = df_pivot[df_pivot["Domain"] == domain]
    labels_unique = [lbl for lbl in diagnosis_order if lbl in data["Labels_name"].unique()]
    lookup = { (row["Labels_name"], row["Source"]): (row["Mean"], row["SD"])
              for _, row in data.iterrows() }
    
    all_vals = [m + sd for (m, sd) in lookup.values()]
    y_top = max(all_vals) + 15
    ax.set_ylim(0, y_top)
    
    for i, label in enumerate(labels_unique):
        for j, source in enumerate(sources_unique):
            if (label, source) not in lookup:
                continue
            mean_v, sd_v = lookup[(label, source)]
            x = i + (j - 1) * bar_width
            ax.bar(x, mean_v, yerr=sd_v, capsize=5, width=bar_width,
                   color=custom_colors[source], edgecolor='black', linewidth=1)
            ax.text(x, mean_v + sd_v + 1.2,
                    f"{round(mean_v)}±{round(sd_v)}",
                    ha="center", fontsize=11, fontweight="bold")
    
    ax.set_xticks(range(len(labels_unique)))
    ax.set_xticklabels(labels_unique, fontsize=14, fontweight="bold")
    plt.setp(ax.get_yticklabels(), fontweight='bold', fontsize=13)
    if idx == 0:
        ax.set_ylabel("Scores", fontsize=16, fontweight="bold")
    else:
        ax.set_ylabel("")
    ax.set_title(title_map[domain], fontsize=20, fontweight="bold", pad=25)
    
    # Stars when FLAME differs from clinical/non-clinical by > sum of SDs
    for i, label in enumerate(labels_unique):
        if (label, "FLAME") not in lookup:
            continue
        fl_m, fl_sd = lookup[(label, "FLAME")]
        for target in ["CLINICAL", "NON-CLINICAL"]:
            if (label, target) in lookup:
                t_m, t_sd = lookup[(label, target)]
                if abs(fl_m - t_m) > (fl_sd + t_sd):
                    x_pos = i + (sources_unique.index(target) - 1) * bar_width
                    ax.text(x_pos, y_top - star_offset, "*",
                            ha="center", fontsize=22, color="red", fontweight='bold')

handles = [plt.Rectangle((0,0),1,1, color=custom_colors[s], edgecolor='black') for s in sources_unique]
legend = fig.legend(handles, sources_unique,
                    loc="lower center", bbox_to_anchor=(0.5, 0.02),
                    ncol=3, fontsize=15, frameon=True, edgecolor='black')
for text in legend.get_texts():
    text.set_fontweight("bold")
plt.tight_layout(rect=[0, 0.1, 1, 0.95])
plt.savefig('../data/Cognitron/results/FLAME_Cogno_compare.png', dpi=600, bbox_inches='tight')
plt.show()

# ============================================================
# 4. LABEL DISTRIBUTION BAR CHARTS (WITH AND WITHOUT MoCA)
# ============================================================
diag_order = ["Dementia", "MCI", "HC", "Unknown"]
colors = ["#D62728", "#1F77B4", "#2CA02C", "gold"]
methods = ["FLAME_Gauss", "Cogno_Gauss", "Cogno_Z"]
domains = ["memory", "attention", "exec"]
method_display = {"FLAME_Gauss": "FLAME", "Cogno_Gauss": "Cogno_G", "Cogno_Z": "Cogno_Z"}
TEST_COUNTS = [23, 50, 77, 0]   # fixed test set distribution

def get_counts(series):
    counts = series.value_counts()
    return [counts.get(d, 0) for d in diag_order]

def build_dataset(df, use_moca=True):
    data = {}
    labels = []
    suffix = "MOCA" if use_moca else "NoMoCA"
    data["Original"] = get_counts(df["diagnosis"])
    labels.append(("Original", ""))
    data["Test"] = TEST_COUNTS
    labels.append(("Test", ""))
    for method in methods:
        for domain in domains:
            col = f"{method}_{domain}_{suffix}"
            if col in df.columns:
                short_domain = domain[:3].upper()
                key = f"{method}_{short_domain}"
                data[key] = get_counts(df[col])
                labels.append((method, short_domain))
    return data, labels

def plot_grouped(ax, data, labels, title, is_top_row=False):
    datasets = list(data.keys())
    x = np.arange(len(datasets))
    bar_width = 0.24
    num_diag = len(diag_order)
    header_offset = (num_diag - 1) * bar_width / 2

    for i, (group, color) in enumerate(zip(diag_order, colors)):
        values = [data[ds][i] for ds in datasets]
        bars = ax.bar(x + i * bar_width, values, width=bar_width,
                      color=color, edgecolor="black",
                      label=group if is_top_row else "")
        for bar, val in zip(bars, values):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width()/2, val + 4,
                        str(val), ha="center", va="bottom",
                        fontsize=16, fontweight="bold")

    short_labels = [l[1] if l[1] != "" else l[0] for l in labels]
    ax.set_xticks(x + header_offset)
    ax.set_xticklabels(short_labels, fontsize=14, fontweight="bold")
    ax.set_ylabel("Count", fontsize=14, fontweight="bold")
    plt.setp(ax.get_yticklabels(), fontsize=14, fontweight='bold')
    ax.set_title(title, fontsize=18, fontweight="bold", pad=33 if is_top_row else 0)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    gap_mid = (1 + 4 * bar_width) / 2
    separator_offset = 0.23
    if "Test" in datasets:
        idx_test = datasets.index("Test")
        ax.axvline(idx_test + gap_mid - separator_offset, color="black", linestyle="-", linewidth=1.5)
    start_idx = datasets.index("Test") + 1
    group_size = 3
    for i in range(start_idx + group_size, len(datasets), group_size):
        ax.axvline(i - 1 + gap_mid - separator_offset, color="gray", linestyle="--", alpha=0.6, linewidth=1.5)

    if is_top_row:
        y_max = ax.get_ylim()[1]
        y_offset = y_max * 1.27
        if "Original" in datasets:
            idx = datasets.index("Original")
            ax.text(idx + header_offset, y_offset, "Original", ha="center", fontsize=14, fontweight="bold")
        if "Test" in datasets:
            idx = datasets.index("Test")
            ax.text(idx + header_offset, y_offset, "Test", ha="center", fontsize=14, fontweight="bold")
        current = start_idx
        for method in methods:
            center = (current + 1) + header_offset
            ax.text(center, y_offset, method_display[method], ha="center", fontsize=14, fontweight="bold")
            current += 3

    ax.set_xlim(-0.15, len(datasets) - 1 + 4 * bar_width + 0.1)

df = pd.read_csv('../data/Cognitron/SORTLABELS/Cognitron_train.csv')
data_moca, labels_moca = build_dataset(df, use_moca=True)
data_nomoca, labels_nomoca = build_dataset(df, use_moca=False)

fig, axs = plt.subplots(2, 1, figsize=(22, 9), sharex=True)
plot_grouped(axs[0], data_moca, labels_moca, "With MoCA", is_top_row=True)
plot_grouped(axs[1], data_nomoca, labels_nomoca, "Without MoCA", is_top_row=False)

handles, legend_labels = axs[0].get_legend_handles_labels()
leg = fig.legend(handles, legend_labels,
                 loc="lower center", bbox_to_anchor=(0.5, 0.01),
                 ncol=len(diag_order), fontsize=12,
                 prop={'weight': 'bold', 'size': 16}, frameon=True)
leg.get_frame().set_edgecolor('black')
leg.get_frame().set_linewidth(1.2)
leg.get_frame().set_alpha(1)

y_max = max(max(max(v) for v in data_moca.values()),
            max(max(v) for v in data_nomoca.values()))
for ax in axs:
    ax.set_ylim(0, y_max * 1.2)

plt.tight_layout(rect=[0, 0.05, 1, 0.95])
plt.savefig("../data/Cognitron/SORTLABELS/Figs/labels_dist.png", dpi=600, bbox_inches='tight')
plt.show()

# ============================================================
# 5. CLASSIFICATION HEATMAP (F1 SCORES PER QUESTION × METHOD)
# ============================================================
# Choose either the 2-way or 3-way data below.
data = {
    'Question': ['ALL','Fluency','Memory','PDT','Q1','Q10','Q11','Q12','Q13','Q14',
                 'Q2','Q3','Q4','Q5','Q6','Q7','Q8','Q9', 'PRO_SFT', 'PRO_PFT', 'PRO_PDT'],
    "ORIGINAL": [0.6,0.51,0.54,0.53,0.5,0.45,0.51,0.48,0.48,0.4,0.46,0.45,0.48,0.55,0.39,0.5,0.44,0.47,0.49,0.52,0.51],
    "FLAME_ATTEN": [0.62,0.52,0.59,0.55,0.53,0.47,0.5,0.48,0.45,0.43,0.48,0.45,0.41,0.54,0.41,0.5,0.46,0.48,0.38,0.38,0.39],
    "FLAME_EXEC": [0.65,0.56,0.57,0.53,0.52,0.49,0.47,0.49,0.52,0.43,0.46,0.47,0.48,0.52,0.37,0.48,0.45,0.47,0.39,0.40,0.41],
    "FLAME_MEM": [0.66,0.58,0.62,0.61,0.58,0.54,0.57,0.52,0.53,0.47,0.49,0.5,0.51,0.6,0.48,0.55,0.52,0.51,0.51,0.50,0.51],
    "Cogno_G_ATTEN": [0.65,0.53,0.63,0.55,0.56,0.55,0.53,0.51,0.52,0.41,0.42,0.45,0.45,0.54,0.45,0.51,0.46,0.43,0.52,0.53,0.52],
    "Cogno_G_EXEC": [0.62,0.56,0.67,0.55,0.55,0.52,0.54,0.51,0.5,0.41,0.45,0.46,0.46,0.53,0.47,0.54,0.48,0.45,0.52,0.53,0.53],
    "Cogno_G_MEM": [0.67,0.59,0.63,0.56,0.58,0.55,0.55,0.53,0.55,0.46,0.48,0.48,0.5,0.58,0.46,0.53,0.51,0.49,0.56,0.56,0.57],
    "Cogno_Z_ATTEN": [0.62,0.55,0.62,0.57,0.54,0.54,0.51,0.49,0.52,0.45,0.42,0.46,0.48,0.59,0.47,0.52,0.51,0.51,0.54,0.56,0.55],
    "Cogno_Z_EXEC": [0.63,0.57,0.61,0.54,0.55,0.52,0.53,0.48,0.51,0.42,0.44,0.48,0.47,0.58,0.46,0.53,0.52,0.49,0.54,0.55,0.54],
    "Cogno_Z_MEM": [0.68,0.59,0.66,0.62,0.58,0.55,0.57,0.53,0.55,0.48,0.49,0.5,0.51,0.6,0.48,0.55,0.53,0.52,0.57,0.62,0.60],
    'ASR': ['Whisper','NeMo','Whisper','Whisper','Whisper','NeMo','W2V2','Whisper','Whisper',
            'Whisper','Whisper','Whisper','Whisper','Whisper','Whisper','Whisper','Whisper','Whisper',
            'W2V2','W2V2','Whisper'],
    'LLM': ['RoBERTa','DistilBERT','DistilBERT','RoBERTa','DistilBERT','DistilBERT','BART','DistilBERT',
            'DistilBERT','RoBERTa','DistilBERT','DistilBERT','DistilBERT','BART','DistilBERT','DistilBERT',
            'DistilBERT','RoBERTa','RoBERTa','DistilBERT','DistilBERT']
}
title = "Classifier performance for 3-way classification"

df = pd.DataFrame(data)
question_order = ['Q1','Q2','Q3','Q4','Q5','Q6','Q7','Q8','Q9','Q10','Q11','Q12','Q13','Q14',
                  'Fluency','Memory','PDT','ALL', 'PRO_SFT', 'PRO_PFT', 'PRO_PDT']
df_ordered = df.set_index('Question').loc[question_order]

methods = ["ORIGINAL", "FLAME_ATTEN", "FLAME_EXEC", "FLAME_MEM",
           "Cogno_G_ATTEN", "Cogno_G_EXEC", "Cogno_G_MEM",
           "Cogno_Z_ATTEN", "Cogno_Z_EXEC", "Cogno_Z_MEM"]
df_numeric = df_ordered[methods]

plt.figure(figsize=(22,10))
sns.set(font_scale=1.2)
ax = sns.heatmap(df_numeric, annot=True, fmt=".2f", cmap="Greens",
                 linewidths=0.5, linecolor='gray', cbar=False,
                 annot_kws={"weight":"bold"})
ax.xaxis.tick_top()
ax.xaxis.set_label_position('top')
ax.set_xlabel("", fontsize=14, fontweight='bold')
ax.set_ylabel("Questions", fontsize=14, fontweight='bold')

# Add ASR and LLM columns
xticks = list(methods) + ["ASR", "LLM"]
ax.set_xticks(np.arange(len(xticks)) + 0.5)
ax.set_xticklabels(xticks, rotation=45, ha='left', fontsize=15, fontweight='bold')

for y in range(df_numeric.shape[0]):
    # ASR
    ax.add_patch(plt.Rectangle((len(methods), y), 1, 1, fill=True,
                               color='lightgray', alpha=0.3, clip_on=False))
    ax.text(len(methods)+0.5, y+0.5, df_ordered['ASR'].iloc[y],
            ha='center', va='center', fontweight='bold', fontsize=12)
    # LLM
    ax.add_patch(plt.Rectangle((len(methods)+1, y), 1, 1, fill=True,
                               color='lightgray', alpha=0.3, clip_on=False))
    ax.text(len(methods)+1.5, y+0.5, df_ordered['LLM'].iloc[y],
            ha='center', va='center', fontweight='bold', fontsize=12)

ax.set_xlim(0, len(xticks))
ax.set_yticklabels(ax.get_yticklabels(), fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(results_path + "Figs/class_3_heatmap.png", dpi=600, bbox_inches='tight')
plt.show()

# ============================================================
# 6. STATISTICAL COMPARISONS (PAIRED T‑TEST, COHEN'S D, HOLM CORRECTION)
# ============================================================
def cohens_d_paired(x, y):
    diff = x - y
    return diff.mean() / diff.std(ddof=1)

def run_full_stats(df, baseline="ORIGINAL"):
    methods = [c for c in df.columns if c not in ["Question", baseline]]
    results = []
    for method in methods:
        x = df[baseline]
        y = df[method]
        t_stat, p_val = ttest_rel(x, y)
        d = cohens_d_paired(y, x)
        results.append({"Method": method, "Mean_diff": (y-x).mean(),
                        "Cohens_d": d, "p_value": p_val})
    res_df = pd.DataFrame(results)
    reject, p_corr, _, _ = smm.multipletests(res_df["p_value"], method='holm')
    res_df["p_corrected"] = p_corr
    res_df["Significant"] = reject
    
    def get_stars(p):
        if p < 0.0001: return "****"
        elif p < 0.001: return "***"
        elif p < 0.01: return "**"
        elif p < 0.05: return "*"
        else: return "ns"
    res_df["Signif"] = res_df["p_corrected"].apply(get_stars)
    return res_df.sort_values("p_corrected")

# Build DataFrames from earlier dictionaries (reuse 2-way and 3-way data)
# (Assuming data_2way and data_3way are defined as in the original script; here we use placeholders)
data_2way = { ... }   # same as the 2-way dict from heatmap section
data_3way = { ... }   # same as the 3-way dict
df_2way = pd.DataFrame(data_2way).set_index("Question")
df_3way = pd.DataFrame(data_3way).set_index("Question")

stats_2way = run_full_stats(df_2way)
stats_3way = run_full_stats(df_3way)

def to_latex_pro(df, caption, label):
    df_latex = df.copy()
    def format_p(p):
        return "<0.001" if p < 0.001 else f"{p:.3f}"
    df_latex["p"] = df_latex["p_corrected"].apply(format_p)
    df_latex["Method"] = df_latex.apply(
        lambda row: f"\\textbf{{{row['Method']}}}" if row["Significant"] else row["Method"],
        axis=1
    )
    df_latex["Result"] = df_latex["p"] + " " + df_latex["Signif"]
    df_latex = df_latex[["Method", "Mean_diff", "Cohens_d", "Result"]]
    latex = df_latex.to_latex(index=False, float_format="%.3f",
                              caption=caption, label=label,
                              escape=False, column_format="lccc")
    print(latex)

to_latex_pro(stats_2way, "2-way classification", "tab:2way")
to_latex_pro(stats_3way, "3-way classification", "tab:3way")

# ============================================================
# 7. BOXPLOTS WITH PAIRED T‑TEST ANNOTATIONS
# ============================================================
df = df_2way.reset_index().melt(id_vars="Question", var_name="Method", value_name="Score")  # or df_3way
fig, ax = plt.subplots(figsize=(14, 5))
sns.set(style="whitegrid", context="talk")
order = ["ORIGINAL", "FLAME_ATTEN", "FLAME_EXEC", "FLAME_MEM",
         "Cogno_G_ATTEN", "Cogno_G_EXEC", "Cogno_G_MEM",
         "Cogno_Z_ATTEN", "Cogno_Z_EXEC", "Cogno_Z_MEM"]
sns.boxplot(data=df, x="Method", y="Score", order=order, palette="Set2", fliersize=0, ax=ax)
sns.stripplot(data=df, x="Method", y="Score", order=order, color="black", alpha=0.5, size=4, ax=ax)
ax.set_xlabel("")
ax.set_ylabel("F1 Score", labelpad=10, fontsize=16)
plt.xticks(rotation=45, ha="right", fontsize=12)
ax.tick_params(axis='y', labelsize=12)

baseline = "ORIGINAL"
pairs = [(baseline, m) for m in order if m != baseline]
annotator = Annotator(ax, pairs, data=df, x="Method", y="Score", order=order)
annotator.configure(test="t-test_paired", text_format="star", loc="outside",
                    comparisons_correction="holm", line_height=0.005,
                    line_offset=0.01, fontsize=10)
annotator.apply_and_annotate()
ax.set_ylim(0.35, 0.7)   # adjust for 2-way or 3-way
plt.subplots_adjust(top=0.7, bottom=0.25)
sns.despine()
plt.savefig(results_path + "Figs/boxplot_3_way.png", dpi=600, bbox_inches='tight')
plt.show()

# ============================================================
# 8. BAR PLOTS COMPARING STRATEGIES WITH/WITHOUT MoCA (2‑way and 3‑way)
# ============================================================
# 8a. 2‑way MoCA comparison
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['axes.labelweight'] = 'bold'

groups = ["FLAME_Gauss", "Cogno_Gauss", "Cogno_Z"]
subtasks = ["ATTEN", "EXEC", "MEM"]
original = 0.69

with_moca = {
    "FLAME_Gauss": [0.65, 0.66, 0.76],
    "Cogno_Gauss": [0.72, 0.73, 0.76],
    "Cogno_Z":     [0.74, 0.73, 0.77],
}
without_moca = {
    "FLAME_Gauss": [0.63, 0.62, 0.68],
    "Cogno_Gauss": [0.70, 0.71, 0.72],
    "Cogno_Z":     [0.71, 0.71, 0.74],
}

# optional stats comparing with/without MoCA overall
with_vals = np.array(list(with_moca.values())).flatten()
without_vals = np.array(list(without_moca.values())).flatten()
t, p = ttest_rel(with_vals, without_vals)
diff = with_vals - without_vals
d = diff.mean() / diff.std(ddof=1)
print("MoCA improvement: mean diff", diff.mean(), "t", t, "p", p, "Cohen's d", d)

fig, ax = plt.subplots(figsize=(18, 3))
width = 0.35
spacing = 1.5
x_positions, x_labels, group_centers = [], [], []
current_x = 0

# Original bar
ax.bar(current_x, original, width=0.6, color='black', label="Original")
ax.text(current_x, original + 0.005, f"{original:.2f}", ha='center', fontsize=11, fontweight='bold')
x_positions.append(current_x)
x_labels.append("Original")
current_x += 2

for group in groups:
    group_x = []
    for i in range(3):
        val1 = without_moca[group][i]
        ax.bar(current_x - width/2, val1, width=width, color='tab:blue',
               label="Without MoCA" if (group == groups[0] and i == 0) else "")
        ax.text(current_x - width/2, val1 + 0.005, f"{val1:.2f}",
                ha='center', fontsize=11, fontweight='bold')
        val2 = with_moca[group][i]
        ax.bar(current_x + width/2, val2, width=width, color='tab:orange',
               label="With MoCA" if (group == groups[0] and i == 0) else "")
        ax.text(current_x + width/2, val2 + 0.005, f"{val2:.2f}",
                ha='center', fontsize=11, fontweight='bold')
        x_positions.append(current_x)
        x_labels.append(subtasks[i])
        group_x.append(current_x)
        current_x += 1
    group_centers.append(np.mean(group_x))
    current_x += spacing

ax.axvline(1, linestyle='-', color='gray', alpha=0.5)
sep_x = 2 + 3
for _ in range(len(groups)-1):
    ax.axvline(sep_x + spacing/2 - 0.75, linestyle='--', color='gray', alpha=0.5)
    sep_x += 3 + spacing

ax.set_xticks(x_positions)
ax.set_xticklabels(x_labels, fontsize=11, fontweight='bold')
ax.set_ylabel("F1 Score", fontweight='bold')
for label in ax.get_yticklabels():
    label.set_fontweight('bold')

y_max = max(original, max(max(v) for v in without_moca.values()),
            max(max(v) for v in with_moca.values()))
for center, group in zip(group_centers, groups):
    ax.text(center, y_max * 1.028, group, ha='center', va='bottom',
            fontsize=12, fontweight='bold')
ax.set_ylim(0.6, y_max * 1.025)
ax.grid(axis='y', linestyle='--', alpha=0.3)
ax.legend(frameon=True, loc='upper left', prop={'weight': 'bold'},
          edgecolor='black', fancybox=True, shadow=True)
plt.tight_layout()
plt.savefig(results_path+"Figs/2_way_MoCA_comp.png", dpi=600, bbox_inches='tight')
plt.show()

# 8b. 3‑way MoCA comparison
original = 0.49
with_moca_3 = {
    "FLAME_Gauss": [0.49, 0.50, 0.55],
    "Cogno_Gauss": [0.51, 0.52, 0.54],
    "Cogno_Z":     [0.52, 0.52, 0.56],
}
without_moca_3 = {
    "FLAME_Gauss": [0.41, 0.42, 0.44],
    "Cogno_Gauss": [0.44, 0.44, 0.45],
    "Cogno_Z":     [0.41, 0.41, 0.44],
}

fig, ax = plt.subplots(figsize=(18, 3))
current_x = 0
x_positions, x_labels, group_centers = [], [], []

ax.bar(current_x, original, width=0.6, color='black', label="Original")
ax.text(current_x, original + 0.005, f"{original:.2f}", ha='center', fontsize=11, fontweight='bold')
x_positions.append(current_x)
x_labels.append("Original")
current_x += 2

for group in groups:
    group_x = []
    for i in range(3):
        val1 = without_moca_3[group][i]
        ax.bar(current_x - width/2, val1, width=width, color='tab:blue',
               label="Without MoCA" if (group == groups[0] and i == 0) else "")
        ax.text(current_x - width/2, val1 + 0.005, f"{val1:.2f}",
                ha='center', fontsize=11, fontweight='bold')
        val2 = with_moca_3[group][i]
        ax.bar(current_x + width/2, val2, width=width, color='tab:orange',
               label="With MoCA" if (group == groups[0] and i == 0) else "")
        ax.text(current_x + width/2, val2 + 0.005, f"{val2:.2f}",
                ha='center', fontsize=11, fontweight='bold')
        x_positions.append(current_x)
        x_labels.append(subtasks[i])
        group_x.append(current_x)
        current_x += 1
    group_centers.append(np.mean(group_x))
    current_x += spacing

ax.axvline(1, linestyle='-', color='gray', alpha=0.5)
sep_x = 2 + 3
for _ in range(len(groups)-1):
    ax.axvline(sep_x + spacing/2 - 0.75, linestyle='--', color='gray', alpha=0.5)
    sep_x += 3 + spacing

ax.set_xticks(x_positions)
ax.set_xticklabels(x_labels, fontsize=11, fontweight='bold')
ax.set_ylabel("F1 Score", fontweight='bold')
for label in ax.get_yticklabels():
    label.set_fontweight('bold')

y_max = max(original, max(max(v) for v in without_moca_3.values()),
            max(max(v) for v in with_moca_3.values()))
for center, group in zip(group_centers, groups):
    ax.text(center, y_max * 1.03, group, ha='center', va='bottom',
            fontsize=12, fontweight='bold')
ax.set_ylim(0.4, y_max * 1.028)
ax.grid(axis='y', linestyle='--', alpha=0.3)
ax.legend(frameon=True, loc='upper left', prop={'weight': 'bold'},
          edgecolor='black', fancybox=True, shadow=True)
plt.tight_layout()
plt.savefig(results_path+"Figs/3_way_MoCA_comp.png", dpi=600, bbox_inches='tight')
plt.show()

# ============================================================
# 9. CONFUSION MATRICES (2‑way and 3‑way)
# ============================================================
# 9a. 2‑way example (Original)
data_2way_cm = {0: [67, 19], 1: [10, 54]}
cm = pd.DataFrame(data_2way_cm, index=[0,1], columns=[0,1])
order = [1, 0]   # MCI, HC
cm = cm.loc[order, order]
row_sums = cm.sum(axis=1).values.reshape(-1,1)
cm_percentage = cm / row_sums
annotations = np.empty_like(cm).astype(str)
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        count = cm.iloc[i,j]
        pct = cm_percentage.iloc[i,j]*100
        annotations[i,j] = f"{count}\n({int(round(pct))}%)"

labels = {0: "HC", 1: "MCI"}
ordered_labels = [labels[i] for i in order]

plt.figure(figsize=(6,5))
sns.set(font_scale=1.2)
ax = sns.heatmap(cm_percentage, annot=annotations, fmt="", cmap="Blues",
                 linewidths=0.5, linecolor='black')
for text in ax.texts:
    text.set_fontweight('bold')
    text.set_fontsize(14)
plt.ylabel("Actual", fontsize=14, fontweight='bold')
plt.xlabel("Predicted", fontsize=14, fontweight='bold')
plt.title("Confusion Matrix for ORIGINAL (2-way)", fontsize=16, fontweight='bold')
ax.set_yticklabels(ordered_labels, rotation=0, fontweight='bold', fontsize=12)
ax.set_xticklabels(ordered_labels, rotation=0, fontweight='bold', fontsize=12)
plt.tight_layout()
plt.show()

# 9b. 3‑way example (Original)
data_3way_cm = {0: [70, 15, 6], 1: [7, 32, 12], 2: [0, 3, 5]}
cm = pd.DataFrame(data_3way_cm, index=[0,1,2], columns=[0,1,2])
order = [2, 1, 0]   # Dementia, MCI, HC
cm = cm.loc[order, order]
row_sums = cm.sum(axis=1).values.reshape(-1,1)
cm_percentage = cm / row_sums
annotations = np.empty_like(cm).astype(str)
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        count = cm.iloc[i,j]
        pct = cm_percentage.iloc[i,j]*100
        annotations[i,j] = f"{count}\n({int(round(pct))}%)"

labels = {0: "HC", 1: "MCI", 2: "Dementia"}
ordered_labels = [labels[i] for i in order]

plt.figure(figsize=(7,5))
sns.set(font_scale=1.2)
ax = sns.heatmap(cm_percentage, annot=annotations, fmt="", cmap="Blues",
                 linewidths=0.5, linecolor='black')
for text in ax.texts:
    text.set_fontweight('bold')
    text.set_fontsize(14)
plt.ylabel("Actual", fontsize=14, fontweight='bold')
plt.xlabel("Predicted", fontsize=14, fontweight='bold')
plt.title("Confusion Matrix for ORIGINAL (3-way)", fontsize=16, fontweight='bold')
ax.set_yticklabels(ordered_labels, rotation=0, fontweight='bold', fontsize=12)
ax.set_xticklabels(ordered_labels, rotation=0, fontweight='bold', fontsize=12)
plt.tight_layout()
plt.show()

# ============================================================
# 10. TF‑IDF DISTINCTIVE WORDS BAR CHART
# ============================================================
# This plot shows the top 10 most distinctive words for each diagnostic group
# based on TF‑IDF differences, using data pre‑computed from the LLM text features.
updated_data = {
    'Dementia': {
        'cat': 0.083703, 'dog': 0.046803, 'elephant': 0.034455, 'bird': 0.024097,
        'giraffe': 0.02182, 'worm': 0.021683, 'panther': 0.021337,
        'bison': 0.019701, 'shark': 0.015568, 'tiger': 0.014819
    },
    'MCI': {
        'squirrel': 0.049466, 'bear': 0.046775, 'rat': 0.046315, 'rabbit': 0.034906,
        'badger': 0.033654, 'koala': 0.033399, 'otter': 0.031812,
        'antelope': 0.030139, 'hare': 0.026911, 'ostrich': 0.024741
    },
    'HC': {
        'bear': 0.061305, 'hippopotamus': 0.056183, 'rhinoceros': 0.047725,
        'goat': 0.036736, 'sheep': 0.031551, 'giraffe': 0.027476,
        'whale': 0.021705, 'hog': 0.02126, 'cheetah': 0.020806, 'lama': 0.019235
    }
}

FIGSIZE = (18, 5)
fig, axes = plt.subplots(1, 3, figsize=FIGSIZE, sharex=True)
corpus_names = ['Dementia', 'MCI', 'HC']

for i, (ax, name) in enumerate(zip(axes, corpus_names)):
    top = pd.Series(updated_data[name]).sort_values(ascending=True)
    top_percent = top / top.max() * 100   # distinctiveness as percentage of max word
    ax.barh(top_percent.index, top_percent.values, color='#1f77b4', edgecolor='black')
    
    ax.set_title(name, fontsize=18, fontweight='bold', pad=15)
    ax.set_xlabel("TF-IDF Distinctiveness (%)", fontsize=16, fontweight='bold')
    if i == 0:
        ax.set_ylabel("Words", fontsize=16, fontweight='bold', labelpad=15)
    else:
        ax.set_ylabel("")
    
    plt.setp(ax.get_xticklabels(), fontweight='bold', fontsize=14)
    plt.setp(ax.get_yticklabels(), fontweight='bold', fontsize=14)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig(results_path + "TFIDF_MEM_UPDATED.png", dpi=600, bbox_inches='tight')
plt.show()

# ============================================================
# End of script
# ============================================================