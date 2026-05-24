#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
公共工具函数库（队列分析适配版，基于 V2.0 改编）
================================================================================
本工具库为钓鱼邮件中招风险预测系统的所有模块提供通用函数支持。
与横截面版的主要区别：
    - 数据泄漏检测相关函数的目标变量由 MULTI_HIT 改为 IS_HIT_2026（2026年是否再次中招）。
    - 所有报告文字、输出文件名均使用 IS_HIT_2026 作为结局变量名。
    - 新增一些辅助函数用于核心变量分析和中介效应。

包含功能：
    - 绘图风格设置与中文字体配置
    - 机器学习模型评估指标计算（Accuracy, AUC, Brier等）
    - 临床决策曲线（DCA）、临床影响曲线（CIC）计算
    - 各类可视化图表（单模型曲线、多模型对比、九宫格）的绘制与保存
    - 数据泄漏检测：计算特征与 IS_HIT_2026 的相关系数、生成泄漏报告
    - 核心变量分析专用函数：描述统计、相关性、条件概率、Cramér's V 等
    - 中介效应分析辅助函数（Bootstrap法、Sobel检验）
    - 交互特征生成函数
================================================================================
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import gridspec
import seaborn as sns
from sklearn.metrics import (
    roc_curve, auc, confusion_matrix, ConfusionMatrixDisplay,
    precision_recall_curve, accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, brier_score_loss, log_loss,
    cohen_kappa_score, matthews_corrcoef, average_precision_score
)
from sklearn.calibration import calibration_curve
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from scipy.stats import chi2_contingency, pointbiserialr, spearmanr, pearsonr, norm
import warnings
warnings.filterwarnings('ignore')

# ==================== 绘图全局设置 ====================
def setup_plotting():
    """设置绘图风格和字体"""
    plt.style.use('seaborn-v0_8-whitegrid')
    sns.set_palette('husl')
    plt.rcParams['font.sans-serif'] = [
        'Noto Sans CJK SC',
        'Noto Sans CJK TC',
        'Noto Sans CJK JP',
        'Droid Sans Fallback',
        'DejaVu Sans',
    ]
    plt.rcParams['axes.unicode_minus'] = False


# ==================== 指标计算 ====================
def calculate_metrics(y_true, y_prob, y_pred):
    """计算分类评估指标"""
    metrics = {}
    metrics['Accuracy'] = accuracy_score(y_true, y_pred)
    metrics['Precision'] = precision_score(y_true, y_pred, zero_division=0)
    metrics['Recall'] = recall_score(y_true, y_pred, zero_division=0)
    metrics['F1'] = f1_score(y_true, y_pred, zero_division=0)
    metrics['AUC'] = roc_auc_score(y_true, y_prob)
    metrics['Brier'] = brier_score_loss(y_true, y_prob)
    metrics['LogLoss'] = log_loss(y_true, y_prob)
    metrics['Kappa'] = cohen_kappa_score(y_true, y_pred)
    metrics['MCC'] = matthews_corrcoef(y_true, y_pred)
    metrics['AP'] = average_precision_score(y_true, y_prob)
    return metrics


# ==================== 曲线计算 ====================
def calculate_dca(y_true, y_prob, thresholds):
    net_benefit = []
    n = len(y_true)
    for thresh in thresholds:
        y_pred = (y_prob >= thresh).astype(int)
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        if thresh == 1:
            nb = 0
        else:
            nb = (tp / n) - (fp / n) * (thresh / (1 - thresh))
        net_benefit.append(nb)
    return np.array(net_benefit)


def calculate_cic(y_prob, thresholds):
    return np.array([np.mean(y_prob >= thresh) for thresh in thresholds])


# ==================== 数据泄漏检测 ====================
def detect_data_leakage(df_features, y, feature_names, output_dir, target_name='IS_HIT_2026'):
    os.makedirs(output_dir, exist_ok=True)
    correlations = []
    for col in feature_names:
        x = df_features[col].values
        try:
            corr, pval = pointbiserialr(y, x)
        except Exception:
            corr, pval = np.nan, np.nan
        correlations.append({'Feature': col, f'Correlation_with_{target_name}': corr, 'p_value': pval})
    corr_df = pd.DataFrame(correlations)
    corr_df = corr_df.sort_values(f'Correlation_with_{target_name}', key=abs, ascending=False)
    corr_df.to_csv(os.path.join(output_dir, 'feature_outcome_correlation.csv'), index=False)
    # 热力图
    plt.figure(figsize=(12, 8))
    corr_matrix = df_features.corr()
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, cmap='coolwarm', center=0, annot=False)
    plt.title('特征间相关性矩阵')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'feature_correlation_heatmap.png'), dpi=150)
    plt.close()
    # 报告
    report = []
    report.append("=" * 70)
    report.append(f"数据泄漏检测报告（结局: {target_name}）")
    report.append("-" * 50)
    for _, row in corr_df.iterrows():
        flag = ""
        if abs(row[f'Correlation_with_{target_name}']) > 0.8:
            flag = " ⚠️ 高度可疑泄漏"
        report.append(f"  {row['Feature']}: {row[f'Correlation_with_{target_name}']:.4f} (p={row['p_value']:.4e}){flag}")
    with open(os.path.join(output_dir, 'data_leakage_report.txt'), 'w', encoding='utf-8') as f:
        f.write("\n".join(report))
    return corr_df


def print_cross_tab_with_chi2(df, feature_col, target_col, output_dir):
    cross_tab = pd.crosstab(df[feature_col], df[target_col], margins=True)
    table = pd.crosstab(df[feature_col], df[target_col])
    chi2, p, dof, _ = chi2_contingency(table)
    report = [f"特征: {feature_col} vs 结局: {target_col}",
              f"卡方检验: chi2={chi2:.4f}, p={p:.4e}"]
    with open(os.path.join(output_dir, f"crosstab_{feature_col}.txt"), 'w', encoding='utf-8') as f:
        f.write("\n".join(report))
    return cross_tab, p


def save_dataframe_with_info(df, name, output_dir, description=""):
    os.makedirs(output_dir, exist_ok=True)
    df.to_csv(os.path.join(output_dir, f"{name}.csv"), index=False)
    with open(os.path.join(output_dir, f"{name}_info.txt"), 'w', encoding='utf-8') as f:
        f.write(f"DataFrame: {name}\n{description}")


# ==================== 核心变量分析辅助 ====================
def cramers_v(confusion_matrix):
    chi2 = chi2_contingency(confusion_matrix)[0]
    n = confusion_matrix.sum().sum()
    phi2 = chi2 / n
    r, k = confusion_matrix.shape
    phi2corr = max(0, phi2 - ((r-1)*(k-1))/(n-1))
    rcorr = r - ((r-1)**2)/(n-1)
    kcorr = k - ((k-1)**2)/(n-1)
    if min(rcorr, kcorr) > 0:
        return np.sqrt(phi2corr / min((r-1), (k-1)))
    return 0.0


def calculate_cond_prob_risk_ratio(df, exposure_col, outcome_col, outcome_positive='Y'):
    if df[outcome_col].dtype == 'object':
        outcome_binary = (df[outcome_col] == outcome_positive).astype(int)
    else:
        outcome_binary = df[outcome_col]
    grouped = df.groupby(exposure_col)
    result = []
    for level, group in grouped:
        n = len(group)
        n_pos = outcome_binary.loc[group.index].sum()
        prob = n_pos / n if n > 0 else np.nan
        result.append({exposure_col: level, 'N': n, 'N_positive': n_pos, 'Probability': prob})
    result_df = pd.DataFrame(result).sort_values(exposure_col)
    if len(result_df) > 0 and result_df.iloc[0]['Probability'] > 0:
        result_df['Risk_Ratio'] = result_df['Probability'] / result_df.iloc[0]['Probability']
    return result_df


def prepare_sankey_data(df, source_col, target_col, value_col=None):
    if value_col is None:
        flow_df = df.groupby([source_col, target_col]).size().reset_index(name='count')
        value_col = 'count'
    else:
        flow_df = df[[source_col, target_col, value_col]].copy()
    nodes = list(pd.unique(flow_df[[source_col, target_col]].values.ravel('K')))
    node_to_idx = {node: i for i, node in enumerate(nodes)}
    links = [{'source': node_to_idx[row[source_col]], 'target': node_to_idx[row[target_col]], 'value': row[value_col]} for _, row in flow_df.iterrows()]
    return {'nodes': nodes, 'links': links}


def plot_correlation_heatmap_core(df, columns, method='spearman', figsize=(12, 10), save_path=None, annot=True):
    data = df[columns].copy()
    for col in columns:
        if data[col].dtype == 'object':
            data[col] = data[col].astype('category').cat.codes
    corr_matrix = data.corr(method=method)
    fig, ax = plt.subplots(figsize=figsize)
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, cmap='RdBu_r', center=0, annot=annot, fmt='.2f')
    ax.set_title('核心变量相关性矩阵')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    return fig, corr_matrix


def ordered_corr_matrix(df, columns, method='spearman'):
    data = df[columns].copy()
    for col in columns:
        if data[col].dtype == 'object':
            data[col] = data[col].astype('category').cat.codes
    return data.corr(method=method)


# ==================== 中介效应辅助 ====================
def sobel_test(a, b, se_a, se_b):
    indirect = a * b
    se = np.sqrt(b**2 * se_a**2 + a**2 * se_b**2)
    z = indirect / se if se > 0 else 0
    p = 2 * (1 - norm.cdf(np.abs(z)))
    return {'indirect_effect': indirect, 'z_value': z, 'p_value': p}


def bootstrap_mediation(X, T, M, Y, model_y, model_m, n_bootstrap=500, random_state=None):
    from sklearn.base import clone
    np.random.seed(random_state)
    n = len(Y)
    indirects = []
    for _ in range(n_bootstrap):
        idx = np.random.choice(n, n, replace=True)
        X_b, T_b, M_b, Y_b = X[idx], T[idx], M[idx], Y[idx]
        try:
            m1 = clone(model_m).fit(np.column_stack([T_b, X_b]), M_b)
            a = m1.coef_[0]
            m2 = clone(model_y).fit(np.column_stack([T_b, M_b, X_b]), Y_b)
            b = m2.coef_[1]
            indirects.append(a * b)
        except: pass
    if not indirects: return {'mean': np.nan, 'ci_lower': np.nan, 'ci_upper': np.nan}
    indirects = np.array(indirects)
    return {
        'mean': np.mean(indirects),
        'se': np.std(indirects, ddof=1),
        'ci_lower': np.percentile(indirects, 2.5),
        'ci_upper': np.percentile(indirects, 97.5)
    }


# ==================== 交互特征生成 ====================
def generate_interaction_features(df, interaction_pairs):
    df_new = df.copy()
    new_feature_names = []
    for feat1, feat2 in interaction_pairs:
        if feat1 in df.columns and feat2 in df.columns:
            new_name = f"{feat1}_x_{feat2}"
            df_new[new_name] = df[feat1] * df[feat2]
            new_feature_names.append(new_name)
    return df_new, new_feature_names


# ==================== 保存图形/数据/文本 ====================
def save_plot_data_text(fig, data_dict, description, save_dir, base_name):
    os.makedirs(save_dir, exist_ok=True)
    fig.savefig(os.path.join(save_dir, f"{base_name}.png"), dpi=150, bbox_inches='tight')
    plt.close(fig)
    if data_dict:
        lengths = [len(v) if hasattr(v, '__len__') else 1 for v in data_dict.values()]
        max_len = max(lengths) if lengths else 0
        df = pd.DataFrame()
        for k, v in data_dict.items():
            if not hasattr(v, '__len__'): v = [v]
            arr = np.array(v, dtype=float if np.issubdtype(np.array(v).dtype, np.number) else object)
            if arr.ndim == 0: arr = np.array([arr])
            if len(arr) < max_len: arr = np.pad(arr, (0, max_len - len(arr)), constant_values=np.nan)
            df[k] = arr
        df.to_csv(os.path.join(save_dir, f"{base_name}.csv"), index=False)
    with open(os.path.join(save_dir, f"{base_name}.txt"), 'w', encoding='utf-8') as f:
        f.write(description)


# ==================== 描述文本生成 ====================
def generate_dca_description(thresholds, dca, model_name):
    max_nb = np.max(dca)
    return f"模型: {model_name}\nDCA 最大净获益: {max_nb:.4f}"


def generate_cic_description(thresholds, cic, model_name):
    return f"模型: {model_name}\nCIC 高风险比例范围: {cic[0]:.2f} ~ {cic[-1]:.2f}"


def generate_roc_description(fpr, tpr, roc_auc, model_name):
    return f"模型: {model_name}\nAUC: {roc_auc:.4f}"


def generate_calibration_description(prob_true, prob_pred, brier, model_name):
    mae = np.mean(np.abs(prob_true - prob_pred))
    return f"模型: {model_name}\n校准 MAE: {mae:.4f}, Brier: {brier:.4f}"


def generate_pr_description(precision, recall, ap, model_name):
    return f"模型: {model_name}\nAP: {ap:.4f}"


def generate_combined_dca_description(results, thresholds):
    lines = ["【多模型DCA对比】"]
    for name, data in results.items():
        lines.append(f"{name}: 最大净获益 {np.max(data['dca']):.4f}")
    return "\n".join(lines)


def generate_combined_roc_description(results):
    lines = ["【多模型ROC对比】"]
    for name, data in results.items():
        lines.append(f"{name}: AUC={data['roc'][2]:.4f}")
    return "\n".join(lines)


def generate_combined_calibration_description(results):
    lines = ["【多模型校准对比】"]
    for name, data in results.items():
        prob_true, prob_pred = data['calibration']
        lines.append(f"{name}: MAE={np.mean(np.abs(prob_true - prob_pred)):.4f}")
    return "\n".join(lines)


def generate_combined_pr_description(results):
    lines = ["【多模型PR对比】"]
    for name, data in results.items():
        ap = average_precision_score(data['y_true'], data['y_prob'])
        lines.append(f"{name}: AP={ap:.4f}")
    return "\n".join(lines)


def generate_combined_cic_description(results, thresholds):
    lines = ["【多模型CIC对比】"]
    for name, data in results.items():
        cic = data['cic']
        lines.append(f"{name}: 中位高风险比例={cic[len(thresholds)//2]*100:.1f}%")
    return "\n".join(lines)


def generate_multi_model_grid_description(results, best_model):
    return f"最佳模型: {best_model}\n多模型综合对比图"


def generate_model_nine_grid_description(model_name, data, thresholds, metrics, feature_names, feature_importances=None):
    desc = f"模型: {model_name} 九宫格评估\n"
    desc += f"AUC: {data['roc'][2]:.4f}\n"
    if feature_importances is not None:
        top_idx = np.argsort(feature_importances)[-5:]
        desc += "Top5特征:\n"
        for i in top_idx:
            desc += f"  {feature_names[i]}: {feature_importances[i]:.4f}\n"
    return desc


# ==================== 核心绘图函数（确保模块3/4可导入） ====================
def plot_single_model_curves(model_name, data, thresholds, metrics, save_dir):
    """绘制单个模型的 DCA/CIC/ROC/校准/PR 曲线"""
    # DCA
    fig, ax = plt.subplots()
    ax.plot(thresholds, data['dca'], label=model_name)
    ax.plot(thresholds, np.zeros_like(thresholds), 'k--')
    ax.set_title('DCA')
    save_plot_data_text(fig, {'threshold': thresholds, 'net_benefit': data['dca']},
                        generate_dca_description(thresholds, data['dca'], model_name),
                        save_dir, f"{model_name}_dca")
    # CIC
    fig, ax = plt.subplots()
    ax.plot(thresholds, data['cic'], color='orange')
    ax.set_title('CIC')
    save_plot_data_text(fig, {'threshold': thresholds, 'proportion': data['cic']},
                        generate_cic_description(thresholds, data['cic'], model_name),
                        save_dir, f"{model_name}_cic")
    # ROC
    fpr, tpr, roc_auc = data['roc']
    fig, ax = plt.subplots()
    ax.plot(fpr, tpr, label=f'AUC={roc_auc:.3f}')
    ax.plot([0, 1], [0, 1], 'k--')
    ax.set_title('ROC')
    save_plot_data_text(fig, {'fpr': fpr, 'tpr': tpr},
                        generate_roc_description(fpr, tpr, roc_auc, model_name),
                        save_dir, f"{model_name}_roc")
    # Calibration
    prob_true, prob_pred = data['calibration']
    fig, ax = plt.subplots()
    ax.plot(prob_pred, prob_true, 'o-')
    ax.plot([0, 1], [0, 1], 'k:')
    ax.set_title('Calibration')
    save_plot_data_text(fig, {'predicted': prob_pred, 'observed': prob_true},
                        generate_calibration_description(prob_true, prob_pred, metrics['Brier'], model_name),
                        save_dir, f"{model_name}_calibration")
    # PR
    precision, recall = data['pr']
    fig, ax = plt.subplots()
    ax.plot(recall, precision)
    ax.set_title('PR Curve')
    ap = average_precision_score(data['y_true'], data['y_prob'])
    save_plot_data_text(fig, {'recall': recall, 'precision': precision},
                        generate_pr_description(precision, recall, ap, model_name),
                        save_dir, f"{model_name}_pr")


def plot_combined_curves(results, thresholds, save_dir):
    """绘制多模型对比曲线"""
    # DCA
    fig, ax = plt.subplots(figsize=(10, 8))
    for name in results:
        ax.plot(thresholds, results[name]['dca'], label=name)
    ax.plot(thresholds, np.zeros_like(thresholds), 'k--')
    ax.set_title('DCA Comparison')
    save_plot_data_text(fig, {}, generate_combined_dca_description(results, thresholds), save_dir, 'combined_dca')
    # ROC
    fig, ax = plt.subplots(figsize=(10, 8))
    for name in results:
        fpr, tpr, auc_val = results[name]['roc']
        ax.plot(fpr, tpr, label=f'{name} (AUC={auc_val:.3f})')
    ax.plot([0, 1], [0, 1], 'k--')
    ax.set_title('ROC Comparison')
    save_plot_data_text(fig, {}, generate_combined_roc_description(results), save_dir, 'combined_roc')
    # Calibration
    fig, ax = plt.subplots(figsize=(10, 8))
    for name in results:
        prob_true, prob_pred = results[name]['calibration']
        ax.plot(prob_pred, prob_true, 'o-', label=name)
    ax.plot([0, 1], [0, 1], 'k:')
    ax.set_title('Calibration Comparison')
    save_plot_data_text(fig, {}, generate_combined_calibration_description(results), save_dir, 'combined_calibration')
    # PR
    fig, ax = plt.subplots(figsize=(10, 8))
    for name in results:
        precision, recall = results[name]['pr']
        ax.plot(recall, precision, label=name)
    ax.set_title('PR Comparison')
    save_plot_data_text(fig, {}, generate_combined_pr_description(results), save_dir, 'combined_pr')
    # CIC
    fig, ax = plt.subplots(figsize=(10, 8))
    for name in results:
        ax.plot(thresholds, results[name]['cic'], label=name)
    ax.set_title('CIC Comparison')
    save_plot_data_text(fig, {}, generate_combined_cic_description(results, thresholds), save_dir, 'combined_cic')


def plot_model_nine_grid(model_name, data, thresholds, feature_names, metrics, save_dir):
    """绘制单模型九宫格评估图"""
    fig, axes = plt.subplots(3, 3, figsize=(18, 16))
    # DCA
    axes[0, 0].plot(thresholds, data['dca'])
    axes[0, 0].set_title('DCA')
    # CIC
    axes[0, 1].plot(thresholds, data['cic'])
    axes[0, 1].set_title('CIC')
    # ROC
    fpr, tpr, auc_val = data['roc']
    axes[0, 2].plot(fpr, tpr)
    axes[0, 2].plot([0, 1], [0, 1], 'k--')
    axes[0, 2].set_title(f'ROC (AUC={auc_val:.3f})')
    # Calibration
    prob_true, prob_pred = data['calibration']
    axes[1, 0].plot(prob_pred, prob_true, 'o-')
    axes[1, 0].plot([0, 1], [0, 1], 'k:')
    axes[1, 0].set_title('Calibration')
    # Confusion Matrix
    ConfusionMatrixDisplay(data['cm']).plot(ax=axes[1, 1], cmap='Blues', colorbar=False)
    axes[1, 1].set_title('Confusion Matrix')
    # Probability Distribution
    axes[1, 2].hist(data['y_prob'], bins=30, alpha=0.7)
    # PR
    precision, recall = data['pr']
    axes[2, 0].plot(recall, precision)
    axes[2, 0].set_title('PR Curve')
    # Feature Importance (if any)
    if data.get('feature_importances') is not None:
        imp = data['feature_importances']
        top_idx = np.argsort(imp)[-10:]
        axes[2, 1].barh([feature_names[i] for i in top_idx], imp[top_idx])
        axes[2, 1].set_title('Top10 Features')
    else:
        axes[2, 1].set_visible(False)
    axes[2, 2].axis('off')
    plt.suptitle(f'{model_name} 九宫格评估')
    plt.tight_layout()
    fig.savefig(os.path.join(save_dir, f"{model_name}_9grid.png"), dpi=150, bbox_inches='tight')
    plt.close(fig)


def encode_features(df_raw, var_types, ordinal_mappings):
    """编码特征，返回 DataFrame"""
    encoded_parts = []
    encoded_feature_names = []
    for col in df_raw.columns:
        vt = var_types.get(col, 'nominal')
        data = df_raw[col]
        if vt in ['numeric', 'binary']:
            encoded_parts.append(data.astype(float).values.reshape(-1, 1))
            encoded_feature_names.append(col)
        elif vt == 'ordinal':
            if col in ordinal_mappings:
                mapped = data.map(ordinal_mappings[col]).fillna(-1).astype(int)
                encoded_parts.append(mapped.values.reshape(-1, 1))
                encoded_feature_names.append(col)
            else:
                le = LabelEncoder()
                encoded_parts.append(le.fit_transform(data.astype(str)).reshape(-1, 1))
                encoded_feature_names.append(col)
        elif vt == 'nominal':
            ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
            encoded = ohe.fit_transform(data.values.reshape(-1, 1))
            cats = ohe.categories_[0]
            encoded_parts.append(encoded)
            encoded_feature_names.extend([f"{col}_{cat}" for cat in cats])
    X = np.hstack(encoded_parts)
    return pd.DataFrame(X, columns=encoded_feature_names)