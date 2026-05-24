#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
公共工具函数库（扩展版 V2.0）
================================================================================
本工具库为钓鱼邮件中招风险预测系统的所有模块提供通用函数支持，包括：
    - 绘图风格设置与中文字体配置
    - 机器学习模型评估指标计算
    - 临床决策曲线（DCA）、临床影响曲线（CIC）计算
    - 各类可视化图表（单模型曲线、多模型对比、九宫格）的绘制与保存
    - 数据泄漏检测相关函数
    - 核心变量分析专用函数（描述统计、相关性、条件概率、桑基图准备等）
    - 新增：中介效应分析辅助函数（Bootstrap法、Sobel检验）
    - 新增：交互特征生成与命名函数

版本历史：
    - V1.0 (2026-04-09)：原版，支持8个学生背景特征
    - V2.0 (2026-04-14)：扩展版，新增学生/导师行为特征支持，增加中介分析和交互特征工具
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
    """
    设置绘图风格和字体，确保中文字符正常显示。
    此函数应在所有绘图模块的开头调用。
    注意：由于服务器无图形界面，后端已在各模块中强制设置为'Agg'，
         此处仅负责样式和字体设置。
    """
    plt.style.use('seaborn-v0_8-whitegrid')
    sns.set_palette('husl')
    
    # 设置中文字体，优先使用系统已安装的中文字体
    plt.rcParams['font.sans-serif'] = [
        'Noto Sans CJK SC',
        'Noto Sans CJK TC',
        'Noto Sans CJK JP',
        'Droid Sans Fallback',
        'DejaVu Sans',
        'SimHei',          # Windows 黑体
        'Microsoft YaHei', # Windows 微软雅黑
    ]
    plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号


# ==================== 指标计算 ====================
def calculate_metrics(y_true, y_prob, y_pred):
    """
    计算一系列分类模型评估指标。

    参数：
        y_true : array-like, 真实标签 (0/1)
        y_prob : array-like, 预测为正类的概率
        y_pred : array-like, 预测类别 (0/1)

    返回：
        metrics : dict, 包含以下指标：
            - Accuracy : 准确率
            - Precision : 精确率
            - Recall : 召回率（灵敏度）
            - F1 : F1分数
            - AUC : ROC曲线下面积
            - Brier : Brier分数（概率校准指标）
            - LogLoss : 对数损失
            - Kappa : Cohen's Kappa系数
            - MCC : Matthews相关系数
            - AP : 平均精确率（PR曲线下面积）
    """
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
    """
    计算决策曲线分析（DCA）的净获益。

    参数：
        y_true : array-like, 真实标签
        y_prob : array-like, 预测为正类的概率
        thresholds : array-like, 阈值概率序列（通常在0到1之间）

    返回：
        net_benefit : np.ndarray, 各阈值下的净获益值
    """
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
    """
    计算临床影响曲线（CIC）的高风险人群比例。

    参数：
        y_prob : array-like, 预测为正类的概率
        thresholds : array-like, 阈值序列

    返回：
        proportion : np.ndarray, 各阈值下被判定为高风险（概率≥阈值）的样本比例
    """
    return np.array([np.mean(y_prob >= thresh) for thresh in thresholds])


# ==================== 数据泄漏检测函数 ====================
def detect_data_leakage(df_features, y, feature_names, output_dir):
    """
    检测特征与结局变量之间是否存在异常强相关（数据泄漏）。

    该函数计算每个特征与结局变量的点双列相关系数，并绘制特征间相关性热力图，
    生成泄漏检测报告。若发现相关系数绝对值大于0.8的特征，将发出警告。

    参数：
        df_features : pd.DataFrame, 特征矩阵（已编码）
        y : array-like, 结局变量
        feature_names : list, 特征名称列表
        output_dir : str, 输出目录路径

    返回：
        corr_df : pd.DataFrame, 包含每个特征与结局的相关系数和p值
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 计算每个特征与 y 的相关系数
    correlations = []
    for col in feature_names:
        x = df_features[col].values
        # 使用点双列相关（适用于二分类结局与连续/有序特征）
        try:
            corr, pval = pointbiserialr(y, x)
        except Exception:
            corr, pval = np.nan, np.nan
        correlations.append({'Feature': col, 'Correlation_with_MULTI_HIT': corr, 'p_value': pval})
    
    corr_df = pd.DataFrame(correlations)
    corr_df = corr_df.sort_values('Correlation_with_MULTI_HIT', key=abs, ascending=False)
    corr_csv = os.path.join(output_dir, 'feature_outcome_correlation.csv')
    corr_df.to_csv(corr_csv, index=False)
    
    # 绘制特征间相关性热力图
    plt.figure(figsize=(12, 8))
    corr_matrix = df_features.corr()
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, cmap='coolwarm', center=0, 
                annot=False, fmt='.2f', linewidths=0.5)
    plt.title('特征相关性矩阵（特征间）')
    plt.tight_layout()
    heatmap_path = os.path.join(output_dir, 'feature_correlation_heatmap.png')
    plt.savefig(heatmap_path, dpi=150)
    plt.close()
    
    # 生成泄漏检测报告
    report_lines = []
    report_lines.append("=" * 70)
    report_lines.append("数据泄漏检测报告")
    report_lines.append("=" * 70)
    report_lines.append(f"生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append("")
    report_lines.append("【特征与结局变量 MULTI_HIT 的相关性】")
    report_lines.append("（点双列相关系数，绝对值越接近1表示越可能泄漏）")
    report_lines.append("-" * 50)
    for _, row in corr_df.iterrows():
        corr_val = row['Correlation_with_MULTI_HIT']
        p_val = row['p_value']
        flag = ""
        if abs(corr_val) > 0.8:
            flag = " ⚠️ 高度可疑泄漏"
        elif abs(corr_val) > 0.5:
            flag = " ⚠️ 中度可疑"
        report_lines.append(f"  {row['Feature']}: {corr_val:.4f} (p={p_val:.4e}){flag}")
    
    # 找出强相关特征
    high_corr = corr_df[abs(corr_df['Correlation_with_MULTI_HIT']) > 0.8]
    if not high_corr.empty:
        report_lines.append("")
        report_lines.append("【⚠️ 严重警告】以下特征与结局变量相关性过高（>0.8），强烈建议排除：")
        for feat in high_corr['Feature'].values:
            report_lines.append(f"  - {feat}")
        report_lines.append("请检查这些特征是否直接或间接包含了结局信息。")
    
    report_lines.append("")
    report_lines.append("=" * 70)
    
    report_path = os.path.join(output_dir, 'data_leakage_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(report_lines))
    
    return corr_df


def save_dataframe_with_info(df, name, output_dir, description=""):
    """
    保存DataFrame为CSV，同时生成一个包含描述信息的TXT文件。

    参数：
        df : pd.DataFrame, 要保存的数据框
        name : str, 文件名前缀（不含扩展名）
        output_dir : str, 保存目录
        description : str, 对该数据的文字描述
    """
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, f"{name}.csv")
    df.to_csv(csv_path, index=False)
    
    info_path = os.path.join(output_dir, f"{name}_info.txt")
    with open(info_path, 'w', encoding='utf-8') as f:
        f.write(f"DataFrame: {name}\n")
        f.write(f"形状: {df.shape}\n")
        f.write(f"列名: {list(df.columns)}\n")
        f.write(f"描述: {description}\n")
        f.write(f"保存时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("\n前5行预览:\n")
        f.write(df.head().to_string())
    
    return csv_path


def print_cross_tab_with_chi2(df, feature_col, target_col, output_dir):
    """
    打印分类变量与二分类结局的交叉表，并进行卡方检验。

    参数：
        df : pd.DataFrame, 数据框
        feature_col : str, 特征列名
        target_col : str, 结局列名（二分类）
        output_dir : str, 输出目录

    返回：
        cross_tab : pd.DataFrame, 交叉表（含边际总计）
        p : float, 卡方检验p值
    """
    cross_tab = pd.crosstab(df[feature_col], df[target_col], margins=True, margins_name="总计")
    # 卡方检验（去除边际）
    table = pd.crosstab(df[feature_col], df[target_col])
    chi2, p, dof, expected = chi2_contingency(table)
    
    report = []
    report.append(f"特征: {feature_col} vs 结局: {target_col}")
    report.append("-" * 50)
    report.append("交叉表:")
    report.append(cross_tab.to_string())
    report.append(f"\n卡方检验: chi2={chi2:.4f}, p={p:.4e}, 自由度={dof}")
    if p < 0.05:
        report.append("结论: 特征与结局显著相关 (p<0.05)，需警惕泄漏风险。")
    else:
        report.append("结论: 特征与结局无显著相关。")
    
    out_path = os.path.join(output_dir, f"crosstab_{feature_col}.txt")
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(report))
    
    return cross_tab, p


# ==================== 核心变量分析专用函数 ====================
def cramers_v(confusion_matrix):
    """
    计算 Cramér's V 系数，用于衡量两个分类变量之间的关联强度。

    参数：
        confusion_matrix : 二维列联表（numpy数组或DataFrame）

    返回：
        v : float, Cramér's V 系数，取值范围 [0, 1]
    """
    chi2 = chi2_contingency(confusion_matrix)[0]
    n = confusion_matrix.sum().sum()
    phi2 = chi2 / n
    r, k = confusion_matrix.shape
    phi2corr = max(0, phi2 - ((r-1)*(k-1))/(n-1))
    rcorr = r - ((r-1)**2)/(n-1)
    kcorr = k - ((k-1)**2)/(n-1)
    if min(rcorr, kcorr) > 0:
        return np.sqrt(phi2corr / min((r-1), (k-1)))
    else:
        return 0.0


def calculate_cond_prob_risk_ratio(df, exposure_col, outcome_col, outcome_positive='Y'):
    """
    计算暴露变量不同水平下的条件概率及风险比（Risk Ratio）。

    参数：
        df : pandas DataFrame
        exposure_col : str, 暴露变量列名（如 'T_MAX_TYPE'）
        outcome_col : str, 结局变量列名（如 'MULTI_HIT'）
        outcome_positive : str, 结局变量的阳性值（如 'Y'）

    返回：
        result_df : pandas DataFrame, 包含各水平样本量、阳性数、条件概率、风险比（以最低水平为参照）
    """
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
        result.append({
            exposure_col: level,
            'N': n,
            'N_positive': n_pos,
            'Probability': prob,
            'Risk_Ratio': np.nan
        })
    
    result_df = pd.DataFrame(result).sort_values(exposure_col)
    if len(result_df) > 0:
        ref_prob = result_df.iloc[0]['Probability']
        if ref_prob > 0:
            result_df['Risk_Ratio'] = result_df['Probability'] / ref_prob
    return result_df


def prepare_sankey_data(df, source_col, target_col, value_col=None):
    """
    为 Plotly 桑基图准备节点和链接数据。

    参数：
        df : pd.DataFrame, 数据框
        source_col : str, 源节点列名
        target_col : str, 目标节点列名
        value_col : str, 可选的流量值列名，若为None则按计数

    返回：
        dict : {'nodes': 节点列表, 'links': 链接列表（含source, target, value）}
    """
    if value_col is None:
        flow_df = df.groupby([source_col, target_col]).size().reset_index(name='count')
        value_col = 'count'
    else:
        flow_df = df[[source_col, target_col, value_col]].copy()
    
    # 获取所有唯一节点
    nodes = list(pd.unique(flow_df[[source_col, target_col]].values.ravel('K')))
    node_to_idx = {node: i for i, node in enumerate(nodes)}
    
    links = []
    for _, row in flow_df.iterrows():
        links.append({
            'source': node_to_idx[row[source_col]],
            'target': node_to_idx[row[target_col]],
            'value': row[value_col]
        })
    
    return {'nodes': nodes, 'links': links}


def plot_correlation_heatmap_core(df, columns, method='spearman', figsize=(12, 10), 
                                  save_path=None, annot=True):
    """
    绘制核心变量的相关性热力图。

    参数：
        df : pd.DataFrame, 数据框
        columns : list, 要分析的列名列表
        method : str, 相关性计算方法 ('pearson', 'spearman', 'kendall')
        figsize : tuple, 图像尺寸
        save_path : str, 保存路径，若为None则不保存
        annot : bool, 是否在格子上标注相关系数

    返回：
        fig : matplotlib Figure对象
        corr_matrix : pd.DataFrame, 相关系数矩阵
    """
    data = df[columns].copy()
    # 将分类变量转换为数值编码
    for col in columns:
        if data[col].dtype == 'object' or data[col].dtype.name == 'category':
            data[col] = data[col].astype('category').cat.codes
    
    corr_matrix = data.corr(method=method)
    
    fig, ax = plt.subplots(figsize=figsize)
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, cmap='RdBu_r', center=0,
                annot=annot, fmt='.2f', linewidths=0.5, square=True,
                cbar_kws={"shrink": 0.8})
    ax.set_title(f'核心变量相关性矩阵 (method={method})', fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    return fig, corr_matrix


def ordered_corr_matrix(df, columns, method='spearman'):
    """
    计算有序/混合类型变量的相关性矩阵（返回DataFrame）。

    参数：
        df : pd.DataFrame
        columns : list, 列名列表
        method : str, 相关性方法

    返回：
        pd.DataFrame, 相关系数矩阵
    """
    data = df[columns].copy()
    for col in columns:
        if data[col].dtype == 'object' or data[col].dtype.name == 'category':
            data[col] = data[col].astype('category').cat.codes
    return data.corr(method=method)


# ==================== 新增：中介效应分析辅助函数 ====================
def sobel_test(a, b, se_a, se_b):
    """
    执行 Sobel 检验，用于检验中介效应的显著性。

    参数：
        a : float, 处理变量对中介变量的回归系数
        b : float, 中介变量对结局变量的回归系数（控制处理变量后）
        se_a : float, a的标准误
        se_b : float, b的标准误

    返回：
        dict : 包含间接效应估计值、Sobel检验统计量z值、p值
    """
    indirect_effect = a * b
    se_indirect = np.sqrt(b**2 * se_a**2 + a**2 * se_b**2)
    z = indirect_effect / se_indirect if se_indirect > 0 else 0
    p = 2 * (1 - norm.cdf(np.abs(z)))
    return {
        'indirect_effect': indirect_effect,
        'se_indirect': se_indirect,
        'z_value': z,
        'p_value': p
    }


def bootstrap_mediation(X, T, M, Y, model_y, model_m, n_bootstrap=500, random_state=None):
    """
    使用 Bootstrap 方法估计中介效应（间接效应）的置信区间。

    此函数假设处理变量 T 为连续或二分类，中介变量 M 和结局 Y 均为连续变量。
    对于二分类结局，建议在外部使用合适的模型（如逻辑回归）并提取系数。

    参数：
        X : array-like, 协变量矩阵（不包括 T 和 M）
        T : array-like, 处理变量
        M : array-like, 中介变量
        Y : array-like, 结局变量
        model_y : 已拟合的结局模型对象（需包含 predict 方法，或使用 statsmodels）
        model_m : 已拟合的中介模型对象
        n_bootstrap : int, Bootstrap 重抽样次数
        random_state : int, 随机种子

    返回：
        dict : 包含间接效应的均值、标准误、95%置信区间上下界
    """
    np.random.seed(random_state)
    n = len(Y)
    indirect_effects = []
    
    for _ in range(n_bootstrap):
        # 有放回抽样
        idx = np.random.choice(n, n, replace=True)
        X_boot = X[idx]
        T_boot = T[idx]
        M_boot = M[idx]
        Y_boot = Y[idx]
        
        try:
            # 重新拟合中介模型： M ~ T + X
            model_m_boot = clone_model(model_m)
            model_m_boot.fit(np.column_stack([T_boot, X_boot]), M_boot)
            # 重新拟合结局模型： Y ~ T + M + X
            model_y_boot = clone_model(model_y)
            model_y_boot.fit(np.column_stack([T_boot, M_boot, X_boot]), Y_boot)
            
            # 提取系数 a 和 b
            # 注意：这里假设模型具有 coef_ 属性（如线性回归）
            a = model_m_boot.coef_[0]  # T 的系数
            # 在结局模型中，M 的系数通常是第二个（若特征顺序为 [T, M, X...]）
            b = model_y_boot.coef_[1]  # M 的系数
            indirect_effects.append(a * b)
        except Exception:
            continue
    
    if len(indirect_effects) == 0:
        return {'mean': np.nan, 'se': np.nan, 'ci_lower': np.nan, 'ci_upper': np.nan}
    
    indirect_effects = np.array(indirect_effects)
    mean_effect = np.mean(indirect_effects)
    se_effect = np.std(indirect_effects, ddof=1)
    ci_lower = np.percentile(indirect_effects, 2.5)
    ci_upper = np.percentile(indirect_effects, 97.5)
    
    return {
        'mean': mean_effect,
        'se': se_effect,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'bootstrap_samples': indirect_effects
    }


def clone_model(model):
    """
    克隆一个具有相同参数的新模型实例。
    适用于 sklearn 兼容的模型。
    """
    from sklearn.base import clone
    return clone(model)


# ==================== 新增：交互特征生成函数 ====================
def generate_interaction_features(df, interaction_pairs):
    """
    根据指定的特征对生成交互项（乘积），并返回扩展后的DataFrame。

    参数：
        df : pd.DataFrame, 原始数据框（特征已编码为数值）
        interaction_pairs : list of tuple, 如 [('T_MAX_TYPE', 'S_MAX_TYPE')]

    返回：
        df_new : pd.DataFrame, 包含原始列和新增交互项列的数据框
        new_feature_names : list, 新增的交互项列名列表
    """
    df_new = df.copy()
    new_feature_names = []
    for feat1, feat2 in interaction_pairs:
        if feat1 in df.columns and feat2 in df.columns:
            new_name = f"{feat1}_x_{feat2}"
            df_new[new_name] = df[feat1] * df[feat2]
            new_feature_names.append(new_name)
    return df_new, new_feature_names


# ==================== 保存图形、数据、文本 ====================
def save_plot_data_text(fig, data_dict, description, save_dir, base_name):
    """
    保存图形（PNG）、数据（CSV）和解读文本（TXT）。

    参数：
        fig : matplotlib.figure.Figure, 图形对象
        data_dict : dict, 要保存的数据，键为列名，值为数组或标量
        description : str, 对图形和数据的文字解读
        save_dir : str, 保存目录
        base_name : str, 文件名前缀（不含扩展名）
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # 保存图形
    plot_path = os.path.join(save_dir, f"{base_name}.png")
    fig.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    # 保存数据
    if data_dict:
        # 处理长度不一致的情况，填充NaN
        lengths = []
        for v in data_dict.values():
            if hasattr(v, '__len__'):
                lengths.append(len(v))
            else:
                lengths.append(1)
        max_len = max(lengths) if lengths else 0
        
        df_dict = {}
        for k, v in data_dict.items():
            if not hasattr(v, '__len__'):
                v = [v]
            arr = np.array(v)
            if arr.ndim == 0:
                arr = np.array([arr])
            if np.issubdtype(arr.dtype, np.number):
                arr = arr.astype(float)
                if len(arr) < max_len:
                    arr = np.pad(arr, (0, max_len - len(arr)), constant_values=np.nan)
            else:
                arr = arr.astype(object)
                if len(arr) < max_len:
                    arr = np.pad(arr, (0, max_len - len(arr)), constant_values='')
            df_dict[k] = arr
        
        df = pd.DataFrame(df_dict)
        data_path = os.path.join(save_dir, f"{base_name}.csv")
        df.to_csv(data_path, index=False)
    
    # 保存解读文本
    text_path = os.path.join(save_dir, f"{base_name}.txt")
    with open(text_path, 'w', encoding='utf-8') as f:
        f.write(description)


# ==================== 以下为描述文本生成函数（保持兼容） ====================
def generate_dca_description(thresholds, dca, model_name):
    max_nb = np.max(dca)
    pos_mask = dca > 0
    if np.any(pos_mask):
        thresh_min = thresholds[np.where(pos_mask)[0][0]]
        thresh_max = thresholds[np.where(pos_mask)[0][-1]]
        range_desc = f"在阈值 {thresh_min:.2f} ~ {thresh_max:.2f} 范围内净获益为正"
    else:
        range_desc = "在所有评估阈值下净获益均不大于0"
    desc = f"模型: {model_name}\n"
    desc += "【DCA曲线 - 决策曲线分析】\n"
    desc += "决策曲线分析（DCA）展示了在不同阈值概率下使用该模型进行干预的净获益。\n"
    desc += f"净获益最高为 {max_nb:.4f}，{range_desc}。\n"
    desc += "净获益为正表示使用模型指导干预比'全部干预'或'全部不干预'更优。\n"
    return desc


def generate_cic_description(thresholds, cic, model_name):
    start_risk = cic[0] * 100
    end_risk = cic[-1] * 100
    desc = f"模型: {model_name}\n"
    desc += "【CIC曲线 - 临床影响曲线】\n"
    desc += "临床影响曲线（CIC）展示了不同阈值下被模型判定为高风险的人群比例。\n"
    desc += f"当阈值从 {thresholds[0]:.2f} 增加到 {thresholds[-1]:.2f} 时，高风险人群比例从 {start_risk:.1f}% 降至 {end_risk:.1f}%。\n"
    desc += "该曲线有助于决策者根据资源选择合适阈值进行针对性干预。\n"
    return desc


def generate_roc_description(fpr, tpr, roc_auc, model_name):
    desc = f"模型: {model_name}\n"
    desc += "【ROC曲线 - 受试者工作特征曲线】\n"
    desc += f"曲线下面积（AUC）为 {roc_auc:.4f}，反映了模型的区分能力。\n"
    if roc_auc >= 0.9:
        desc += "AUC ≥ 0.9，区分能力优秀。\n"
    elif roc_auc >= 0.8:
        desc += "AUC 0.8~0.9，区分能力良好。\n"
    elif roc_auc >= 0.7:
        desc += "AUC 0.7~0.8，区分能力中等。\n"
    else:
        desc += "AUC < 0.7，区分能力较差。\n"
    return desc


def generate_calibration_description(prob_true, prob_pred, brier, model_name):
    calib_mae = np.mean(np.abs(prob_true - prob_pred))
    desc = f"模型: {model_name}\n"
    desc += "【校准曲线】\n"
    desc += "校准曲线展示了预测概率与实际发生风险的一致性。\n"
    desc += f"平均绝对校准误差为 {calib_mae:.4f}，Brier分数为 {brier:.4f}（理想值接近0）。\n"
    desc += "Brier分数越接近0，模型的整体校准度越好。\n"
    return desc


def generate_pr_description(precision, recall, ap, model_name):
    desc = f"模型: {model_name}\n"
    desc += "【PR曲线 - 精确率-召回率曲线】\n"
    desc += f"平均精确率（AP）为 {ap:.4f}。\n"
    desc += "PR曲线在类别不平衡时比ROC曲线更敏感，AP越高表示模型在多次中招学生上的表现越好。\n"
    return desc


def generate_combined_dca_description(results, thresholds):
    lines = ["【多模型DCA曲线对比】"]
    for name, data in results.items():
        dca = data['dca']
        max_nb = np.max(dca)
        lines.append(f"- {name}: 最大净获益 {max_nb:.4f}")
    return "\n".join(lines)


def generate_combined_roc_description(results):
    lines = ["【多模型ROC曲线对比】"]
    for name, data in results.items():
        auc_val = data['roc'][2]
        lines.append(f"- {name}: AUC = {auc_val:.4f}")
    best = max(results, key=lambda x: results[x]['roc'][2])
    lines.append(f"最佳模型: {best}")
    return "\n".join(lines)


def generate_combined_calibration_description(results):
    lines = ["【多模型校准曲线对比】"]
    for name, data in results.items():
        prob_true, prob_pred = data['calibration']
        mae = np.mean(np.abs(prob_true - prob_pred))
        lines.append(f"- {name}: 平均绝对校准误差 = {mae:.4f}")
    return "\n".join(lines)


def generate_combined_pr_description(results):
    lines = ["【多模型PR曲线对比】"]
    for name, data in results.items():
        y_true = data['y_true']
        y_prob = data['y_prob']
        ap = average_precision_score(y_true, y_prob)
        lines.append(f"- {name}: AP = {ap:.4f}")
    return "\n".join(lines)


def generate_combined_cic_description(results, thresholds):
    lines = ["【多模型CIC曲线对比】"]
    for name, data in results.items():
        cic = data['cic']
        high_risk_at_median = cic[len(thresholds)//2] * 100
        lines.append(f"- {name}: 中位阈值时高风险人群比例 = {high_risk_at_median:.1f}%")
    return "\n".join(lines)


def generate_multi_model_grid_description(results, best_model):
    desc = f"【多模型综合对比九宫格】\n"
    desc += f"基于AUC选择的最佳模型: {best_model}\n"
    desc += "各子图说明:\n"
    desc += "1. DCA对比: 不同模型的净获益曲线\n"
    desc += "2. ROC对比: 不同模型的ROC曲线及AUC\n"
    desc += "3. CIC对比: 不同模型的高风险人群比例\n"
    desc += "4. 校准曲线对比: 模型的校准能力\n"
    desc += "5. 最佳模型的混淆矩阵\n"
    desc += "6. PR曲线对比\n"
    desc += "7. 概率分布对比: 模型预测概率的核密度估计\n"
    desc += "8. 特征重要性对比: 树模型平均前5特征\n"
    return desc


def generate_model_nine_grid_description(model_name, data, thresholds, metrics, feature_names, feature_importances=None):
    desc = f"模型: {model_name} 综合评估九宫格\n"
    desc += "=" * 50 + "\n"
    desc += "各子图关键信息:\n"
    max_nb = np.max(data['dca'])
    desc += f"1. DCA: 最大净获益 {max_nb:.4f}\n"
    start_risk = data['cic'][0]*100
    end_risk = data['cic'][-1]*100
    desc += f"2. CIC: 高风险人群比例从 {start_risk:.1f}% 到 {end_risk:.1f}%\n"
    auc_val = data['roc'][2]
    desc += f"3. ROC: AUC = {auc_val:.4f}\n"
    prob_true, prob_pred = data['calibration']
    mae = np.mean(np.abs(prob_true - prob_pred))
    desc += f"4. Calibration: 平均绝对校准误差 {mae:.4f}, Brier={metrics['Brier']:.4f}\n"
    tn, fp, fn, tp = data['cm'].ravel()
    desc += f"5. Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}\n"
    desc += f"6. 预测概率分布: 略\n"
    ap = average_precision_score(data['y_true'], data['y_prob'])
    desc += f"7. PR: AP = {ap:.4f}\n"
    if feature_importances is not None:
        imp = feature_importances
        top_idx = np.argsort(imp)[-5:][::-1]
        desc += "8. Top5特征重要性:\n"
        for idx in top_idx:
            desc += f"   - {feature_names[idx]}: {imp[idx]:.4f}\n"
    else:
        desc += "8. 该模型无法提供特征重要性。\n"
    return desc


# ==================== 绘图函数 ====================
def plot_single_model_curves(model_name, data, thresholds, metrics, save_dir):
    """为单个模型生成5种评价曲线图，并保存数据+解读文本"""
    # DCA
    fig_dca = plt.figure(figsize=(6, 5))
    plt.plot(thresholds, data['dca'], label=model_name, color='blue')
    plt.plot(thresholds, np.zeros_like(thresholds), 'k--', label='Treat all')
    plt.xlabel('Threshold Probability')
    plt.ylabel('Net Benefit')
    plt.title(f'Decision Curve Analysis - {model_name}')
    plt.legend()
    plt.tight_layout()
    dca_dict = {'threshold': thresholds, 'net_benefit': data['dca']}
    desc_dca = generate_dca_description(thresholds, data['dca'], model_name)
    save_plot_data_text(fig_dca, dca_dict, desc_dca, save_dir, f"{model_name}_dca")
    
    # CIC
    fig_cic = plt.figure(figsize=(6, 5))
    plt.plot(thresholds, data['cic'], color='orange')
    plt.xlabel('Threshold Probability')
    plt.ylabel('Proportion of High Risk')
    plt.title(f'Clinical Impact Curve - {model_name}')
    plt.tight_layout()
    cic_dict = {'threshold': thresholds, 'proportion_high_risk': data['cic']}
    desc_cic = generate_cic_description(thresholds, data['cic'], model_name)
    save_plot_data_text(fig_cic, cic_dict, desc_cic, save_dir, f"{model_name}_cic")
    
    # ROC
    fig_roc = plt.figure(figsize=(6, 5))
    fpr, tpr, roc_auc = data['roc']
    plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.3f}')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {model_name}')
    plt.legend(loc='lower right')
    plt.tight_layout()
    roc_dict = {'fpr': fpr, 'tpr': tpr, 'auc': [roc_auc]*len(fpr)}
    desc_roc = generate_roc_description(fpr, tpr, roc_auc, model_name)
    save_plot_data_text(fig_roc, roc_dict, desc_roc, save_dir, f"{model_name}_roc")
    
    # Calibration
    fig_cal = plt.figure(figsize=(6, 5))
    prob_true, prob_pred = data['calibration']
    plt.plot(prob_pred, prob_true, 'o-', label=model_name)
    plt.plot([0, 1], [0, 1], 'k:')
    plt.xlabel('Mean Predicted Probability')
    plt.ylabel('Fraction of Positives')
    plt.title(f'Calibration Curve - {model_name}')
    plt.tight_layout()
    cal_dict = {'predicted_prob': prob_pred, 'observed_fraction': prob_true}
    desc_cal = generate_calibration_description(prob_true, prob_pred, metrics['Brier'], model_name)
    save_plot_data_text(fig_cal, cal_dict, desc_cal, save_dir, f"{model_name}_calibration")
    
    # PR
    fig_pr = plt.figure(figsize=(6, 5))
    precision, recall = data['pr']
    plt.plot(recall, precision)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'Precision-Recall Curve - {model_name}')
    plt.tight_layout()
    pr_dict = {'recall': recall, 'precision': precision}
    ap = average_precision_score(data['y_true'], data['y_prob'])
    desc_pr = generate_pr_description(precision, recall, ap, model_name)
    save_plot_data_text(fig_pr, pr_dict, desc_pr, save_dir, f"{model_name}_pr")


def plot_combined_curves(results, thresholds, save_dir):
    """绘制所有模型叠加的对比图，并保存数据+解读文本"""
    # DCA
    fig_dca = plt.figure(figsize=(10, 8))
    dca_data = {}
    for name in results:
        dca = results[name]['dca']
        plt.plot(thresholds, dca, label=name)
        dca_data[f'{name}_net_benefit'] = dca
    plt.plot(thresholds, np.zeros_like(thresholds), 'k--')
    plt.xlabel('Threshold Probability')
    plt.ylabel('Net Benefit')
    plt.title('Decision Curve Analysis Comparison')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    dca_dict = {'threshold': thresholds}
    dca_dict.update(dca_data)
    desc_dca = generate_combined_dca_description(results, thresholds)
    save_plot_data_text(fig_dca, dca_dict, desc_dca, save_dir, 'combined_dca')
    
    # CIC
    fig_cic = plt.figure(figsize=(10, 8))
    cic_data = {}
    for name in results:
        cic = results[name]['cic']
        plt.plot(thresholds, cic, label=name)
        cic_data[f'{name}_proportion'] = cic
    plt.xlabel('Threshold Probability')
    plt.ylabel('Proportion of High Risk')
    plt.title('Clinical Impact Curve Comparison')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    cic_dict = {'threshold': thresholds}
    cic_dict.update(cic_data)
    desc_cic = generate_combined_cic_description(results, thresholds)
    save_plot_data_text(fig_cic, cic_dict, desc_cic, save_dir, 'combined_cic')
    
    # ROC
    fig_roc = plt.figure(figsize=(10, 8))
    roc_data = {}
    for name in results:
        fpr, tpr, auc_val = results[name]['roc']
        plt.plot(fpr, tpr, label=f'{name} (AUC={auc_val:.3f})')
        roc_data[f'{name}_fpr'] = fpr
        roc_data[f'{name}_tpr'] = tpr
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve Comparison')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    roc_dict = {name: results[name]['roc'][2] for name in results}
    desc_roc = generate_combined_roc_description(results)
    save_plot_data_text(fig_roc, roc_dict, desc_roc, save_dir, 'combined_roc')
    
    # Calibration
    fig_cal = plt.figure(figsize=(10, 8))
    cal_data = {}
    for name in results:
        prob_true, prob_pred = results[name]['calibration']
        plt.plot(prob_pred, prob_true, 'o-', label=name)
        cal_data[f'{name}_pred'] = prob_pred
        cal_data[f'{name}_true'] = prob_true
    plt.plot([0, 1], [0, 1], 'k:')
    plt.xlabel('Mean Predicted Probability')
    plt.ylabel('Fraction of Positives')
    plt.title('Calibration Curve Comparison')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    cal_mae_dict = {}
    for name in results:
        prob_true, prob_pred = results[name]['calibration']
        cal_mae_dict[name] = np.mean(np.abs(prob_true - prob_pred))
    desc_cal = generate_combined_calibration_description(results)
    save_plot_data_text(fig_cal, cal_mae_dict, desc_cal, save_dir, 'combined_calibration')
    
    # PR
    fig_pr = plt.figure(figsize=(10, 8))
    pr_data = {}
    for name in results:
        precision, recall = results[name]['pr']
        plt.plot(recall, precision, label=name)
        pr_data[f'{name}_recall'] = recall
        pr_data[f'{name}_precision'] = precision
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve Comparison')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    ap_dict = {}
    for name in results:
        ap_dict[name] = average_precision_score(results[name]['y_true'], results[name]['y_prob'])
    desc_pr = generate_combined_pr_description(results)
    save_plot_data_text(fig_pr, ap_dict, desc_pr, save_dir, 'combined_pr')


def plot_model_nine_grid(model_name, data, thresholds, feature_names, metrics, save_dir):
    """为单个模型绘制九宫格综合评估图，并保存数据+解读文本"""
    fig, axes = plt.subplots(3, 3, figsize=(18, 16))
    axes = axes.ravel()
    
    # 1. DCA
    axes[0].plot(thresholds, data['dca'], color='#1f77b4')
    axes[0].plot(thresholds, np.zeros_like(thresholds), 'k--')
    axes[0].set_title('DCA Curve')
    axes[0].set_xlabel('Threshold')
    
    # 2. CIC
    axes[1].plot(thresholds, data['cic'], color='#ff7f0e')
    axes[1].set_title('CIC Curve')
    axes[1].set_xlabel('Threshold')
    
    # 3. ROC
    fpr, tpr, auc_val = data['roc']
    axes[2].plot(fpr, tpr, color='#2ca02c')
    axes[2].plot([0, 1], [0, 1], 'k--')
    axes[2].set_title(f'ROC Curve (AUC={auc_val:.3f})')
    axes[2].set_xlabel('FPR')
    
    # 4. Calibration
    prob_true, prob_pred = data['calibration']
    axes[3].plot(prob_pred, prob_true, 'o-', color='#d62728')
    axes[3].plot([0, 1], [0, 1], 'k:')
    axes[3].set_title('Calibration Curve')
    axes[3].set_xlabel('Predicted')
    
    # 5. Confusion Matrix
    ConfusionMatrixDisplay(data['cm']).plot(ax=axes[4], cmap='Blues', colorbar=False)
    axes[4].set_title('Confusion Matrix')
    
    # 6. Probability Distribution
    axes[5].hist(data['y_prob'], bins=30, color='#9467bd', alpha=0.7, edgecolor='black')
    axes[5].set_title('Predicted Probability Distribution')
    axes[5].set_xlabel('Probability')
    
    # 7. PR Curve
    precision, recall = data['pr']
    axes[6].plot(recall, precision, color='#8c564b')
    axes[6].set_title('PR Curve')
    axes[6].set_xlabel('Recall')
    
    # 8. Feature Importance
    if data['feature_importances'] is not None:
        importances = data['feature_importances']
        indices = np.argsort(importances)[-10:]
        top_features = [feature_names[i] for i in indices]
        top_importances = importances[indices]
        axes[7].barh(top_features, top_importances, color='#e377c2')
        axes[7].set_title('Top 10 Feature Importances')
    else:
        axes[7].text(0.5, 0.5, 'No feature importance', ha='center', va='center')
        axes[7].set_title('Feature Importance')
    axes[7].set_xlabel('Importance')
    
    # 9. 留空
    axes[8].axis('off')
    
    plt.suptitle(f'{model_name} Comprehensive Evaluation', fontsize=16, y=0.98)
    plt.tight_layout()
    
    # 保存数据
    data_dict = {}
    data_dict['dca_threshold'] = thresholds
    data_dict['dca_net_benefit'] = data['dca']
    data_dict['cic_threshold'] = thresholds
    data_dict['cic_proportion'] = data['cic']
    data_dict['roc_fpr'] = fpr
    data_dict['roc_tpr'] = tpr
    data_dict['roc_auc'] = [auc_val]*len(fpr)
    data_dict['cal_pred'] = prob_pred
    data_dict['cal_true'] = prob_true
    tn, fp, fn, tp = data['cm'].ravel()
    data_dict['cm_tn'] = [tn]
    data_dict['cm_fp'] = [fp]
    data_dict['cm_fn'] = [fn]
    data_dict['cm_tp'] = [tp]
    data_dict['prob_values'] = data['y_prob']
    data_dict['pr_recall'] = recall
    data_dict['pr_precision'] = precision
    if data['feature_importances'] is not None:
        importances = data['feature_importances']
        indices = np.argsort(importances)[-10:]
        for i, idx in enumerate(indices):
            data_dict[f'imp_feat_{i+1}'] = [feature_names[idx]]
            data_dict[f'imp_value_{i+1}'] = [importances[idx]]
    
    desc = generate_model_nine_grid_description(
        model_name, data, thresholds, metrics,
        feature_names,
        data['feature_importances'] if data['feature_importances'] is not None else None
    )
    save_plot_data_text(fig, data_dict, desc, save_dir, f"{model_name}_9grid")


def plot_multi_model_grid(results, thresholds, feature_names, metrics_df, save_dir):
    """绘制多模型对比九宫格图，并保存数据+解读文本"""
    auc_scores = {name: results[name]['roc'][2] for name in results if name != 'Ensemble'}
    best_model = max(auc_scores, key=auc_scores.get)
    
    fig = plt.figure(figsize=(20, 20))
    gs = gridspec.GridSpec(3, 3, wspace=0.3, hspace=0.4)
    
    # 1. DCA对比
    ax1 = fig.add_subplot(gs[0, 0])
    for name in results:
        ax1.plot(thresholds, results[name]['dca'], label=name)
    ax1.plot(thresholds, np.zeros_like(thresholds), 'k--')
    ax1.set_title('DCA Comparison')
    ax1.legend(fontsize=8)
    
    # 2. ROC对比
    ax2 = fig.add_subplot(gs[0, 1])
    for name in results:
        fpr, tpr, auc_val = results[name]['roc']
        ax2.plot(fpr, tpr, label=f'{name} ({auc_val:.2f})')
    ax2.plot([0, 1], [0, 1], 'k--')
    ax2.set_title('ROC Comparison')
    ax2.legend(fontsize=8)
    
    # 3. CIC对比
    ax3 = fig.add_subplot(gs[0, 2])
    for name in results:
        ax3.plot(thresholds, results[name]['cic'], label=name)
    ax3.set_title('CIC Comparison')
    ax3.legend(fontsize=8)
    
    # 4. 校准曲线对比
    ax4 = fig.add_subplot(gs[1, 0])
    for name in results:
        prob_true, prob_pred = results[name]['calibration']
        ax4.plot(prob_pred, prob_true, 'o-', label=name)
    ax4.plot([0, 1], [0, 1], 'k:')
    ax4.set_title('Calibration Comparison')
    ax4.legend(fontsize=8)
    
    # 5. 最佳模型的混淆矩阵
    ax5 = fig.add_subplot(gs[1, 1])
    ConfusionMatrixDisplay(results[best_model]['cm']).plot(ax=ax5, cmap='viridis', colorbar=False)
    ax5.set_title(f'Best Model ({best_model}) Confusion Matrix')
    
    # 6. PR对比
    ax6 = fig.add_subplot(gs[1, 2])
    for name in results:
        precision, recall = results[name]['pr']
        ax6.plot(recall, precision, label=name)
    ax6.set_title('PR Comparison')
    ax6.legend(fontsize=8)
    
    # 7. 概率分布对比
    ax7 = fig.add_subplot(gs[2, 0])
    for name in results:
        sns.kdeplot(results[name]['y_prob'], ax=ax7, label=name, bw_adjust=0.5)
    ax7.set_title('Probability Distribution')
    ax7.set_xlabel('Predicted Probability')
    ax7.legend(fontsize=8)
    
    # 8. 特征重要性对比
    ax8 = fig.add_subplot(gs[2, 1])
    tree_models = ['XGBoost', 'LightGBM', 'RandomForest', 'GBDT', 'AdaBoost', 'ExtraTrees']
    imp_dict = {}
    valid_models = []
    for name in tree_models:
        if name in results and results[name]['feature_importances'] is not None:
            imp_dict[name] = results[name]['feature_importances']
            valid_models.append(name)
    if len(valid_models) > 0:
        imp_df = pd.DataFrame(imp_dict, index=feature_names)
        mean_imp = imp_df.mean(axis=1).sort_values(ascending=False).head(5)
        top_features = mean_imp.index.tolist()
        plot_df = imp_df.loc[top_features, valid_models]
        plot_df = plot_df.iloc[::-1]
        plot_df.plot.barh(ax=ax8)
        ax8.set_title('Top5 Feature Importances (avg)')
    else:
        ax8.text(0.5, 0.5, 'No feature importance', ha='center', va='center')
        ax8.set_title('Feature Importance')
    
    # 9. 留空
    ax9 = fig.add_subplot(gs[2, 2])
    ax9.axis('off')
    
    plt.suptitle('Multi-Model Comparison Grid', fontsize=18, y=0.95)
    plt.tight_layout()
    
    # 保存数据
    data_dict = {}
    for name in results:
        data_dict[f'{name}_AUC'] = [results[name]['roc'][2]]
    tn, fp, fn, tp = results[best_model]['cm'].ravel()
    data_dict['best_model_cm_tn'] = [tn]
    data_dict['best_model_cm_fp'] = [fp]
    data_dict['best_model_cm_fn'] = [fn]
    data_dict['best_model_cm_tp'] = [tp]
    for name in results:
        if name in metrics_df.index:
            data_dict[f'{name}_MAPE'] = [metrics_df.loc[name, 'MAPE'] if 'MAPE' in metrics_df.columns else np.nan]
    if len(valid_models) > 0:
        for i, feat in enumerate(top_features):
            data_dict[f'top_feat_{i+1}'] = [feat]
            for m in valid_models:
                data_dict[f'{m}_imp_{feat}'] = [imp_df.loc[feat, m]]
    
    desc = generate_multi_model_grid_description(results, best_model)
    save_plot_data_text(fig, data_dict, desc, save_dir, 'multi_model_9grid')


def encode_features(df_raw, var_types, ordinal_mappings):
    """
    根据 VAR_TYPES 和 ORDINAL_MAPPINGS 对原始 DataFrame 进行编码。
    返回编码后的 DataFrame（列名可能为原始列名或独热编码后生成的列名）。

    注意：此函数主要用于模块1和部署模块的离线预处理。
    数值型和二分类变量直接保留，有序变量按映射转换，无序变量独热编码。
    """
    encoded_parts = []
    encoded_feature_names = []
    
    for col in df_raw.columns:
        vt = var_types.get(col, 'nominal')
        data = df_raw[col]
        
        if vt in ['numeric', 'binary']:
            # 数值型变量：直接转换为浮点数
            encoded_parts.append(data.astype(float).values.reshape(-1, 1))
            encoded_feature_names.append(col)
        
        elif vt == 'ordinal':
            if col in ordinal_mappings:
                mapping = ordinal_mappings[col]
                # 使用映射，缺失值填充为-1（但建议先处理缺失）
                mapped = data.map(mapping).fillna(-1).astype(int)
                encoded_parts.append(mapped.values.reshape(-1, 1))
                encoded_feature_names.append(col)
            else:
                le = LabelEncoder()
                encoded = le.fit_transform(data.astype(str))
                encoded_parts.append(encoded.reshape(-1, 1))
                encoded_feature_names.append(col)
        
        elif vt == 'nominal':
            ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
            encoded = ohe.fit_transform(data.values.reshape(-1, 1))
            cats = ohe.categories_[0]
            new_names = [f"{col}_{cat}" for cat in cats]
            encoded_parts.append(encoded)
            encoded_feature_names.extend(new_names)
    
    X_encoded = np.hstack(encoded_parts)
    return pd.DataFrame(X_encoded, columns=encoded_feature_names)
