#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
公共工具函数库：研究生钓鱼邮件中招数据集 EDA + CDA 项目（修正版 V1.1）
================================================================================
本工具库为所有分析模块提供通用功能支持，包括：
    1. 无图形界面环境下的 matplotlib 后端设置与中文字体配置
    2. 数据加载与变量类型校验（基于 config_eda.py 中的 VAR_TYPES）
    3. 缺失值与异常值检测函数（增加类型安全处理）
    4. 描述性统计量计算（数值型 + 分类型）
    5. 各类统计检验辅助函数（卡方检验、Cramér's V、点双列相关等）
    6. 图表绘制与保存的统一封装函数（自动创建目录、保存图片和数据）
    7. 结果表格的格式化保存（CSV、Excel）
    8. 目录自动创建与日志记录辅助函数

修正说明（V1.1）：
    - 修复 detect_outliers_iqr 对非数值列（如 MULTI_HIT）报错的问题，增加列类型检查。
    - 修正 get_numeric_variables 的含义，使其仅返回纯数值列，不包含 binary。
    - 在编码函数中正确处理 binary 变量的映射。

版本：V1.1
创建日期：2026-04-14
最后修改：2026-04-14
================================================================================
"""

import os
import sys
import logging
import warnings
import numpy as np
import pandas as pd
import matplotlib
# 强制使用无图形界面的后端，必须在导入 pyplot 之前设置
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import chi2_contingency, pointbiserialr, spearmanr, pearsonr
from sklearn.preprocessing import LabelEncoder, StandardScaler
from datetime import datetime

# 忽略不必要的警告（如 seaborn 的 FutureWarning）
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# 导入配置文件
try:
    from config_eda import (
        OUTPUT_BASE, RANDOM_STATE, FIGURE_DPI, DEFAULT_FIGSIZE,
        HEATMAP_FIGSIZE, COLOR_PALETTE, FONT_FAMILY,
        SIGNIFICANCE_LEVEL, SHOW_EXACT_P_VALUE,
        MAX_CATEGORIES_FOR_LABEL, MAX_CATEGORIES_IN_HEATMAP,
        VAR_TYPES, ORDINAL_MAPPINGS, BINARY_MAPPING,
        IQR_MULTIPLIER, REPORT_OUTLIERS,
        setup_environment as config_setup_environment,
        get_numeric_variables, get_categorical_variables
    )
except ImportError as e:
    print(f"错误：无法导入 config_eda.py，请确保配置文件存在于同一目录。详细错误: {e}")
    sys.exit(1)

# ==================== 日志配置 ====================
def setup_logging(module_name=None):
    """
    配置日志记录器，将日志同时输出到文件和控制台。
    
    参数：
        module_name : str, 可选的模块名称，用于区分不同模块的日志文件。
                     如果为 None，则使用 'eda_analysis' 作为默认名称。
    
    返回：
        logger : logging.Logger 对象
    """
    log_dir = os.path.join(OUTPUT_BASE, "LOG")
    os.makedirs(log_dir, exist_ok=True)
    
    log_filename = f"{module_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log" if module_name else "eda_analysis.log"
    log_path = os.path.join(log_dir, log_filename)
    
    # 创建 logger
    logger = logging.getLogger(module_name if module_name else __name__)
    logger.setLevel(logging.INFO)
    
    # 避免重复添加 handler
    if not logger.handlers:
        # 文件 handler
        file_handler = logging.FileHandler(log_path, encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        file_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(file_formatter)
        
        # 控制台 handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        console_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        console_handler.setFormatter(console_formatter)
        
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
    
    return logger

# 创建默认 logger
logger = setup_logging()

# ==================== 环境与绘图设置 ====================
def setup_plotting_environment():
    """
    配置 matplotlib 的全局绘图参数，确保中文字体正常显示。
    严格按照已验证的成功设置顺序：
        1. 强制使用 Agg 后端（无图形界面）
        2. 设置 seaborn 风格和调色板
        3. 设置中文字体（必须在设置风格之后）
    """
    # 1. 确保后端为 Agg（必须在导入 pyplot 之前设置，此处再次确认）
    if matplotlib.get_backend() != 'Agg':
        matplotlib.use('Agg')
    
    # 2. 设置绘图风格（必须先于字体设置）
    plt.style.use('seaborn-v0_8-whitegrid')
    sns.set_palette('husl')
    
    # 3. 设置中文字体（严格按照已验证的列表和顺序）
    plt.rcParams['font.sans-serif'] = [
        'Noto Sans CJK SC',
        'Noto Sans CJK TC',
        'Noto Sans CJK JP',
        'Droid Sans Fallback',
        'DejaVu Sans',
    ]
    plt.rcParams['axes.unicode_minus'] = False
    
    # 4. 设置默认 DPI 和图形尺寸
    plt.rcParams['figure.dpi'] = FIGURE_DPI
    plt.rcParams['figure.figsize'] = DEFAULT_FIGSIZE
    plt.rcParams['savefig.dpi'] = FIGURE_DPI
    plt.rcParams['savefig.bbox'] = 'tight'
    
    # 5. 调用 config 中的环境设置（限制线程数）
    config_setup_environment()
    
    logger.info("Matplotlib 绘图环境配置完成（中文字体强制应用）。")

# ==================== 数据加载与校验 ====================
def load_and_validate_data(csv_path):
    """
    加载 CSV 数据文件，并进行基本的列名校验与类型检查。
    
    参数：
        csv_path : str, CSV 文件路径
    
    返回：
        df : pd.DataFrame, 加载并经过初步处理的数据框
        var_types : dict, 变量类型字典
    """
    logger.info(f"正在加载数据文件: {csv_path}")
    
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"数据文件不存在: {csv_path}")
    
    try:
        df = pd.read_csv(csv_path, encoding='utf-8')
    except UnicodeDecodeError:
        logger.warning("UTF-8 编码失败，尝试使用 GBK 编码...")
        try:
            df = pd.read_csv(csv_path, encoding='gbk')
        except UnicodeDecodeError:
            logger.warning("GBK 编码失败，尝试使用 latin1 编码...")
            df = pd.read_csv(csv_path, encoding='latin1')
    
    if df.shape[1] == 1:
        logger.warning("数据似乎只有一列，尝试使用分号作为分隔符...")
        df = pd.read_csv(csv_path, sep=';', encoding='utf-8')
    
    logger.info(f"原始数据形状: {df.shape}")
    
    required_columns = list(VAR_TYPES.keys())
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"数据中缺少以下必需列: {missing_columns}")
    
    df = df[required_columns].copy()
    
    # 去除字符串列的前后空格
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].astype(str).str.strip()
    
    logger.info(f"数据加载完成，有效样本数: {len(df)}，特征数: {len(df.columns)}")
    return df, VAR_TYPES

# ==================== 缺失值分析 ====================
def analyze_missing_values(df, output_dir):
    """
    分析数据集中的缺失值情况，生成统计表和可视化图表。
    """
    logger.info("开始分析缺失值...")
    os.makedirs(output_dir, exist_ok=True)
    
    missing_count = df.isnull().sum()
    missing_percent = (missing_count / len(df)) * 100
    missing_df = pd.DataFrame({
        '缺失数量': missing_count,
        '缺失百分比(%)': missing_percent.round(2)
    })
    missing_df = missing_df[missing_df['缺失数量'] > 0].sort_values('缺失数量', ascending=False)
    
    missing_csv = os.path.join(output_dir, 'missing_values_summary.csv')
    missing_df.to_csv(missing_csv, encoding='utf-8-sig')
    logger.info(f"缺失值统计表已保存至: {missing_csv}")
    
    if not missing_df.empty:
        plt.figure(figsize=(10, max(6, len(missing_df) * 0.4)))
        bars = plt.barh(missing_df.index, missing_df['缺失数量'], color='salmon', edgecolor='black')
        plt.xlabel('缺失样本数')
        plt.title('各特征缺失值数量')
        plt.gca().invert_yaxis()
        for bar, count in zip(bars, missing_df['缺失数量']):
            plt.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                     str(count), va='center')
        plt.tight_layout()
        missing_plot = os.path.join(output_dir, 'missing_values_bar.png')
        plt.savefig(missing_plot, dpi=FIGURE_DPI)
        plt.close()
        logger.info(f"缺失值条形图已保存至: {missing_plot}")
        
        if len(df) <= 1000:
            plt.figure(figsize=(12, 8))
            sns.heatmap(df.isnull(), cbar=False, cmap='viridis', yticklabels=False)
            plt.title('缺失值热力图 (黄色表示缺失)')
            plt.tight_layout()
            heatmap_plot = os.path.join(output_dir, 'missing_values_heatmap.png')
            plt.savefig(heatmap_plot, dpi=FIGURE_DPI)
            plt.close()
            logger.info(f"缺失值热力图已保存至: {heatmap_plot}")
    else:
        logger.info("数据集中无缺失值。")
    
    return missing_df

# ==================== 异常值检测（修正版） ====================
def detect_outliers_iqr(df, numeric_cols):
    """
    使用 IQR（四分位距）方法检测数值型特征中的异常值。
    修正：只处理确认为数值类型的列，跳过包含非数值数据的列。
    
    参数：
        df : pd.DataFrame, 数据框
        numeric_cols : list, 数值型列名列表（必须确保这些列是纯数值）
    
    返回：
        outliers_summary : pd.DataFrame
        outliers_dict : dict
    """
    logger.info("开始检测异常值（基于 IQR 方法）...")
    
    outliers_summary = []
    outliers_dict = {}
    
    for col in numeric_cols:
        # 确保该列是数值类型，尝试转换为 float，无法转换的视为缺失
        try:
            data = pd.to_numeric(df[col], errors='coerce').dropna()
        except Exception as e:
            logger.warning(f"列 {col} 无法转换为数值类型，跳过异常值检测。错误: {e}")
            continue
        
        if len(data) == 0:
            continue
        
        Q1 = data.quantile(0.25)
        Q3 = data.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - IQR_MULTIPLIER * IQR
        upper_bound = Q3 + IQR_MULTIPLIER * IQR
        
        # 在原始数据中找出异常值索引（需对齐索引）
        original_data = pd.to_numeric(df[col], errors='coerce')
        outlier_mask = (original_data < lower_bound) | (original_data > upper_bound)
        outlier_indices = df.index[outlier_mask].tolist()
        outlier_count = len(outlier_indices)
        outlier_percent = (outlier_count / len(data)) * 100
        
        outliers_summary.append({
            '特征': col,
            '下界': round(lower_bound, 4),
            '上界': round(upper_bound, 4),
            '异常值数量': outlier_count,
            '异常值占比(%)': round(outlier_percent, 2)
        })
        outliers_dict[col] = outlier_indices
    
    outliers_df = pd.DataFrame(outliers_summary)
    if not outliers_df.empty:
        outliers_df = outliers_df.sort_values('异常值数量', ascending=False)
    
    logger.info(f"异常值检测完成，共检测 {len(outliers_summary)} 个数值特征。")
    return outliers_df, outliers_dict

# ==================== 描述性统计 ====================
def compute_descriptive_stats(df, numeric_cols, categorical_cols):
    """
    计算数值型和分类型特征的描述性统计量。
    """
    logger.info("计算描述性统计量...")
    
    numeric_stats = pd.DataFrame()
    if numeric_cols:
        stats_list = []
        for col in numeric_cols:
            # 安全转换为数值
            data = pd.to_numeric(df[col], errors='coerce').dropna()
            if len(data) == 0:
                continue
            stats_list.append({
                '特征': col,
                '样本量': len(data),
                '均值': data.mean(),
                '标准差': data.std(),
                '最小值': data.min(),
                'Q1': data.quantile(0.25),
                '中位数': data.median(),
                'Q3': data.quantile(0.75),
                '最大值': data.max(),
                '偏度': data.skew(),
                '峰度': data.kurtosis(),
                '变异系数': data.std() / data.mean() if data.mean() != 0 else np.nan
            })
        numeric_stats = pd.DataFrame(stats_list)
        if not numeric_stats.empty:
            numeric_stats = numeric_stats.set_index('特征')
    
    categorical_stats = {}
    for col in categorical_cols:
        freq = df[col].value_counts(dropna=False).reset_index()
        freq.columns = ['类别', '频数']
        freq['百分比(%)'] = (freq['频数'] / len(df) * 100).round(2)
        categorical_stats[col] = freq
    
    logger.info(f"描述性统计计算完成。")
    return numeric_stats, categorical_stats

# ==================== 统计检验函数 ====================
def cramers_v(confusion_matrix):
    """
    计算 Cramér's V 系数，用于衡量两个分类变量之间的关联强度。
    修正版：增加对分母为零或负数的安全处理，避免无效计算。

    参数：
        confusion_matrix : 二维列联表（numpy 数组或 DataFrame）

    返回：
        v : float, Cramér's V 系数，取值范围 [0, 1]。0 表示无关联，1 表示完全关联。
    """
    chi2 = chi2_contingency(confusion_matrix)[0]
    n = confusion_matrix.sum().sum()
    if n == 0:
        return 0.0
    phi2 = chi2 / n
    r, k = confusion_matrix.shape
    # 偏差校正项
    phi2corr = max(0, phi2 - ((k-1)*(r-1))/(n-1)) if n > 1 else 0.0
    rcorr = r - ((r-1)**2)/(n-1) if n > 1 else 0.0
    kcorr = k - ((k-1)**2)/(n-1) if n > 1 else 0.0
    denominator = min((kcorr-1), (rcorr-1))
    if denominator <= 0:
        return 0.0
    return np.sqrt(phi2corr / denominator)

def chi_square_test(df, feature, target='MULTI_HIT'):
    """分类特征与二分类结局的卡方检验"""
    crosstab = pd.crosstab(df[feature], df[target])
    if crosstab.shape[0] < 2 or crosstab.shape[1] < 2:
        return {'chi2': np.nan, 'p_value': np.nan, 'dof': np.nan, 'cramers_v': np.nan, 'n': len(df)}
    chi2, p, dof, expected = chi2_contingency(crosstab)
    v = cramers_v(crosstab.values)
    return {'chi2': chi2, 'p_value': p, 'dof': dof, 'cramers_v': v, 'n': len(df)}

def point_biserial_correlation(df, numeric_feature, binary_target='MULTI_HIT'):
    """数值特征与二分类结局的点双列相关"""
    # 准备结局变量（转换为 0/1）
    if df[binary_target].dtype == 'object':
        if binary_target in BINARY_MAPPING:
            y = df[binary_target].map(BINARY_MAPPING[binary_target])
        else:
            le = LabelEncoder()
            y = le.fit_transform(df[binary_target].astype(str))
    else:
        y = df[binary_target]
    
    x = pd.to_numeric(df[numeric_feature], errors='coerce')
    mask = x.notna() & y.notna()
    x_clean = x[mask]
    y_clean = y[mask]
    
    if len(x_clean) < 2 or len(np.unique(y_clean)) < 2:
        return {'correlation': np.nan, 'p_value': np.nan, 'n': len(x_clean)}
    
    corr, p = pointbiserialr(y_clean, x_clean)
    return {'correlation': corr, 'p_value': p, 'n': len(x_clean)}

def format_p_value(p, exact=True):
    if pd.isna(p):
        return "N/A"
    if exact:
        return f"{p:.4f}"
    else:
        if p < 0.001:
            return "< 0.001"
        else:
            return f"{p:.3f}"

# ==================== 图表保存辅助函数 ====================
def save_figure(fig, save_path, close=True, dpi=FIGURE_DPI):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
    if close:
        plt.close(fig)
    logger.debug(f"图表已保存: {save_path}")

def save_dataframe_with_description(df, base_name, output_dir, description=""):
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, f"{base_name}.csv")
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    txt_path = os.path.join(output_dir, f"{base_name}_description.txt")
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(f"数据表: {base_name}\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"形状: {df.shape}\n")
        f.write(f"描述: {description}\n")
        f.write("\n前5行预览:\n")
        f.write(df.head().to_string())
    logger.info(f"数据已保存: {csv_path}")
    return csv_path

def create_output_subdirs():
    subdirs = {
        'data_summary': os.path.join(OUTPUT_BASE, '01_data_summary'),
        'univariate': os.path.join(OUTPUT_BASE, '02_univariate_plots'),
        'bivariate': os.path.join(OUTPUT_BASE, '03_bivariate_plots'),
        'dim_reduction': os.path.join(OUTPUT_BASE, '04_dimension_reduction'),
        'cda': os.path.join(OUTPUT_BASE, '05_cda_results'),
        'report': os.path.join(OUTPUT_BASE, '06_final_report'),
        'log': os.path.join(OUTPUT_BASE, 'LOG'),
    }
    for d in subdirs.values():
        os.makedirs(d, exist_ok=True)
    return subdirs

# ==================== 数据编码函数（修正版） ====================
def encode_dataframe_for_analysis(df, var_types, ordinal_mappings):
    """
    将原始数据框编码为纯数值矩阵，用于降维、聚类和相关性分析。
    修正：正确处理 binary 类型，将其映射为 0/1。
    """
    logger.info("开始对数据进行编码（用于降维与聚类）...")
    
    encoded_parts = []
    feature_names = []
    
    for col in df.columns:
        vt = var_types.get(col, 'nominal')
        data = df[col].copy()
        
        if vt == 'numeric':
            # 转换为 float
            encoded = pd.to_numeric(data, errors='coerce').fillna(0).values.reshape(-1, 1)
            encoded_parts.append(encoded)
            feature_names.append(col)
            
        elif vt == 'binary':
            # 使用 BINARY_MAPPING 转换为 0/1，若不在映射中则尝试 LabelEncoder
            if col in BINARY_MAPPING:
                mapping = BINARY_MAPPING[col]
                data_encoded = data.map(mapping).fillna(-1).astype(int)
            else:
                le = LabelEncoder()
                data_encoded = le.fit_transform(data.astype(str))
            encoded_parts.append(data_encoded.values.reshape(-1, 1))
            feature_names.append(col)
            
        elif vt == 'ordinal':
            if col in ordinal_mappings:
                mapping = ordinal_mappings[col]
                data_encoded = data.map(mapping).fillna(-1).astype(int)
            else:
                le = LabelEncoder()
                data_encoded = le.fit_transform(data.astype(str))
            encoded_parts.append(data_encoded.values.reshape(-1, 1))
            feature_names.append(col)
            
        elif vt == 'nominal':
            dummies = pd.get_dummies(data, prefix=col, drop_first=False)
            encoded_parts.append(dummies.values)
            feature_names.extend(dummies.columns.tolist())
    
    X_encoded = np.hstack(encoded_parts)
    df_encoded = pd.DataFrame(X_encoded, columns=feature_names, index=df.index)
    
    logger.info(f"编码完成，原始特征 {len(df.columns)} 个 -> 编码后特征 {df_encoded.shape[1]} 个。")
    return df_encoded, feature_names

# ==================== 相关性矩阵计算 ====================
def compute_correlation_matrix(df_encoded, method='pearson'):
    if method == 'pearson':
        return df_encoded.corr(method='pearson')
    elif method == 'spearman':
        return df_encoded.corr(method='spearman')
    else:
        raise ValueError(f"不支持的相关性方法: {method}")

# ==================== 分类变量排序辅助 ====================
def get_sorted_categories(df, col, var_type, ordinal_mappings):
    if var_type == 'ordinal' and col in ordinal_mappings:
        mapping = ordinal_mappings[col]
        existing_cats = df[col].dropna().unique()
        sorted_cats = sorted(existing_cats, key=lambda x: mapping.get(x, float('inf')))
    else:
        sorted_cats = df[col].value_counts().index.tolist()
    return sorted_cats

# ==================== 测试代码 ====================
if __name__ == "__main__":
    setup_plotting_environment()
    print("=" * 60)
    print("utils_eda.py 工具库测试")
    print("=" * 60)
    
    try:
        df, _ = load_and_validate_data(r"./input/risk_data_example_01.csv")
        print(f"数据加载成功，形状: {df.shape}")
        
        out_dir = os.path.join(OUTPUT_BASE, "test_utils")
        os.makedirs(out_dir, exist_ok=True)
        missing_df = analyze_missing_values(df, out_dir)
        print(f"缺失值统计: \n{missing_df}")
        
        num_cols = get_numeric_variables()
        cat_cols = get_categorical_variables()
        print(f"纯数值列: {num_cols}")
        print(f"分类列: {cat_cols}")
        
        outliers_df, _ = detect_outliers_iqr(df, num_cols)
        print(f"异常值检测结果: \n{outliers_df}")
        
    except Exception as e:
        print(f"测试过程中出错: {e}")