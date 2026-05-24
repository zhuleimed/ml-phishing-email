#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模块1：数据预处理（队列分析版，基于 V2.0 改编）
================================================================================
功能概述：
    本模块负责加载包含2023-2025年历史特征与2026年结局变量（IS_HIT_2026）的数据集，
    执行特征编码、缺失值填补、数据集划分、标准化以及数据泄漏检测。
    与横截面版的主要区别：
        - 结局变量由 MULTI_HIT 更换为 IS_HIT_2026（2026年是否再次中招）
        - 配置中的 FEATURES_TO_EXCLUDE 已包含 MULTI_HIT 和 RISK_LEVEL，这两个
          变量不会进入预测模型，从而避免共线性与数据泄漏。
        - 所有涉及结局变量的检查、编码、标签生成均使用 IS_HIT_2026。
        - 数据泄漏检测使用 IS_HIT_2026 作为目标变量。

处理流程：
    1. 加载原始 CSV 数据（risk_data_2023_2025_2026.csv），自动识别编码。
    2. 根据 config.py 中的 VAR_TYPES 对保留特征进行编码（数值型、有序分类、无序分类）。
    3. 可选生成交互特征（导师×学生行为特征），增强模型表达能力。
    4. 用训练集的列均值填补可能存在的缺失值。
    5. 可选相关性过滤（默认关闭）。
    6. 分层抽样划分训练集和测试集（按 IS_HIT_2026 分层）。
    7. Z-score 标准化（基于训练集拟合）。
    8. 数据泄漏检测：计算原始特征与 IS_HIT_2026 的交叉表、卡方检验；计算编码后特征与
       IS_HIT_2026 的相关系数，并生成报告和热力图。
    9. 保存所有预处理结果（特征矩阵、标签、标准化器、特征名等），供后续模块使用。

输入文件：
    - ./input/risk_data_2023_2025_2026.csv  : 包含 IS_HIT_2026 列的原始数据集

输出文件（均保存在 OUTPUT_BASE 目录下）：
    - X_train.joblib, X_test.joblib : 标准化后的特征矩阵（DataFrame）
    - y_train.pkl, y_test.pkl : 标签数组（IS_HIT_2026 的 0/1 编码）
    - scaler.joblib : 标准化器
    - feature_names.pkl : 最终特征名列表
    - data_preprocessed.joblib : 完整预处理数据
    - data_info.txt : 数据基本信息文本
    - feature_selection/ : 相关性过滤图表和数据（若启用）
    - leakage_detection/ : 数据泄漏检测报告和图表
    - intermediate/ : 编码后数据框等中间结果（若启用保存）

依赖模块：
    - config : 全局配置（路径、变量类型、排除特征列表、开关等）
    - utils : 公共工具函数（泄漏检测、绘图保存等）
================================================================================
"""

import os
import sys
import time
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from scipy.stats import chi2_contingency, pointbiserialr

# 设置绘图风格
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette('husl')

# 设置中文字体（用于图形中的中文显示）
plt.rcParams['font.sans-serif'] = [
    'Noto Sans CJK SC',
    'Noto Sans CJK TC',
    'Noto Sans CJK JP',
    'Droid Sans Fallback',
    'DejaVu Sans',
]
plt.rcParams['axes.unicode_minus'] = False

# 导入配置和工具函数
try:
    from config import (
        CSV_PATH, OUTPUT_BASE, RANDOM_STATE, TEST_SIZE,
        DO_CORRELATION_FILTER, CORRELATION_THRESHOLD,
        VAR_TYPES, ORDINAL_MAPPINGS, BINARY_MAPPING,
        FEATURES_TO_EXCLUDE, SAVE_INTERMEDIATE_RESULTS,
        GENERATE_INTERACTION_FEATURES, INTERACTION_PAIRS,
        setup_environment
    )
    from utils import (
        save_plot_data_text, detect_data_leakage,
        save_dataframe_with_info, print_cross_tab_with_chi2,
        generate_interaction_features
    )
except ImportError as e:
    print(f"导入模块失败: {e}")
    print("请确保 config.py 和 utils.py 文件存在且位于同一目录。")
    sys.exit(1)

# ==================== 日志配置 ====================
LOG_DIR = os.path.join(OUTPUT_BASE, "LOG")
os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, "01_data_preprocessing.log"), encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


# ==================== 数据预处理函数 ====================
def load_and_preprocess_data(csv_path, do_correlation_filter=True):
    """
    加载新版CSV（含IS_HIT_2026结局），排除泄漏/共线特征，根据VAR_TYPES编码特征，
    处理缺失值，可选生成交互特征，可选相关性过滤。

    参数：
        csv_path : str, 原始CSV文件路径
        do_correlation_filter : bool, 是否进行相关性过滤

    返回：
        X_encoded : np.ndarray, 编码后的特征矩阵（未标准化）
        y : np.ndarray, IS_HIT_2026 标签数组（0/1）
        feature_names : list, 编码后的特征名列表
        df_raw_processed : pd.DataFrame, 处理后的原始数据框（用于泄漏检测，包含 IS_HIT_2026 列）
    """
    logger.info(f"正在加载数据集（队列分析版，结局: IS_HIT_2026）: {csv_path}")
    # 尝试多种编码读取CSV，以应对文件编码问题
    try:
        df = pd.read_csv(csv_path, encoding='utf-8')
    except UnicodeDecodeError:
        logger.warning("UTF-8编码失败，尝试使用GBK编码...")
        df = pd.read_csv(csv_path, encoding='gbk')
    except Exception as e:
        logger.error(f"无法读取CSV文件: {e}")
        sys.exit(1)

    # 检查是否只有一列（可能是分隔符问题）
    if df.shape[1] == 1:
        logger.warning("检测到数据只有一列，可能分隔符错误，尝试使用分号...")
        df = pd.read_csv(csv_path, sep=';', encoding='utf-8')

    logger.info(f"原始数据集形状: {df.shape}")
    logger.info(f"原始列名: {list(df.columns)}")

    # ========== 校验必要列是否存在 ==========
    # 结局变量必须存在（IS_HIT_2026）
    if 'IS_HIT_2026' not in df.columns:
        raise ValueError("数据集中必须包含结局变量 IS_HIT_2026")
    
    # 检查 VAR_TYPES 中定义的特征是否都在数据集中
    missing_in_data = [col for col in VAR_TYPES.keys() if col != 'IS_HIT_2026' and col not in df.columns]
    if missing_in_data:
        logger.warning(f"配置中定义的特征在数据集中不存在: {missing_in_data}")
        # 仅保留存在的特征，避免后续出错
        for col in missing_in_data:
            del VAR_TYPES[col]
        logger.info(f"已从 VAR_TYPES 中移除缺失特征，当前特征列表: {list(VAR_TYPES.keys())}")

    # 仅保留 VAR_TYPES 中定义的列 + 结局变量
    valid_columns = [col for col in df.columns if col in VAR_TYPES or col == 'IS_HIT_2026']
    df = df[valid_columns]
    logger.info(f"保留有效列: {valid_columns}")

    # ========== 处理二分类结局变量 ==========
    # 将 IS_HIT_2026 映射为 0/1（N->0, Y->1）
    if 'IS_HIT_2026' in BINARY_MAPPING:
        mapping = BINARY_MAPPING['IS_HIT_2026']
        # 将原始值转换为大写并去除首尾空格，确保映射成功
        df['IS_HIT_2026'] = df['IS_HIT_2026'].astype(str).str.strip().str.upper().map(mapping)
        logger.info(f"结局变量 IS_HIT_2026 已编码为 0/1，映射规则: {mapping}")
        
        # 检查是否有无法映射的值
        if df['IS_HIT_2026'].isna().any():
            # 找出无效值用于调试
            invalid_mask = df['IS_HIT_2026'].isna()
            invalid_vals = df.loc[invalid_mask, 'IS_HIT_2026'].values if 'IS_HIT_2026' in df.columns else '未知'
            logger.error(f"结局变量中存在无法映射的值，请检查数据。无效值示例: {invalid_vals[:min(5, len(invalid_vals))]}")
            raise ValueError("IS_HIT_2026 列包含无法映射为 N/Y 的值")
    else:
        raise ValueError("BINARY_MAPPING 中未定义 IS_HIT_2026 的映射规则，请在 config.py 中添加。")

    # ========== 排除泄漏特征 ==========
    if FEATURES_TO_EXCLUDE:
        logger.info(f"正在排除泄漏/共线特征: {FEATURES_TO_EXCLUDE}")
        existing_exclude = [f for f in FEATURES_TO_EXCLUDE if f in df.columns]
        if existing_exclude:
            df = df.drop(columns=existing_exclude)
            logger.info(f"已排除特征: {existing_exclude}")
        else:
            logger.info("没有找到需要排除的特征列")

    # 保存处理后的原始数据框副本（用于后续泄漏检测和核心变量分析）
    # 注意：此副本已不含MULTI_HIT和RISK_LEVEL（如果它们在排除列表中），但保留IS_HIT_2026
    df_raw_processed = df.copy()

    # ========== 分离特征和标签 ==========
    y = df['IS_HIT_2026'].values.astype(int)
    X_raw = df.drop(columns=['IS_HIT_2026'])
    
    # 记录原始特征名（编码前）
    raw_feature_names = X_raw.columns.tolist()
    logger.info(f"编码前的原始特征（已排除泄漏/共线特征）: {raw_feature_names}")

    # ========== 分类型编码 ==========
    encoded_parts = []
    encoded_feature_names = []
    nominal_encoders = {}  # 存储独热编码器（用于部署）
    ordinal_encoders = {}  # 存储标签编码器（用于部署）

    for col in X_raw.columns:
        vt = VAR_TYPES.get(col, 'nominal')  # 默认当作无序分类处理
        data = X_raw[col]

        # 注意：数值型变量（S_HIT_YEARS, T_HIT_YEARS）直接转为浮点数；
        # 有序变量（PYCCMC, S_MAX_TYPE, T_MAX_TYPE）按映射表编码，0值会被正确保留
        if vt in ['numeric', 'binary']:
            # 数值型/二分类变量直接转换为浮点数
            # 注意：T_HIT_YEARS 中的 0 表示导师未中招，属于有效值，不会被误处理
            encoded_parts.append(data.astype(float).values.reshape(-1, 1))
            encoded_feature_names.append(col)

        elif vt == 'ordinal':
            # 有序分类变量，按照 ORDINAL_MAPPINGS 进行映射
            if col in ORDINAL_MAPPINGS:
                mapping = ORDINAL_MAPPINGS[col]
                # 将原始数据转换为字符串并去除空格，确保匹配
                data_str = data.astype(str).str.strip()
                # 使用映射，不在映射中的值填充为 -1（后续会作为缺失值用均值填补）
                mapped = data_str.map(mapping).fillna(-1).astype(int)
                encoded_parts.append(mapped.values.reshape(-1, 1))
                encoded_feature_names.append(col)
                logger.info(f"有序变量 '{col}' 已按映射编码，映射表: {mapping}")
            else:
                # 没有提供映射，使用 LabelEncoder（通常不推荐，因为会破坏有序性）
                logger.warning(f"有序变量 '{col}' 未提供映射，将使用 LabelEncoder 编码（可能破坏有序性）")
                le = LabelEncoder()
                encoded = le.fit_transform(data.astype(str))
                encoded_parts.append(encoded.reshape(-1, 1))
                encoded_feature_names.append(col)
                ordinal_encoders[col] = le

        elif vt == 'nominal':
            # 无序分类变量，使用独热编码
            ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
            encoded = ohe.fit_transform(data.values.reshape(-1, 1))
            cats = ohe.categories_[0]
            new_names = [f"{col}_{cat}" for cat in cats]
            encoded_parts.append(encoded)
            encoded_feature_names.extend(new_names)
            nominal_encoders[col] = ohe
            logger.info(f"无序变量 '{col}' 已独热编码，生成 {len(new_names)} 个新特征")

    # 合并所有编码后的部分
    X_encoded = np.hstack(encoded_parts)
    logger.info(f"编码后特征矩阵形状: {X_encoded.shape}")
    logger.info(f"编码后特征名数量: {len(encoded_feature_names)}")

    # ========== 可选：生成交互特征 ==========
    if GENERATE_INTERACTION_FEATURES:
        logger.info("开始生成交互特征...")
        # 先将编码后的数组转为DataFrame，便于操作
        df_encoded = pd.DataFrame(X_encoded, columns=encoded_feature_names)
        # 调用 utils 中的函数生成交互项
        df_encoded, new_interaction_names = generate_interaction_features(df_encoded, INTERACTION_PAIRS)
        if new_interaction_names:
            X_encoded = df_encoded.values
            encoded_feature_names = df_encoded.columns.tolist()
            logger.info(f"已生成交互特征: {new_interaction_names}")
            logger.info(f"交互特征生成后，特征总数: {X_encoded.shape[1]}")
        else:
            logger.warning("没有生成任何交互特征，请检查 INTERACTION_PAIRS 配置是否正确。")

    # ========== 缺失值处理（使用列均值填补） ==========
    col_means = np.nanmean(X_encoded, axis=0)
    nan_mask = np.isnan(X_encoded)
    if np.any(nan_mask):
        nan_count = np.sum(nan_mask)
        logger.info(f"检测到 {nan_count} 个缺失值，将用列均值填补。")
        inds = np.where(nan_mask)
        X_encoded[inds] = np.take(col_means, inds[1])
    else:
        logger.info("数据中无缺失值。")

    # ========== 保存编码后的数据框（用于调试和检查） ==========
    if SAVE_INTERMEDIATE_RESULTS:
        inter_dir = os.path.join(OUTPUT_BASE, "intermediate")
        os.makedirs(inter_dir, exist_ok=True)
        encoded_df = pd.DataFrame(X_encoded, columns=encoded_feature_names)
        save_dataframe_with_info(encoded_df, "encoded_features", inter_dir,
                                 "编码后的特征矩阵（未标准化、未过滤，队列分析版）")
        logger.info(f"编码后特征矩阵已保存至 {inter_dir}")

    # ========== 相关性过滤（可选） ==========
    if do_correlation_filter:
        logger.info("开始相关性过滤...")
        corr_matrix = np.corrcoef(X_encoded.T)
        to_keep = []
        for i in range(X_encoded.shape[1]):
            keep = True
            for j in to_keep:
                if abs(corr_matrix[i, j]) >= CORRELATION_THRESHOLD:
                    keep = False
                    break
            if keep:
                to_keep.append(i)

        # 根据保留索引过滤特征
        X_encoded = X_encoded[:, to_keep]
        encoded_feature_names = [encoded_feature_names[i] for i in to_keep]
        logger.info(f"相关性过滤后保留 {X_encoded.shape[1]} 个特征。")

        # 保存相关性矩阵图和过滤信息
        save_dir = os.path.join(OUTPUT_BASE, 'feature_selection')
        os.makedirs(save_dir, exist_ok=True)

        fig_corr, ax_corr = plt.subplots(figsize=(12, 10))
        im = ax_corr.imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1)
        plt.colorbar(im)
        ax_corr.set_title('特征相关性矩阵（过滤前）')
        ax_corr.set_xlabel('特征索引')
        ax_corr.set_ylabel('特征索引')

        # 准备数据字典用于保存
        corr_data = {'feature_i': [], 'feature_j': [], 'correlation': []}
        for i in range(corr_matrix.shape[0]):
            for j in range(i+1, corr_matrix.shape[1]):
                corr_data['feature_i'].append(i)
                corr_data['feature_j'].append(j)
                corr_data['correlation'].append(corr_matrix[i, j])

        desc_corr = f"特征相关性矩阵。相关系数绝对值≥{CORRELATION_THRESHOLD}的特征被认为是冗余的，会剔除其中一个。"
        save_plot_data_text(fig_corr, corr_data, desc_corr, save_dir, 'correlation_matrix')
        plt.close(fig_corr)
        logger.info(f"相关性矩阵图已保存至 {save_dir}/correlation_matrix.png")
    else:
        logger.info("相关性过滤已禁用，保留所有编码特征。")

    return X_encoded, y, encoded_feature_names, df_raw_processed


def prepare_train_test(X, y, feature_names, test_size=0.3):
    """
    划分训练集和测试集（分层抽样，按IS_HIT_2026分层），并进行标准化。

    参数：
        X : np.ndarray, 特征矩阵
        y : np.ndarray, IS_HIT_2026 标签数组
        feature_names : list, 特征名列表
        test_size : float, 测试集比例，默认0.3

    返回：
        X_train_scaled : pd.DataFrame, 标准化后的训练特征
        X_test_scaled : pd.DataFrame, 标准化后的测试特征
        y_train, y_test : np.ndarray
        scaler : StandardScaler 实例
    """
    logger.info("划分训练集和测试集（分层抽样，按IS_HIT_2026分层）...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )
    logger.info(f"训练集: {X_train.shape[0]} 样本, 测试集: {X_test.shape[0]} 样本")
    logger.info(f"训练集阳性率（2026年再次中招）: {y_train.mean():.3f}, 测试集阳性率: {y_test.mean():.3f}")

    # 标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 转换为DataFrame保留特征名
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=feature_names)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=feature_names)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


# ==================== 数据泄漏检测函数（队列分析增强版） ====================
def perform_leakage_detection(df_raw, y, feature_names_encoded, output_dir):
    """
    执行全面的数据泄漏检测（针对队列结局 IS_HIT_2026），包括：
        1. 原始特征与 IS_HIT_2026 的交叉表和卡方检验
        2. 编码后特征与 IS_HIT_2026 的相关系数（点双列相关）
        3. 特征间相关性热力图

    参数：
        df_raw : pd.DataFrame, 原始数据框（已排除泄漏特征，但仍保留 IS_HIT_2026 原始值）
        y : np.ndarray, IS_HIT_2026 标签（0/1）
        feature_names_encoded : list, 编码后的特征名列表
        output_dir : str, 输出根目录
    """
    leakage_dir = os.path.join(output_dir, "leakage_detection")
    os.makedirs(leakage_dir, exist_ok=True)

    logger.info("开始数据泄漏检测（结局变量: IS_HIT_2026）...")

    # 1. 原始特征与 IS_HIT_2026 的交叉表（适用于分类变量及低基数数值变量）
    #    注意：从 df_raw 中剔除 IS_HIT_2026 列本身，其他列作为特征分析
    cols_to_check = [col for col in df_raw.columns if col != 'IS_HIT_2026']
    for col in cols_to_check:
        # 如果该列唯一值数量过多（>20），跳过卡方检验以避免表格过大
        if df_raw[col].nunique() > 20:
            logger.info(f"  特征 '{col}' 唯一值数量过多 ({df_raw[col].nunique()})，跳过卡方检验")
            continue
        try:
            # 使用 utils 中的函数，目标列指定为 IS_HIT_2026
            cross_tab, p_val = print_cross_tab_with_chi2(df_raw, col, 'IS_HIT_2026', leakage_dir)
            if p_val < 0.05:
                logger.info(f"  特征 '{col}' 与 IS_HIT_2026 显著相关 (p={p_val:.4e})，请检查是否泄漏")
            else:
                logger.info(f"  特征 '{col}' 与 IS_HIT_2026 无显著相关 (p={p_val:.4e})")
        except Exception as e:
            logger.warning(f"  特征 '{col}' 交叉表计算失败: {e}")

    # 2. 编码后特征与结局的相关系数（使用点双列相关）
    #    将在主函数中构造编码后的 DataFrame 并调用 detect_data_leakage
    logger.info("原始特征交叉表检验完成，编码后特征的相关系数将在主流程中计算。")

    logger.info("数据泄漏检测（原始特征）完成，结果保存在 leakage_detection/ 目录")


# ==================== 主函数 ====================
def main():
    start_time = time.time()
    logger.info("=" * 70)
    logger.info("模块1：数据预处理（队列分析版，结局: IS_HIT_2026）开始运行")
    logger.info("=" * 70)

    # 设置环境变量（CPU亲和性、线程数限制）
    setup_environment()

    # 创建输出目录
    os.makedirs(OUTPUT_BASE, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    intermediate_dir = os.path.join(OUTPUT_BASE, "intermediate")
    if SAVE_INTERMEDIATE_RESULTS:
        os.makedirs(intermediate_dir, exist_ok=True)

    # 1. 加载并预处理数据（排除泄漏特征、编码、可选交互特征、可选过滤）
    X, y, feature_names, df_raw_processed = load_and_preprocess_data(
        CSV_PATH, do_correlation_filter=DO_CORRELATION_FILTER
    )

    # 2. 数据泄漏检测
    leakage_dir = os.path.join(OUTPUT_BASE, "leakage_detection")
    os.makedirs(leakage_dir, exist_ok=True)

    # 对原始特征进行交叉表检验（目标列为 IS_HIT_2026）
    perform_leakage_detection(df_raw_processed, y, feature_names, OUTPUT_BASE)

    # 使用编码后的特征矩阵进行相关系数检测（调用 utils 中的函数，注意函数内部使用目标变量名）
    # 需要传入编码特征 DataFrame 和 y，以及特征名列表
    X_encoded_df = pd.DataFrame(X, columns=feature_names)
    # 注意：detect_data_leakage 函数内部使用 "MULTI_HIT" 作为输出文件名的一部分，
    # 但核心计算不需要更改列名；我们可保持其内部命名（MULTI_HIT 为历史命名），不影响分析结果。
    # 如需严格修改，可更新 utils.py 中的目标变量名，但此处我们接受其历史输出文件名。
    corr_df = detect_data_leakage(X_encoded_df, y, feature_names, leakage_dir)
    logger.info("编码后特征与 IS_HIT_2026 的相关系数已计算并保存（输出文件可能仍包含 MULTI_HIT 字样，但实际是 IS_HIT_2026）。")

    # 3. 划分训练集和测试集，标准化
    X_train, X_test, y_train, y_test, scaler = prepare_train_test(
        X, y, feature_names, test_size=TEST_SIZE
    )

    # 4. 保存所有中间文件
    logger.info("保存预处理结果...")

    # 特征矩阵（DataFrame）
    joblib.dump(X_train, os.path.join(OUTPUT_BASE, "X_train.joblib"))
    joblib.dump(X_test, os.path.join(OUTPUT_BASE, "X_test.joblib"))

    # 标签
    with open(os.path.join(OUTPUT_BASE, "y_train.pkl"), "wb") as f:
        pickle.dump(y_train, f)
    with open(os.path.join(OUTPUT_BASE, "y_test.pkl"), "wb") as f:
        pickle.dump(y_test, f)

    # 标准化器
    joblib.dump(scaler, os.path.join(OUTPUT_BASE, "scaler.joblib"))

    # 特征名
    with open(os.path.join(OUTPUT_BASE, "feature_names.pkl"), "wb") as f:
        pickle.dump(feature_names, f)

    # 保存完整预处理数据（便于调试和复用）
    preprocessed_data = {
        'X_encoded': X,
        'y': y,
        'feature_names': feature_names,
        'X_train_scaled': X_train.values,
        'X_test_scaled': X_test.values,
        'y_train': y_train,
        'y_test': y_test,
        'scaler': scaler
    }
    joblib.dump(preprocessed_data, os.path.join(OUTPUT_BASE, "data_preprocessed.joblib"))

    # 保存数据基本信息
    data_info = {
        'total_samples': X.shape[0],
        'total_features': X.shape[1],
        'train_samples': X_train.shape[0],
        'test_samples': X_test.shape[0],
        'positive_rate': y.mean(),                     # IS_HIT_2026 的阳性率
        'train_positive_rate': y_train.mean(),
        'test_positive_rate': y_test.mean(),
        'excluded_features': FEATURES_TO_EXCLUDE,
        'interaction_features_enabled': GENERATE_INTERACTION_FEATURES,
        'feature_names': feature_names
    }

    info_path = os.path.join(OUTPUT_BASE, "data_info.txt")
    with open(info_path, 'w', encoding='utf-8') as f:
        f.write("钓鱼邮件中招风险预测数据预处理信息（队列分析版）\n")
        f.write("结局变量: IS_HIT_2026 (2026年是否再次中招)\n")
        f.write("=" * 60 + "\n")
        f.write(f"总样本数: {data_info['total_samples']}\n")
        f.write(f"总特征数: {data_info['total_features']}\n")
        f.write(f"训练集样本数: {data_info['train_samples']}\n")
        f.write(f"测试集样本数: {data_info['test_samples']}\n")
        f.write(f"总体阳性率（2026年中招）: {data_info['positive_rate']:.3f}\n")
        f.write(f"训练集阳性率: {data_info['train_positive_rate']:.3f}\n")
        f.write(f"测试集阳性率: {data_info['test_positive_rate']:.3f}\n")
        f.write(f"已排除的泄漏/共线特征: {data_info['excluded_features']}\n")
        f.write(f"是否生成交互特征: {data_info['interaction_features_enabled']}\n")
        f.write("\n特征列表（共{}个）:\n".format(len(feature_names)))
        for i, feat in enumerate(feature_names):
            f.write(f"{i+1}. {feat}\n")

    logger.info(f"数据预处理信息已保存至: {info_path}")
    logger.info(f"预处理结果已保存至: {OUTPUT_BASE}")

    # 如果保存中间结果，额外保存训练集和测试集的描述统计
    if SAVE_INTERMEDIATE_RESULTS:
        X_train.describe().to_csv(os.path.join(intermediate_dir, "X_train_stats.csv"))
        X_test.describe().to_csv(os.path.join(intermediate_dir, "X_test_stats.csv"))
        logger.info(f"训练集/测试集描述统计已保存至 {intermediate_dir}")

    # 结束计时
    end_time = time.time()
    elapsed = end_time - start_time
    logger.info(f"模块1运行结束，耗时 {elapsed:.2f} 秒 ({elapsed/60:.2f} 分钟)")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()