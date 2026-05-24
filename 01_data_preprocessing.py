#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模块1：数据预处理（增强版）
功能：
    1. 加载risk_data_20260408.csv，根据VAR_TYPES进行特征编码
    2. 排除FEATURES_TO_EXCLUDE中定义的泄漏特征（如RISK_LEVEL）
    3. 缺失值填补（列均值）
    4. 可选：相关性过滤（剔除相关系数≥0.6的冗余特征，默认关闭）
    5. 划分训练集和测试集（分层抽样，比例TEST_SIZE）
    6. 标准化（Z-score）
    7. 新增：数据泄漏检测（特征与结局相关性、交叉表等）
    8. 新增：保存更多中间结果（编码后数据框、相关性矩阵等）
    9. 保存所有中间结果供后续模块使用

输出文件：
    - X_train.joblib, X_test.joblib : 标准化后的特征矩阵（DataFrame）
    - y_train.pkl, y_test.pkl : 标签
    - scaler.joblib : 标准化器
    - feature_names.pkl : 特征名列表
    - data_preprocessed.joblib : 完整预处理数据
    - feature_selection/ : 相关性过滤图表和数据（如果启用）
    - leakage_detection/ : 数据泄漏检测报告和图表
    - intermediate/ : 编码后数据框等中间结果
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
        setup_environment
    )
    from utils import (
        save_plot_data_text, detect_data_leakage,
        save_dataframe_with_info, print_cross_tab_with_chi2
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
    加载CSV，排除泄漏特征，根据VAR_TYPES编码特征，处理缺失值，可选相关性过滤。
    返回：
        X_encoded : np.ndarray, 编码后的特征矩阵
        y : np.ndarray, 标签
        feature_names : list, 编码后的特征名
        df_raw_processed : pd.DataFrame, 处理后的原始数据（未编码，用于泄漏检测）
    """
    logger.info(f"正在加载数据: {csv_path}")
    df = pd.read_csv(csv_path, encoding='utf-8')

    # 检查数据编码问题，尝试其他编码
    if df.shape[1] == 1:
        logger.warning("检测到编码问题，尝试使用GBK编码重新加载...")
        try:
            df = pd.read_csv(csv_path, encoding='GBK')
        except:
            try:
                df = pd.read_csv(csv_path, encoding='gb2312')
            except:
                logger.error("无法正确读取CSV文件，请检查文件编码")
                sys.exit(1)

    # 仅保留VAR_TYPES中定义的列 + 结局变量
    valid_columns = [col for col in df.columns if col in VAR_TYPES or col == 'MULTI_HIT']
    df = df[valid_columns]
    logger.info(f"保留了以下列: {valid_columns}")

    if 'MULTI_HIT' not in df.columns:
        raise ValueError("数据集中必须包含结局变量 MULTI_HIT")

    # 处理二分类结局变量
    if 'MULTI_HIT' in BINARY_MAPPING:
        mapping = BINARY_MAPPING['MULTI_HIT']
        df['MULTI_HIT'] = df['MULTI_HIT'].map(mapping)
        logger.info(f"二分类变量 MULTI_HIT 已编码: {mapping}")

    # ========== 排除泄漏特征 ==========
    if FEATURES_TO_EXCLUDE:
        logger.info(f"正在排除泄漏特征: {FEATURES_TO_EXCLUDE}")
        existing_exclude = [f for f in FEATURES_TO_EXCLUDE if f in df.columns]
        if existing_exclude:
            df = df.drop(columns=existing_exclude)
            logger.info(f"已排除: {existing_exclude}")
        else:
            logger.info("没有找到需要排除的特征列")

    # 保存处理后的原始数据（用于泄漏检测）
    df_raw_processed = df.copy()

    # 分离特征和标签
    y = df['MULTI_HIT'].values
    X_raw = df.drop(columns=['MULTI_HIT'])

    # 记录原始特征名
    feature_names_raw = X_raw.columns.tolist()
    logger.info(f"原始特征（编码前）: {feature_names_raw}")

    # 对特征进行编码
    encoded_parts = []
    encoded_feature_names = []

    # 保存编码器供部署使用（后续会保存到deployment_artifacts）
    nominal_encoders = {}
    ordinal_encoders = {}

    for col in X_raw.columns:
        vt = VAR_TYPES.get(col, 'nominal')
        data = X_raw[col]

        if vt in ['numeric', 'binary']:
            # 数值型变量
            encoded_parts.append(data.astype(float).values.reshape(-1, 1))
            encoded_feature_names.append(col)

        elif vt == 'ordinal':
            # 有序分类变量
            if col in ORDINAL_MAPPINGS:
                mapping = ORDINAL_MAPPINGS[col]
                # 处理可能的NaN值
                mapped = data.map(mapping).fillna(-1).astype(int)
                encoded_parts.append(mapped.values.reshape(-1, 1))
                encoded_feature_names.append(col)
                logger.info(f"有序变量 {col} 已编码: {mapping}")
            else:
                le = LabelEncoder()
                encoded = le.fit_transform(data.astype(str))
                encoded_parts.append(encoded.reshape(-1, 1))
                encoded_feature_names.append(col)
                ordinal_encoders[col] = le
                logger.info(f"注意：列 {col} 为有序变量但未提供映射，使用LabelEncoder编码。")

        elif vt == 'nominal':
            # 无序分类变量
            ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
            encoded = ohe.fit_transform(data.values.reshape(-1, 1))
            cats = ohe.categories_[0]
            new_names = [f"{col}_{cat}" for cat in cats]
            encoded_parts.append(encoded)
            encoded_feature_names.extend(new_names)
            nominal_encoders[col] = ohe
            logger.info(f"无序变量 {col} 已独热编码，生成 {len(new_names)} 个新特征")

    X_encoded = np.hstack(encoded_parts)
    logger.info(f"编码后特征矩阵形状: {X_encoded.shape}")
    logger.info(f"编码后特征名数量: {len(encoded_feature_names)}")

    # 缺失值处理（均值填补）
    col_means = np.nanmean(X_encoded, axis=0)
    if np.any(np.isnan(X_encoded)):
        inds = np.where(np.isnan(X_encoded))
        X_encoded[inds] = np.take(col_means, inds[1])
        logger.info("缺失值已用列均值填补。")

    # ========== 保存编码后的数据框（用于检查） ==========
    if SAVE_INTERMEDIATE_RESULTS:
        inter_dir = os.path.join(OUTPUT_BASE, "intermediate")
        os.makedirs(inter_dir, exist_ok=True)
        encoded_df = pd.DataFrame(X_encoded, columns=encoded_feature_names)
        save_dataframe_with_info(encoded_df, "encoded_features", inter_dir,
                                 "编码后的特征矩阵（未标准化、未过滤）")

    # 相关性过滤
    if do_correlation_filter:
        logger.info("开始相关性过滤...")
        # 计算相关系数矩阵
        corr_matrix = np.corrcoef(X_encoded.T)

        # 保留特征索引
        to_keep = []
        for i in range(X_encoded.shape[1]):
            keep = True
            for j in to_keep:
                if abs(corr_matrix[i, j]) >= CORRELATION_THRESHOLD:
                    keep = False
                    break
            if keep:
                to_keep.append(i)

        # 过滤特征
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

        # 准备数据字典
        corr_data = {'feature_i': [], 'feature_j': [], 'correlation': []}
        for i in range(corr_matrix.shape[0]):
            for j in range(i+1, corr_matrix.shape[1]):
                corr_data['feature_i'].append(i)
                corr_data['feature_j'].append(j)
                corr_data['correlation'].append(corr_matrix[i, j])

        desc_corr = f"特征相关性矩阵。相关系数绝对值≥{CORRELATION_THRESHOLD}的特征被认为是冗余的，会剔除其中一个。"

        # 使用通用保存函数
        save_plot_data_text(fig_corr, corr_data, desc_corr, save_dir, 'correlation_matrix')
        plt.close(fig_corr)
        logger.info(f"相关性矩阵图已保存至 {save_dir}/correlation_matrix.png")
    else:
        logger.info("相关性过滤已禁用，保留所有编码特征。")

    return X_encoded, y, encoded_feature_names, df_raw_processed

def prepare_train_test(X, y, feature_names, test_size=0.3):
    """
    划分训练集和测试集（分层抽样），并进行标准化。
    返回：
        X_train_scaled : pd.DataFrame, 标准化后的训练特征
        X_test_scaled : pd.DataFrame, 标准化后的测试特征
        y_train, y_test : np.ndarray
        scaler : StandardScaler 实例
    """
    logger.info("划分训练集和测试集...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )
    logger.info(f"训练集: {X_train.shape[0]} 样本, 测试集: {X_test.shape[0]} 样本")
    logger.info(f"训练集阳性率: {y_train.mean():.3f}, 测试集阳性率: {y_test.mean():.3f}")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 转换为DataFrame保留特征名
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=feature_names)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=feature_names)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

# ==================== 数据泄漏检测函数 ====================
def perform_leakage_detection(df_raw, y, feature_names_encoded, output_dir):
    """
    执行数据泄漏检测：
        1. 原始特征（所有列，排除结局）与结局的交叉表和卡方检验（跳过唯一值过多的列）
        2. 编码后特征与结局的相关系数
        3. 生成泄漏检测报告
    """
    leakage_dir = os.path.join(output_dir, "leakage_detection")
    os.makedirs(leakage_dir, exist_ok=True)

    logger.info("开始数据泄漏检测...")

    # 1. 原始特征与结局的交叉表（适用于分类变量及低基数数值变量）
    cols_to_check = [col for col in df_raw.columns if col != 'MULTI_HIT']
    for col in cols_to_check:
        # 如果该列唯一值数量过多（>20），跳过卡方检验
        if df_raw[col].nunique() > 20:
            logger.info(f"  特征 {col} 唯一值数量过多 ({df_raw[col].nunique()})，跳过卡方检验")
            continue
        try:
            cross_tab, p_val = print_cross_tab_with_chi2(df_raw, col, 'MULTI_HIT', leakage_dir)
            if p_val < 0.05:
                logger.info(f"  特征 {col} 与结局显著相关 (p={p_val:.4e})，请检查是否泄漏")
            else:
                logger.info(f"  特征 {col} 与结局无显著相关 (p={p_val:.4e})")
        except Exception as e:
            logger.warning(f"  交叉表计算失败 {col}: {e}")

    logger.info("数据泄漏检测完成，结果保存在 leakage_detection/ 目录")

# ==================== 主函数 ====================
def main():
    start_time = time.time()
    logger.info("=" * 60)
    logger.info("模块1：数据预处理 开始运行")
    logger.info("=" * 60)

    # 设置环境变量（CPU亲和性、线程数限制）
    setup_environment()

    # 创建输出目录
    os.makedirs(OUTPUT_BASE, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    intermediate_dir = os.path.join(OUTPUT_BASE, "intermediate")
    if SAVE_INTERMEDIATE_RESULTS:
        os.makedirs(intermediate_dir, exist_ok=True)

    # 1. 加载并预处理数据（排除泄漏特征、编码）
    X, y, feature_names, df_raw_processed = load_and_preprocess_data(
        CSV_PATH, do_correlation_filter=DO_CORRELATION_FILTER
    )

    # 2. 数据泄漏检测（增强）
    leakage_dir = os.path.join(OUTPUT_BASE, "leakage_detection")
    os.makedirs(leakage_dir, exist_ok=True)

    # 对原始特征进行交叉表检验
    perform_leakage_detection(df_raw_processed, y, feature_names, OUTPUT_BASE)

    # 使用编码后的特征矩阵进行相关系数检测
    X_encoded_df = pd.DataFrame(X, columns=feature_names)
    corr_df = detect_data_leakage(X_encoded_df, y, feature_names, leakage_dir)
    logger.info("编码后特征与结局相关系数已保存。")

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

    # 保存完整预处理数据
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
        'positive_rate': y.mean(),
        'train_positive_rate': y_train.mean(),
        'test_positive_rate': y_test.mean(),
        'excluded_features': FEATURES_TO_EXCLUDE,
        'feature_names': feature_names
    }

    info_path = os.path.join(OUTPUT_BASE, "data_info.txt")
    with open(info_path, 'w', encoding='utf-8') as f:
        f.write("钓鱼邮件中招风险预测数据预处理信息\n")
        f.write("=" * 50 + "\n")
        f.write(f"总样本数: {data_info['total_samples']}\n")
        f.write(f"总特征数: {data_info['total_features']}\n")
        f.write(f"训练集样本数: {data_info['train_samples']}\n")
        f.write(f"测试集样本数: {data_info['test_samples']}\n")
        f.write(f"总体阳性率（多次中招）: {data_info['positive_rate']:.3f}\n")
        f.write(f"训练集阳性率: {data_info['train_positive_rate']:.3f}\n")
        f.write(f"测试集阳性率: {data_info['test_positive_rate']:.3f}\n")
        f.write(f"已排除的泄漏特征: {data_info['excluded_features']}\n")
        f.write("\n特征列表:\n")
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
    logger.info("=" * 60)

if __name__ == "__main__":
    main()