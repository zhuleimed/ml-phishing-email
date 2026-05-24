#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模块10：模型部署Web服务（前后端分离版，队列分析适配版 V2.1）
================================================================================
功能概述：
    本模块基于Flask构建前后端分离的Web预测服务，用于预测研究生2026年再次中招
    钓鱼邮件的风险。与横截面版（V2.0）的主要区别：
        - 结局变量已由 MULTI_HIT 更换为 IS_HIT_2026（2026年是否中招），所有模型
          均基于该结局训练和评估。
        - 配置中的 FEATURES_TO_EXCLUDE 已包含 MULTI_HIT 和 RISK_LEVEL，因此
          部署预处理会自动排除这些列，预测模板中也不会包含它们。
        - 最优阈值（best_youden_threshold.txt）由模块7基于 IS_HIT_2026 计算，
          Web服务加载后将以该阈值替代默认0.5。
        - 前端预测表单会根据 raw_feature_names 动态生成，用户只需填写学生背景、
          学生行为、导师行为等特征，无需填写 MULTI_HIT 或 RISK_LEVEL。
        - 核心变量分析API（模块08）同步返回含 IS_HIT_2026 的横截面分析结果。

    主要功能：
        1. 自动生成部署预处理对象（编码器、缺失值填补均值、特征保留索引等），
           确保与训练阶段的数据处理完全一致。
        2. 加载最优预测模型（基于ABscore或AUC）、标准化器、特征名列表以及
           最优分类阈值。
        3. 提供单例预测接口：接收JSON格式的特征数据，返回风险概率、风险等级、
           以及SHAP解释图（瀑布图和静态力导向图，特征名已标注来源）。
        4. 提供批量预测接口：上传CSV/Excel文件，返回带预测结果的CSV文件下载链接。
        5. 提供预测模板下载（仅包含必要特征，已排除泄漏/共线变量）。
        6. 提供模型信息查询接口（特征名、特征重要性、阈值等）。
        7. 提供核心变量分析（模块08）结果的可视化数据接口，便于前端展示。

    前后端约定：
        - 前端通过AJAX请求各API，收到JSON响应后动态更新页面。
        - 所有预测均在后端完成，无需前端进行任何预处理。

输出文件：
    - deployment_artifacts.pkl              : 部署预处理对象（编码器、填补均值等）
    - LOG/10_deployment.log                 : Web服务运行日志

依赖模块：
    - config : 全局配置（变量类型、映射、路径、部署配置、排除特征等）
    - utils  : 公共工具函数（编码、交互特征生成等）
================================================================================
"""

import os
import sys
import time
import logging
import numpy as np
import pandas as pd
import joblib
import pickle
import base64
from io import BytesIO
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from flask import Flask, render_template, request, jsonify, send_file
import shap
shap.initjs()

import matplotlib.pyplot as plt
import seaborn as sns
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette('husl')

# 设置中文字体（确保部署环境中文字符正常显示）
plt.rcParams['font.sans-serif'] = [
    'Noto Sans CJK SC', 'Noto Sans CJK TC', 'Noto Sans CJK JP',
    'Droid Sans Fallback', 'DejaVu Sans'
]
plt.rcParams['axes.unicode_minus'] = False
plt.switch_backend('agg')  # 服务器无图形界面，使用非交互式后端

try:
    from config import (
        CSV_PATH, OUTPUT_BASE, RANDOM_STATE, TEST_SIZE,
        DO_CORRELATION_FILTER, CORRELATION_THRESHOLD,
        VAR_TYPES, ORDINAL_MAPPINGS, BINARY_MAPPING,
        FLASK_HOST, FLASK_PORT, FLASK_DEBUG, setup_environment,
        FEATURES_TO_EXCLUDE,
        GENERATE_INTERACTION_FEATURES, INTERACTION_PAIRS,
        CORE_VAR_OUTPUT_SUBDIR,
        DO_CORE_VARIABLES_ANALYSIS
    )
    from utils import generate_interaction_features
except ImportError as e:
    print(f"导入模块失败: {e}")
    sys.exit(1)

app = Flask(__name__)

LOG_DIR = os.path.join(OUTPUT_BASE, "LOG")
os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, "10_deployment.log"), encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# 全局变量
best_model = None
best_model_name = None
scaler = None
feature_names = None          # 模型最终使用的特征名（编码+过滤后）
raw_feature_names = None      # 原始输入特征名（排除泄漏/共线和结局列后）
nominal_encoders = None
ordinal_encoders = None
col_means = None
kept_feature_indices = None
X_train_bg = None            # SHAP背景样本
optimal_threshold = 0.5       # 默认阈值，将被模块7输出的最优阈值覆盖


# ==================== 离线生成部署预处理对象 ====================
def generate_deployment_artifacts_offline():
    """
    复现训练阶段的特征编码、排除泄漏/共线特征、缺失值填补、交互特征生成、
    相关性过滤（若启用）等逻辑，生成部署所需的预处理对象。
    注意：本函数读取配置中指定的原始数据集（CSV_PATH），但不依赖结局变量
          (IS_HIT_2026) 进行特征编码；IS_HIT_2026 仅作为结局在训练时使用，
          部署时不会出现在输入特征中。
    """
    global nominal_encoders, ordinal_encoders, col_means, kept_feature_indices, raw_feature_names
    deploy_artifacts_path = os.path.join(OUTPUT_BASE, "deployment_artifacts.pkl")

    # 如果已存在预处理对象，直接加载，避免重复生成
    if os.path.exists(deploy_artifacts_path):
        logger.info("检测到已存在的部署预处理对象，直接加载")
        with open(deploy_artifacts_path, "rb") as f:
            artifacts = pickle.load(f)
        nominal_encoders = artifacts['nominal_encoders']
        ordinal_encoders = artifacts['ordinal_encoders']
        col_means = artifacts['col_means']
        kept_feature_indices = artifacts['kept_feature_indices']
        raw_feature_names = artifacts['raw_feature_names']
        logger.info(f"部署预处理对象加载成功，原始输入特征列（排除泄漏/共线及结局后）: {raw_feature_names}")
        logger.info(f"部署时将排除以下特征: {FEATURES_TO_EXCLUDE}（已在 raw_feature_names 中排除）")
        return True

    logger.info("=" * 70)
    logger.info("首次运行：开始离线生成部署预处理对象（复现模块1逻辑）")
    logger.info("=" * 70)

    try:
        # 读取原始数据（含所有列）
        df = pd.read_csv(CSV_PATH, encoding='utf-8')
        if df.shape[1] == 1:
            logger.warning("检测到编码问题，尝试使用GBK编码...")
            df = pd.read_csv(CSV_PATH, encoding='GBK')

        # 确定需要保留的特征列：VAR_TYPES 中除结局变量(IS_HIT_2026)外的所有列，
        # 并进一步排除 FEATURES_TO_EXCLUDE 中的列（如 RISK_LEVEL、MULTI_HIT）
        feature_cols = [col for col in VAR_TYPES.keys() if col != 'IS_HIT_2026']
        existing_feature_cols = [col for col in feature_cols if col in df.columns]
        df = df[existing_feature_cols]

        # 排除配置中指定的泄漏/共线特征（MULTI_HIT、RISK_LEVEL等）
        if FEATURES_TO_EXCLUDE:
            exclude_present = [f for f in FEATURES_TO_EXCLUDE if f in df.columns]
            if exclude_present:
                df = df.drop(columns=exclude_present)
                logger.info(f"已从预处理特征中排除: {exclude_present}")

        # 记录原始特征名（即用户需要输入的列名）
        raw_feature_names = df.columns.tolist()
        logger.info(f"部署预处理使用的原始特征（共 {len(raw_feature_names)} 个）: {raw_feature_names}")

        # 初始化编码器存储
        nominal_encoders = {}
        ordinal_encoders = {}
        encoded_parts = []
        encoded_feature_names = []

        # 按照 VAR_TYPES 的定义逐列编码（与训练阶段完全一致）
        for col in raw_feature_names:
            vt = VAR_TYPES.get(col, 'nominal')
            data = df[col]

            if vt in ['numeric', 'binary']:
                # 数值型/二分类特征：直接转为浮点数（T_HIT_YEARS 的0值会被正确保留）
                encoded_parts.append(data.astype(float).values.reshape(-1, 1))
                encoded_feature_names.append(col)

            elif vt == 'ordinal':
                # 有序分类特征：使用映射表编码，缺失值填充为 -1（后续用均值填补）
                if col in ORDINAL_MAPPINGS:
                    mapping = ORDINAL_MAPPINGS[col]
                    mapped = data.astype(str).str.strip().map(mapping).fillna(-1).astype(int)
                    encoded_parts.append(mapped.values.reshape(-1, 1))
                    encoded_feature_names.append(col)
                else:
                    le = LabelEncoder()
                    encoded = le.fit_transform(data.astype(str))
                    encoded_parts.append(encoded.reshape(-1, 1))
                    encoded_feature_names.append(col)
                    ordinal_encoders[col] = le

            elif vt == 'nominal':
                # 无序分类特征：独热编码
                ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
                encoded = ohe.fit_transform(data.values.reshape(-1, 1))
                cats = ohe.categories_[0]
                new_names = [f"{col}_{cat}" for cat in cats]
                encoded_parts.append(encoded)
                encoded_feature_names.extend(new_names)
                nominal_encoders[col] = ohe

        X_encoded = np.hstack(encoded_parts)
        logger.info(f"编码后特征矩阵形状: {X_encoded.shape}，特征数: {len(encoded_feature_names)}")

        # 可选：生成交互特征（如 T_MAX_TYPE × S_MAX_TYPE）
        if GENERATE_INTERACTION_FEATURES:
            df_encoded = pd.DataFrame(X_encoded, columns=encoded_feature_names)
            df_encoded, new_names = generate_interaction_features(df_encoded, INTERACTION_PAIRS)
            X_encoded = df_encoded.values
            encoded_feature_names = df_encoded.columns.tolist()
            logger.info(f"已生成交互特征: {new_names}")

        # 计算训练集的列均值，用于后续缺失值填补
        col_means = np.nanmean(X_encoded, axis=0)
        if np.any(np.isnan(X_encoded)):
            inds = np.where(np.isnan(X_encoded))
            X_encoded[inds] = np.take(col_means, inds[1])
            logger.info("缺失值已用训练集列均值填补")

        # 相关性过滤（如果启用），记录保留的特征索引
        if DO_CORRELATION_FILTER:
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
            kept_feature_indices = to_keep
            logger.info(f"相关性过滤后保留 {len(kept_feature_indices)} 个特征")
        else:
            kept_feature_indices = list(range(X_encoded.shape[1]))
            logger.info("未启用相关性过滤，保留所有编码特征")

        # 保存所有预处理对象到文件
        artifacts = {
            'nominal_encoders': nominal_encoders,
            'ordinal_encoders': ordinal_encoders,
            'col_means': col_means,
            'kept_feature_indices': kept_feature_indices,
            'raw_feature_names': raw_feature_names
        }
        with open(deploy_artifacts_path, "wb") as f:
            pickle.dump(artifacts, f)

        logger.info(f"部署预处理对象已保存至: {deploy_artifacts_path}")
        logger.info("离线生成部署预处理对象完成")
        logger.info("=" * 70)
        return True

    except Exception as e:
        logger.error(f"离线生成部署预处理对象失败: {e}", exc_info=True)
        return False


# ==================== 加载模型和预处理对象 ====================
def load_all_artifacts():
    """
    加载训练阶段保存的最佳模型、标准化器、特征名列表、SHAP背景数据集，
    以及模块7输出的最优分类阈值。
    """
    global best_model, best_model_name, scaler, feature_names, X_train_bg, optimal_threshold
    logger.info("=" * 70)
    logger.info("开始加载模型和预处理对象...")
    logger.info(f"部署时将排除以下泄漏/共线特征: {FEATURES_TO_EXCLUDE}")

    try:
        # 加载最终指标表并选择最佳模型（优先ABscore，其次AUC）
        metrics_path = os.path.join(OUTPUT_BASE, "metrics_final.csv")
        if not os.path.exists(metrics_path):
            raise FileNotFoundError(f"未找到最终指标表 {metrics_path}")

        metrics_df = pd.read_csv(metrics_path, index_col=0)
        if 'ABscore' in metrics_df.columns and not metrics_df['ABscore'].isna().all():
            best_model_name = metrics_df['ABscore'].idxmax()
            best_score = metrics_df.loc[best_model_name, 'ABscore']
            logger.info(f"基于ABscore选择最优模型: {best_model_name} (ABscore={best_score:.4f})")
        else:
            best_model_name = metrics_df['AUC'].idxmax()
            best_score = metrics_df.loc[best_model_name, 'AUC']
            logger.info(f"基于AUC选择最优模型: {best_model_name} (AUC={best_score:.4f})")

        # 加载最佳模型文件
        model_path = os.path.join(OUTPUT_BASE, "models", f"{best_model_name}.joblib")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"最优模型文件不存在: {model_path}")
        best_model = joblib.load(model_path)
        logger.info(f"最优模型 {best_model_name} 加载成功")

        # 加载标准化器
        scaler_path = os.path.join(OUTPUT_BASE, "scaler.joblib")
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"标准化器文件不存在: {scaler_path}")
        scaler = joblib.load(scaler_path)
        logger.info("标准化器加载成功")

        # 加载模型最终使用的特征名（编码+过滤后的列名）
        feature_names_path = os.path.join(OUTPUT_BASE, "feature_names.pkl")
        if not os.path.exists(feature_names_path):
            raise FileNotFoundError(f"特征名文件不存在: {feature_names_path}")
        with open(feature_names_path, "rb") as f:
            feature_names = pickle.load(f)
        logger.info(f"最终特征名列表加载成功，共 {len(feature_names)} 个特征")

        # 加载训练集部分样本作为SHAP的背景数据集（用于PermutationExplainer）
        X_train_path = os.path.join(OUTPUT_BASE, "X_train.joblib")
        if not os.path.exists(X_train_path):
            raise FileNotFoundError(f"训练集文件不存在: {X_train_path}")
        X_train = joblib.load(X_train_path)
        X_train_bg = shap.sample(X_train, 100, random_state=RANDOM_STATE) if X_train.shape[0] > 100 else X_train
        logger.info(f"SHAP背景数据集加载成功，共 {X_train_bg.shape[0]} 个样本")

        # 加载模块7输出的最优阈值（基于Youden指数）
        threshold_path = os.path.join(OUTPUT_BASE, "best_youden_threshold.txt")
        if os.path.exists(threshold_path):
            with open(threshold_path, 'r') as f:
                optimal_threshold = float(f.read().strip())
            logger.info(f"加载最优阈值: {optimal_threshold}")
        else:
            logger.info("未找到最优阈值文件，使用默认阈值 0.5")

        logger.info("所有对象加载完成，服务准备就绪")
        logger.info("=" * 70)
        return True

    except Exception as e:
        logger.error(f"加载对象失败: {e}", exc_info=True)
        return False


# ==================== 预处理函数（与训练阶段完全一致） ====================
def preprocess_raw_data(raw_data):
    """
    将用户输入的原始特征数据转换为模型可接受的标准化特征矩阵。
    处理步骤：
        1. 过滤输入数据，仅保留 raw_feature_names 中定义的列。
        2. 按 VAR_TYPES 进行编码（数值/有序/独热）。
        3. 如果配置启用交互特征，则生成交互项。
        4. 使用训练集的列均值填补缺失值。
        5. 保留相关性过滤后的特征索引（若启用）。
        6. 使用训练集拟合的标准化器进行 Z-score 标准化。

    参数：
        raw_data : dict or pd.DataFrame, 原始特征数据

    返回：
        X_scaled_df : pd.DataFrame, 标准化后的特征矩阵
    """
    if isinstance(raw_data, dict):
        df = pd.DataFrame([raw_data])
    else:
        df = raw_data.copy()

    logger.info(f"开始预处理数据，样本数: {df.shape[0]}")

    # 仅保留配置中定义的原始输入特征列（raw_feature_names）
    missing_cols = [col for col in raw_feature_names if col not in df.columns]
    if missing_cols:
        raise ValueError(f"输入数据缺少以下必需特征: {missing_cols}")

    df = df[raw_feature_names]

    encoded_parts = []
    encoded_feature_names = []

    for col in raw_feature_names:
        vt = VAR_TYPES.get(col, 'nominal')
        data = df[col]

        if vt in ['numeric', 'binary']:
            # 数值特征直接转换为浮点数
            encoded_parts.append(data.astype(float).values.reshape(-1, 1))
            encoded_feature_names.append(col)

        elif vt == 'ordinal':
            if col in ORDINAL_MAPPINGS:
                mapping = ORDINAL_MAPPINGS[col]
                mapped = data.astype(str).str.strip().map(mapping).fillna(-1).astype(int)
                encoded_parts.append(mapped.values.reshape(-1, 1))
                encoded_feature_names.append(col)
            else:
                if col not in ordinal_encoders:
                    raise ValueError(f"有序分类变量 {col} 无对应的编码器")
                le = ordinal_encoders[col]
                encoded = le.transform(data.astype(str))
                encoded_parts.append(encoded.reshape(-1, 1))
                encoded_feature_names.append(col)

        elif vt == 'nominal':
            if col not in nominal_encoders:
                raise ValueError(f"无序分类变量 {col} 无对应的编码器")
            ohe = nominal_encoders[col]
            encoded = ohe.transform(data.values.reshape(-1, 1))
            cats = ohe.categories_[0]
            new_names = [f"{col}_{cat}" for cat in cats]
            encoded_parts.append(encoded)
            encoded_feature_names.extend(new_names)

    X_encoded = np.hstack(encoded_parts)

    # 生成交互特征
    if GENERATE_INTERACTION_FEATURES:
        df_encoded = pd.DataFrame(X_encoded, columns=encoded_feature_names)
        df_encoded, _ = generate_interaction_features(df_encoded, INTERACTION_PAIRS)
        X_encoded = df_encoded.values
        encoded_feature_names = df_encoded.columns.tolist()

    # 使用训练集均值填补缺失值
    if np.any(np.isnan(X_encoded)):
        inds = np.where(np.isnan(X_encoded))
        X_encoded[inds] = np.take(col_means, inds[1])
        logger.info("缺失值已用训练集列均值填补")

    # 应用相关性过滤（保留训练时选择的特征）
    X_encoded_filtered = X_encoded[:, kept_feature_indices]
    X_final = pd.DataFrame(X_encoded_filtered, columns=feature_names)

    # 标准化
    X_scaled = scaler.transform(X_final)
    X_scaled_df = pd.DataFrame(X_scaled, columns=feature_names)

    logger.info("数据预处理完成")
    return X_scaled_df


# ==================== 生成SHAP解释图 ====================
def generate_shap_explanations(X_sample):
    """
    为单例预测生成SHAP瀑布图和静态力导向图，并标注特征来源。
    支持树模型（TreeExplainer）和非树模型（PermutationExplainer）。
    """
    logger.info("开始计算SHAP值并生成解释图")

    try:
        from sklearn.ensemble import AdaBoostClassifier

        if hasattr(best_model, 'feature_importances_') and not isinstance(best_model, AdaBoostClassifier):
            explainer = shap.TreeExplainer(best_model)
            logger.info("使用TreeExplainer解释模型")
            ev = explainer.expected_value
            if isinstance(ev, (list, np.ndarray)) and len(ev) == 2:
                base_value = float(ev[1])
            else:
                base_value = float(ev)
            shap_values = explainer.shap_values(X_sample)
            # 处理多分类/二分类的SHAP值形状
            if isinstance(shap_values, list) and len(shap_values) == 2:
                shap_values = shap_values[1]   # 正类SHAP值
            elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
                shap_values = shap_values[:, :, 1]
        else:
            logger.info("使用PermutationExplainer解释模型")
            explainer = shap.PermutationExplainer(best_model.predict_proba, X_train_bg, n_jobs=1)
            y_bg_proba = best_model.predict_proba(X_train_bg)[:, 1]
            base_value = float(np.mean(y_bg_proba))
            shap_values = explainer.shap_values(X_sample)
            if isinstance(shap_values, list) and len(shap_values) == 2:
                shap_values = shap_values[1]
            elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
                shap_values = shap_values[:, :, 1]

        # 确保单样本形状为 (n_features,)
        if shap_values.ndim == 2 and shap_values.shape[0] == 1:
            shap_values = shap_values[0]
        elif shap_values.ndim > 1:
            shap_values = shap_values.flatten()

        if X_sample.shape[0] != 1:
            raise ValueError(f"X_sample 应为单样本，实际形状 {X_sample.shape}")

        # 为特征名添加来源标注（便于解释）
        display_names = []
        for f in feature_names:
            if f.startswith('S_'):
                display_names.append(f"{f}[学生]")
            elif f.startswith('T_'):
                display_names.append(f"{f}[导师]")
            elif '_x_' in f:
                display_names.append(f"{f}[交互]")
            else:
                display_names.append(f)

        explanation = shap.Explanation(
            values=shap_values,
            base_values=base_value,
            data=X_sample.iloc[0, :].values,
            feature_names=display_names
        )

        # 瀑布图
        plt.figure(figsize=(10, 6))
        shap.plots.waterfall(explanation, max_display=10, show=False)
        plt.title("特征贡献瀑布图 (SHAP值)", fontsize=12)
        plt.tight_layout()
        buffer = BytesIO()
        plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
        buffer.seek(0)
        waterfall_base64 = base64.b64encode(buffer.read()).decode('utf-8')
        plt.close()

        # 力导向图（静态PNG）
        plt.figure(figsize=(12, 3))
        shap.force_plot(
            base_value,
            shap_values,
            X_sample.iloc[0, :].values,
            feature_names=display_names,
            matplotlib=True,
            show=False
        )
        plt.title("SHAP力导向图 (静态)", fontsize=10)
        plt.tight_layout()
        buffer_force = BytesIO()
        plt.savefig(buffer_force, format='png', dpi=150, bbox_inches='tight')
        buffer_force.seek(0)
        force_base64 = base64.b64encode(buffer_force.read()).decode('utf-8')
        plt.close()

        # 生成HTML中可直接显示图片的标签
        force_html = f'<img src="data:image/png;base64,{force_base64}" alt="SHAP力导向图" style="max-width:100%; border:1px solid #ddd; border-radius:4px; margin-top:10px;">'

        logger.info("SHAP瀑布图和静态力图生成成功")
        return {'waterfall_base64': waterfall_base64, 'force_html': force_html}

    except Exception as e:
        logger.error(f"生成SHAP解释失败: {e}", exc_info=True)
        return None


# ==================== Flask 路由 ====================
@app.route('/')
def index():
    """渲染前端预测页面，传递配置参数"""
    # 格式化阈值，保留两位小数（如 14.00）
    optimal_threshold_percent = f"{optimal_threshold * 100:.2f}"
    form_config = {
        'VAR_TYPES': VAR_TYPES,
        'ORDINAL_MAPPINGS': ORDINAL_MAPPINGS,
        'BINARY_MAPPING': BINARY_MAPPING,
        'raw_feature_names': raw_feature_names,
        'best_model_name': best_model_name,
        'optimal_threshold': optimal_threshold,
        'optimal_threshold_percent': optimal_threshold_percent,  # 新增，格式化字符串
        'excluded_features': FEATURES_TO_EXCLUDE,
        'core_analysis_enabled': DO_CORE_VARIABLES_ANALYSIS
    }
    return render_template('index.html', config=form_config)


@app.route('/api/predict_single', methods=['POST'])
def predict_single():
    """
    单例预测接口：
    接收JSON格式的学生特征数据，返回2026年中招风险概率、风险等级及SHAP解释图。
    """
    try:
        raw_data = request.get_json()
        logger.info(f"收到单例预测请求")

        X_scaled = preprocess_raw_data(raw_data)
        logger.info(f"预处理后特征矩阵形状: {X_scaled.shape}")

        if hasattr(best_model, 'predict_proba'):
            prob = best_model.predict_proba(X_scaled)[0, 1]
        else:
            prob = best_model.predict(X_scaled)[0]

        # 基于最优阈值判定风险等级
        risk_level = "高风险" if prob >= optimal_threshold else "低风险"
        risk_color = "#dc3545" if prob >= optimal_threshold else "#28a745"

        logger.info(f"预测完成，2026年中招风险概率: {prob:.4f}, 风险等级: {risk_level}")

        # 生成SHAP解释图
        shap_explanations = generate_shap_explanations(X_scaled)
        if shap_explanations is None:
            shap_explanations = {'waterfall_base64': None, 'force_html': None}

        return jsonify({
            'success': True,
            'probability': round(float(prob) * 100, 2),       # 百分比
            'risk_level': risk_level,
            'risk_color': risk_color,
            'optimal_threshold': round(optimal_threshold * 100, 2),
            'waterfall_img': shap_explanations['waterfall_base64'],
            'force_html': shap_explanations['force_html'],
            'model_name': best_model_name
        })

    except Exception as e:
        logger.error(f"单例预测失败: {e}", exc_info=True)
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/download_template')
def download_template():
    """
    下载CSV预测模板：模板包含 raw_feature_names 中的特征列（已排除 MULTI_HIT 等）。
    """
    try:
        template_df = pd.DataFrame(columns=raw_feature_names)
        buffer = BytesIO()
        template_df.to_csv(buffer, index=False, encoding='utf-8-sig')
        buffer.seek(0)
        return send_file(
            buffer,
            mimetype='text/csv',
            as_attachment=True,
            download_name='钓鱼邮件中招风险预测模板（2026队列）.csv'
        )
    except Exception as e:
        logger.error(f"下载模板失败: {e}", exc_info=True)
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/predict_batch', methods=['POST'])
def predict_batch():
    """
    批量预测接口：上传CSV/Excel文件，返回带有预测概率和风险等级的CSV文件。
    """
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'message': "未上传文件"}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({'success': False, 'message': "未选择文件"}), 400

        if file.filename.endswith('.csv'):
            df = pd.read_csv(file, encoding='utf-8')
        elif file.filename.endswith('.xlsx'):
            df = pd.read_excel(file)
        else:
            return jsonify({'success': False, 'message': "仅支持CSV和Excel文件"}), 400

        logger.info(f"收到批量预测请求，样本数: {df.shape[0]}")

        missing_cols = [col for col in raw_feature_names if col not in df.columns]
        if missing_cols:
            return jsonify({'success': False, 'message': f"缺少列: {missing_cols}"}), 400

        X_scaled = preprocess_raw_data(df)

        if hasattr(best_model, 'predict_proba'):
            probs = best_model.predict_proba(X_scaled)[:, 1]
        else:
            probs = best_model.predict(X_scaled)

        df_result = df.copy()
        df_result['2026年中招风险概率(%)'] = np.round(probs * 100, 2)
        df_result['风险等级'] = ['高风险' if p >= optimal_threshold else '低风险' for p in probs]
        df_result['预测模型'] = best_model_name
        df_result['最优阈值(%)'] = round(optimal_threshold * 100, 2)

        buffer = BytesIO()
        df_result.to_csv(buffer, index=False, encoding='utf-8-sig')
        buffer.seek(0)
        result_base64 = base64.b64encode(buffer.read()).decode('utf-8')

        logger.info(f"批量预测完成，共处理 {df.shape[0]} 个样本")

        return jsonify({
            'success': True,
            'sample_count': df.shape[0],
            'result_csv': result_base64,
            'model_name': best_model_name,
            'optimal_threshold': round(optimal_threshold * 100, 2)
        })

    except Exception as e:
        logger.error(f"批量预测失败: {e}", exc_info=True)
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/get_model_info')
def get_model_info():
    """获取当前模型的基本信息（名称、特征数、特征重要性等）"""
    try:
        feature_importance = None
        if hasattr(best_model, 'feature_importances_'):
            feature_importance = best_model.feature_importances_.tolist()

        return jsonify({
            'success': True,
            'model_name': best_model_name,
            'feature_count': len(feature_names),
            'optimal_threshold': optimal_threshold,
            'feature_names': feature_names,
            'feature_importance': feature_importance,
            'excluded_features': FEATURES_TO_EXCLUDE
        })

    except Exception as e:
        logger.error(f"获取模型信息失败: {e}")
        return jsonify({'success': False, 'message': str(e)}), 500


# ==================== 核心变量分析结果API（队列版模块08） ====================
@app.route('/api/core_variables/summary')
def core_variables_summary():
    """
    返回核心变量分析（模块08）的结果摘要JSON，包含描述性统计、相关系数、
    条件概率等，同时包含 IS_HIT_2026 相关指标。
    """
    import math

    core_dir = os.path.join(OUTPUT_BASE, CORE_VAR_OUTPUT_SUBDIR)
    if not os.path.exists(core_dir):
        return jsonify({'success': False, 'message': '核心变量分析结果目录不存在，请先运行模块08。'}), 404

    def clean_nan(obj):
        if isinstance(obj, dict):
            return {k: clean_nan(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [clean_nan(v) for v in obj]
        elif isinstance(obj, float):
            if math.isnan(obj) or math.isinf(obj):
                return None
            return obj
        else:
            return obj

    summary = {}
    try:
        desc_path = os.path.join(core_dir, "descriptive_stats.csv")
        if os.path.exists(desc_path):
            desc_df = pd.read_csv(desc_path)
            desc_dict = {}
            for var in desc_df['变量'].unique():
                sub = desc_df[desc_df['变量'] == var][['水平', '频数', '占比(%)']]
                sub = sub.replace({np.nan: None})
                desc_dict[var] = sub.to_dict(orient='records')
            summary['descriptive_stats'] = desc_dict

        corr_path = os.path.join(core_dir, "correlation_matrix.csv")
        if os.path.exists(corr_path):
            corr_df = pd.read_csv(corr_path, index_col=0)
            corr_dict = corr_df.replace({np.nan: None}).to_dict(orient='index')
            summary['correlation_matrix'] = corr_dict

        # 加载两个结局的卡方检验
        for outcome in ['MULTI_HIT', 'IS_HIT_2026']:
            chi2_path = os.path.join(core_dir, f"chi2_summary_{outcome}.csv")
            if os.path.exists(chi2_path):
                chi2_df = pd.read_csv(chi2_path)
                chi2_df = chi2_df.replace({np.nan: None})
                summary[f'chi2_summary_{outcome}'] = chi2_df.to_dict(orient='records')

        for var in ['T_MAX_TYPE', 'S_MAX_TYPE']:
            for outcome in ['MULTI_HIT', 'IS_HIT_2026']:
                cond_path = os.path.join(core_dir, f"cond_prob_{var}_vs_{outcome}.csv")
                if os.path.exists(cond_path):
                    cond_df = pd.read_csv(cond_path)
                    cond_df = cond_df.replace({np.nan: None})
                    summary[f'cond_prob_{var}_{outcome}'] = cond_df.to_dict(orient='records')

        img_files = [f for f in os.listdir(core_dir) if f.endswith(('.png', '.html'))]
        summary['available_plots'] = img_files

        summary = clean_nan(summary)
        return jsonify({'success': True, 'data': summary})

    except Exception as e:
        logger.error(f"获取核心变量摘要失败: {e}", exc_info=True)
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/core_variables/plot/<path:filename>')
def core_variables_plot(filename):
    """返回核心变量分析目录下的指定图片或HTML文件"""
    core_dir = os.path.join(OUTPUT_BASE, CORE_VAR_OUTPUT_SUBDIR)
    file_path = os.path.join(core_dir, filename)
    if not os.path.exists(file_path):
        return jsonify({'success': False, 'message': f'文件 {filename} 不存在。'}), 404

    if not os.path.realpath(file_path).startswith(os.path.realpath(core_dir)):
        return jsonify({'success': False, 'message': '非法文件路径。'}), 403

    if filename.endswith('.png'):
        return send_file(file_path, mimetype='image/png')
    elif filename.endswith('.html'):
        with open(file_path, 'r', encoding='utf-8') as f:
            html_content = f.read()
        return html_content
    else:
        return jsonify({'success': False, 'message': '不支持的文件类型。'}), 400


# ==================== 主函数 ====================
def main():
    start_time = time.time()
    logger.info("=" * 70)
    logger.info("模块10：模型部署Web服务（队列分析版，结局: IS_HIT_2026）开始运行")
    logger.info("=" * 70)

    setup_environment()

    if not generate_deployment_artifacts_offline():
        logger.error("部署预处理对象生成/加载失败，服务启动终止")
        sys.exit(1)

    if not load_all_artifacts():
        logger.error("模型和预处理对象加载失败，服务启动终止")
        sys.exit(1)

    done_file = os.path.join(LOG_DIR, "10_deployment.done")
    with open(done_file, "w") as f:
        f.write(f"完成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"最优模型: {best_model_name}\n")
        f.write(f"最优阈值: {optimal_threshold}\n")
        f.write(f"服务地址: http://{FLASK_HOST}:{FLASK_PORT}\n")
        f.write(f"已排除特征: {FEATURES_TO_EXCLUDE}\n")
        if DO_CORE_VARIABLES_ANALYSIS:
            f.write("核心变量分析API已启用\n")

    logger.info(f"启动Flask服务，地址: http://{FLASK_HOST}:{FLASK_PORT}")

    try:
        app.run(host=FLASK_HOST, port=FLASK_PORT, debug=FLASK_DEBUG, use_reloader=False)
    except KeyboardInterrupt:
        logger.info("用户手动停止服务")
    except Exception as e:
        logger.error(f"服务启动失败: {e}", exc_info=True)
        sys.exit(1)

    end_time = time.time()
    elapsed = end_time - start_time
    logger.info(f"模块10运行结束，服务运行时长 {elapsed:.2f} 秒 ({elapsed/60:.2f} 分钟)")


if __name__ == "__main__":
    main()