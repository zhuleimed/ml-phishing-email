#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模块10：模型部署Web服务（前后端分离版，扩展版 V2.0）
================================================================================
功能概述：
    1. 基于Flask框架构建前后端分离的Web预测服务。
    2. 同步训练阶段的特征排除逻辑（排除 FEATURES_TO_EXCLUDE 中的特征，如 RISK_LEVEL）。
    3. 加载最优模型（基于ABscore或AUC）、标准化器、部署预处理对象。
    4. 提供单例预测、批量预测、模板下载、模型信息查询接口。
    5. 生成SHAP解释图（瀑布图、力导向图），并标注特征来源。
    6. 自动加载模块7输出的最优阈值（best_youden_threshold.txt），替代默认0.5阈值。
    7. 【新增】前端表单适配新增特征：
        - S_HIT_YEARS（学生中招年份数量）
        - S_MAX_TYPE（学生中招行为等级）
        - T_HIT_YEARS（导师中招年份数量，含0值）
        - T_MAX_TYPE（导师中招行为等级，含0值）
    8. 【新增】提供核心变量分析结果（模块08）的API接口：
        - /api/core_variables/summary : 返回描述性统计、相关系数、条件概率等JSON摘要
        - /api/core_variables/plot/<name> : 返回指定的分析图表（如热力图、桑基图）文件

依赖模块：
    - config : 全局配置（变量类型、映射、路径、部署配置等）
    - utils  : 公共工具函数（编码、绘图等）

修改说明（V2.0）：
    - 新增学生和导师行为特征，更新VAR_TYPES和ORDINAL_MAPPINGS。
    - 0值在T_MAX_TYPE中为有效值，不被视为缺失。
    - 前端模板传递参数更新，包含新特征列表。
    - 新增核心变量分析API接口，支持前端展示导师-学生行为关联。
================================================================================
"""

import os
import sys
import time
import logging
import re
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

# 设置中文字体
plt.rcParams['font.sans-serif'] = [
    'Noto Sans CJK SC', 'Noto Sans CJK TC', 'Noto Sans CJK JP',
    'Droid Sans Fallback', 'DejaVu Sans'
]
plt.rcParams['axes.unicode_minus'] = False
plt.switch_backend('agg')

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
feature_names = None
raw_feature_names = None
nominal_encoders = None
ordinal_encoders = None
col_means = None
kept_feature_indices = None
X_train_bg = None
optimal_threshold = 0.5  # 默认阈值，将被最优阈值覆盖


# ==================== 离线生成部署预处理对象 ====================
def generate_deployment_artifacts_offline():
    """复现训练阶段的特征编码、排除泄漏特征、缺失值填补、交互特征生成、相关性过滤（若启用）"""
    global nominal_encoders, ordinal_encoders, col_means, kept_feature_indices, raw_feature_names
    deploy_artifacts_path = os.path.join(OUTPUT_BASE, "deployment_artifacts.pkl")

    if os.path.exists(deploy_artifacts_path):
        logger.info("检测到已存在的部署预处理对象，直接加载")
        with open(deploy_artifacts_path, "rb") as f:
            artifacts = pickle.load(f)
        nominal_encoders = artifacts['nominal_encoders']
        ordinal_encoders = artifacts['ordinal_encoders']
        col_means = artifacts['col_means']
        kept_feature_indices = artifacts['kept_feature_indices']
        raw_feature_names = artifacts['raw_feature_names']
        logger.info(f"部署预处理对象加载成功，原始特征列（排除泄漏后）: {raw_feature_names}")
        logger.info(f"部署时将排除以下特征: {FEATURES_TO_EXCLUDE}")
        return True

    logger.info("=" * 70)
    logger.info("首次运行：开始离线生成部署预处理对象（复现模块1逻辑）")
    logger.info("=" * 70)

    try:
        df = pd.read_csv(CSV_PATH, encoding='utf-8')
        if df.shape[1] == 1:
            logger.warning("检测到编码问题，尝试使用GBK编码...")
            df = pd.read_csv(CSV_PATH, encoding='GBK')

        # 仅保留VAR_TYPES中定义的列 + 结局变量
        valid_columns = [col for col in df.columns if col in VAR_TYPES or col == 'MULTI_HIT']
        df = df[valid_columns]

        # 排除泄漏特征
        if FEATURES_TO_EXCLUDE:
            existing_exclude = [f for f in FEATURES_TO_EXCLUDE if f in df.columns]
            if existing_exclude:
                df = df.drop(columns=existing_exclude)
                logger.info(f"已从预处理中排除泄漏特征: {existing_exclude}")

        # 处理二分类结局变量（用于拟合编码器）
        if 'MULTI_HIT' in BINARY_MAPPING and 'MULTI_HIT' in df.columns:
            mapping = BINARY_MAPPING['MULTI_HIT']
            df['MULTI_HIT'] = df['MULTI_HIT'].astype(str).str.strip().str.upper().map(mapping)

        X_raw = df.drop(columns=['MULTI_HIT']) if 'MULTI_HIT' in df.columns else df
        raw_feature_names = X_raw.columns.tolist()
        logger.info(f"预处理使用的原始特征顺序（排除泄漏后）: {raw_feature_names}")

        nominal_encoders = {}
        ordinal_encoders = {}
        encoded_parts = []
        encoded_feature_names = []

        for col in X_raw.columns:
            vt = VAR_TYPES.get(col, 'nominal')
            data = X_raw[col]

            if vt in ['numeric', 'binary']:
                encoded_parts.append(data.astype(float).values.reshape(-1, 1))
                encoded_feature_names.append(col)

            elif vt == 'ordinal':
                if col in ORDINAL_MAPPINGS:
                    mapping = ORDINAL_MAPPINGS[col]
                    # 注意：T_MAX_TYPE的0值会被正确映射为0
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
                ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
                encoded = ohe.fit_transform(data.values.reshape(-1, 1))
                cats = ohe.categories_[0]
                new_names = [f"{col}_{cat}" for cat in cats]
                encoded_parts.append(encoded)
                encoded_feature_names.extend(new_names)
                nominal_encoders[col] = ohe

        X_encoded = np.hstack(encoded_parts)
        logger.info(f"编码后特征矩阵形状: {X_encoded.shape}")

        # 可选生成交互特征
        if GENERATE_INTERACTION_FEATURES:
            df_encoded = pd.DataFrame(X_encoded, columns=encoded_feature_names)
            df_encoded, new_names = generate_interaction_features(df_encoded, INTERACTION_PAIRS)
            X_encoded = df_encoded.values
            encoded_feature_names = df_encoded.columns.tolist()
            logger.info(f"已生成交互特征: {new_names}")

        col_means = np.nanmean(X_encoded, axis=0)
        if np.any(np.isnan(X_encoded)):
            inds = np.where(np.isnan(X_encoded))
            X_encoded[inds] = np.take(col_means, inds[1])
            logger.info("缺失值已用训练集列均值填补")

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
            logger.info("未启用相关性过滤，保留所有特征")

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
    global best_model, best_model_name, scaler, feature_names, X_train_bg, optimal_threshold
    logger.info("=" * 70)
    logger.info("开始加载模型和预处理对象...")
    logger.info(f"部署时将排除以下泄漏特征: {FEATURES_TO_EXCLUDE}")

    try:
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

        model_path = os.path.join(OUTPUT_BASE, "models", f"{best_model_name}.joblib")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"最优模型文件不存在: {model_path}")

        best_model = joblib.load(model_path)
        logger.info(f"最优模型 {best_model_name} 加载成功")

        scaler_path = os.path.join(OUTPUT_BASE, "scaler.joblib")
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"标准化器文件不存在: {scaler_path}")
        scaler = joblib.load(scaler_path)
        logger.info("标准化器加载成功")

        feature_names_path = os.path.join(OUTPUT_BASE, "feature_names.pkl")
        if not os.path.exists(feature_names_path):
            raise FileNotFoundError(f"特征名文件不存在: {feature_names_path}")
        with open(feature_names_path, "rb") as f:
            feature_names = pickle.load(f)
        logger.info(f"最终特征名列表加载成功，共 {len(feature_names)} 个特征")

        X_train_path = os.path.join(OUTPUT_BASE, "X_train.joblib")
        if not os.path.exists(X_train_path):
            raise FileNotFoundError(f"训练集文件不存在: {X_train_path}")
        X_train = joblib.load(X_train_path)
        X_train_bg = shap.sample(X_train, 100, random_state=RANDOM_STATE) if X_train.shape[0] > 100 else X_train
        logger.info(f"SHAP背景数据集加载成功，共 {X_train_bg.shape[0]} 个样本")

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
    预处理原始数据，复现训练阶段的编码、填补、交互特征生成、过滤、标准化逻辑。
    自动排除 FEATURES_TO_EXCLUDE 中的特征。
    """
    if isinstance(raw_data, dict):
        df = pd.DataFrame([raw_data])
    else:
        df = raw_data.copy()

    logger.info(f"开始预处理数据，样本数: {df.shape[0]}")

    # 排除泄漏特征
    if FEATURES_TO_EXCLUDE:
        exclude_present = [f for f in FEATURES_TO_EXCLUDE if f in df.columns]
        if exclude_present:
            df = df.drop(columns=exclude_present)
            logger.info(f"已从输入数据中排除泄漏特征: {exclude_present}")

    missing_cols = [col for col in raw_feature_names if col not in df.columns]
    if missing_cols:
        raise ValueError(f"输入数据缺少以下必需特征: {missing_cols}")

    encoded_parts = []
    encoded_feature_names = []

    for col in raw_feature_names:
        vt = VAR_TYPES.get(col, 'nominal')
        data = df[col]

        if vt in ['numeric', 'binary']:
            encoded_parts.append(data.astype(float).values.reshape(-1, 1))
            encoded_feature_names.append(col)

        elif vt == 'ordinal':
            if col in ORDINAL_MAPPINGS:
                mapping = ORDINAL_MAPPINGS[col]
                # 注意：T_MAX_TYPE的0值会被正确映射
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

    # 生成交互特征（如果启用）
    if GENERATE_INTERACTION_FEATURES:
        df_encoded = pd.DataFrame(X_encoded, columns=encoded_feature_names)
        df_encoded, _ = generate_interaction_features(df_encoded, INTERACTION_PAIRS)
        X_encoded = df_encoded.values
        encoded_feature_names = df_encoded.columns.tolist()

    # 缺失值填补
    if np.any(np.isnan(X_encoded)):
        inds = np.where(np.isnan(X_encoded))
        X_encoded[inds] = np.take(col_means, inds[1])
        logger.info("缺失值已用训练集列均值填补")

    # 相关性过滤
    X_encoded_filtered = X_encoded[:, kept_feature_indices]
    X_final = pd.DataFrame(X_encoded_filtered, columns=feature_names)

    # 标准化
    X_scaled = scaler.transform(X_final)
    X_scaled_df = pd.DataFrame(X_scaled, columns=feature_names)

    logger.info("数据预处理完成")
    return X_scaled_df


# ==================== 生成SHAP解释图 ====================
def generate_shap_explanations(X_sample):
    """生成SHAP瀑布图和力导向图（静态PNG），标注特征来源"""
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
            if isinstance(shap_values, list) and len(shap_values) == 2:
                shap_values = shap_values[1]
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

        if shap_values.ndim == 2 and shap_values.shape[0] == 1:
            shap_values = shap_values[0]
        elif shap_values.ndim > 1:
            shap_values = shap_values.flatten()

        if X_sample.shape[0] != 1:
            raise ValueError(f"X_sample 应为单样本，实际形状 {X_sample.shape}")

        # 为特征名添加来源标注（用于展示）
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

        # 力导向图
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
    form_config = {
        'VAR_TYPES': VAR_TYPES,
        'ORDINAL_MAPPINGS': ORDINAL_MAPPINGS,
        'BINARY_MAPPING': BINARY_MAPPING,
        'raw_feature_names': raw_feature_names,
        'best_model_name': best_model_name,
        'optimal_threshold': optimal_threshold,
        'excluded_features': FEATURES_TO_EXCLUDE,
        'core_analysis_enabled': DO_CORE_VARIABLES_ANALYSIS
    }
    return render_template('index.html', config=form_config)


@app.route('/api/predict_single', methods=['POST'])
def predict_single():
    """单例预测接口"""
    try:
        raw_data = request.get_json()
        logger.info(f"收到单例预测请求")

        X_scaled = preprocess_raw_data(raw_data)
        logger.info(f"预处理后特征矩阵（前5列）: {X_scaled.iloc[0, :5]}")

        if hasattr(best_model, 'predict_proba'):
            prob = best_model.predict_proba(X_scaled)[0, 1]
        else:
            prob = best_model.predict(X_scaled)[0]

        risk_level = "高风险" if prob >= optimal_threshold else "低风险"
        risk_color = "#dc3545" if prob >= optimal_threshold else "#28a745"

        logger.info(f"预测完成，风险概率: {prob:.4f}, 风险等级: {risk_level}")

        shap_explanations = generate_shap_explanations(X_scaled)
        if shap_explanations is None:
            shap_explanations = {'waterfall_base64': None, 'force_html': None}

        return jsonify({
            'success': True,
            'probability': round(float(prob) * 100, 2),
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
    """下载批量预测模板（基于排除泄漏特征后的原始特征列表）"""
    try:
        template_df = pd.DataFrame(columns=raw_feature_names)
        buffer = BytesIO()
        template_df.to_csv(buffer, index=False, encoding='utf-8-sig')
        buffer.seek(0)
        return send_file(
            buffer,
            mimetype='text/csv',
            as_attachment=True,
            download_name='钓鱼邮件中招风险预测模板.csv'
        )
    except Exception as e:
        logger.error(f"下载模板失败: {e}", exc_info=True)
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/predict_batch', methods=['POST'])
def predict_batch():
    """批量预测接口"""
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
        df_result['多次中招风险概率(%)'] = np.round(probs * 100, 2)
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
    """获取模型信息接口"""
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


# ==================== 核心变量分析结果API（新增） ====================
@app.route('/api/core_variables/summary')
def core_variables_summary():
    """
    返回核心变量分析（模块08）的结果摘要JSON。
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

        chi2_path = os.path.join(core_dir, "chi2_summary.csv")
        if os.path.exists(chi2_path):
            chi2_df = pd.read_csv(chi2_path)
            chi2_df = chi2_df.replace({np.nan: None})
            summary['chi2_summary'] = chi2_df.to_dict(orient='records')

        cond_t_max_path = os.path.join(core_dir, "cond_prob_T_MAX_TYPE.csv")
        if os.path.exists(cond_t_max_path):
            cond_df = pd.read_csv(cond_t_max_path)
            cond_df = cond_df.replace({np.nan: None})
            summary['cond_prob_T_MAX_TYPE'] = cond_df.to_dict(orient='records')

        cond_s_max_path = os.path.join(core_dir, "cond_prob_S_MAX_TYPE.csv")
        if os.path.exists(cond_s_max_path):
            cond_df = pd.read_csv(cond_s_max_path)
            cond_df = cond_df.replace({np.nan: None})
            summary['cond_prob_S_MAX_TYPE'] = cond_df.to_dict(orient='records')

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
    logger.info("模块10：模型部署Web服务（扩展版 V2.0）开始运行")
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
        f.write(f"已排除泄漏特征: {FEATURES_TO_EXCLUDE}\n")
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