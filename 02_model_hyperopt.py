#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模块2：超参数优化（增强版）
功能：
    1. 读取预处理后的训练数据（X_train, y_train, feature_names）
    2. 定义12种基础模型（同 config.get_models()）
    3. 对每个模型进行随机搜索 + 5折交叉验证（优化AUC）
    4. 新增：记录每一折的AUC值，输出均值和标准差，便于发现过拟合/泄漏
    5. 保存每个模型的最佳模型（joblib）、交叉验证AUC均值和标准差、Brier分数
    6. 输出初始结果字典（base_results.pkl）用于后续模块

输出文件：
    - models/ 目录：每个模型的最佳模型文件（joblib）
    - cv_scores.pkl : 交叉验证AUC均值（dict）
    - cv_scores_std.pkl : 交叉验证AUC标准差（dict）【新增】
    - cv_brier_scores.pkl : 交叉验证Brier分数均值（dict）
    - cv_brier_std.pkl : 交叉验证Brier分数标准差（dict）【新增】
    - base_results.pkl : 初始结果字典（仅包含模型名称和对象，未评估测试集）
    - cv_fold_details.csv : 每个模型每折的AUC详细记录【新增】
"""

import os
import sys
import time
import logging
import numpy as np
import pandas as pd
import joblib
import pickle
from sklearn.model_selection import StratifiedKFold, cross_val_score, RandomizedSearchCV
from sklearn.base import BaseEstimator, clone
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score

# 导入配置和工具函数
try:
    from config import (
        OUTPUT_BASE, RANDOM_STATE, DO_HYPEROPT, N_JOBS,
        get_models, setup_environment
    )
    from utils import setup_plotting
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
        logging.FileHandler(os.path.join(LOG_DIR, "02_model_hyperopt.log"), encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# ==================== 超参数搜索函数 ====================
def hyperopt_model(model, X_train, y_train):
    """
    对单个模型进行随机搜索超参数优化（5折交叉验证，优化AUC）。
    返回优化后的最佳模型、最佳交叉验证AUC均值、AUC标准差、每折AUC列表。
    """
    if not DO_HYPEROPT:
        # 不进行超参数搜索，直接计算交叉验证AUC
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        fold_aucs = []
        try:
            # 手动计算每折AUC
            for train_idx, val_idx in cv.split(X_train, y_train):
                X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
                y_tr, y_val = y_train[train_idx], y_train[val_idx]
                model_clone = clone(model)
                model_clone.fit(X_tr, y_tr)
                proba = model_clone.predict_proba(X_val)[:, 1]
                auc = roc_auc_score(y_val, proba)
                fold_aucs.append(auc)
            cv_auc = np.mean(fold_aucs)
            cv_std = np.std(fold_aucs)
        except Exception as e:
            logger.warning(f"交叉验证计算失败: {e}，将 AUC 设为 0.5，标准差0")
            cv_auc = 0.5
            cv_std = 0.0
            fold_aucs = [0.5]*5
        return model, cv_auc, cv_std, fold_aucs

    model_name = type(model).__name__
    logger.info(f"  对 {model_name} 进行超参数搜索...")

    # 强制单线程的模型列表
    if isinstance(model, (XGBClassifier, LGBMClassifier, KNeighborsClassifier)):
        if isinstance(model, XGBClassifier):
            model.set_params(n_jobs=1)
        elif isinstance(model, LGBMClassifier):
            model.set_params(n_jobs=1, num_threads=1)
        n_jobs = 1
    else:
        n_jobs = N_JOBS

    # 定义超参数搜索空间
    param_distributions = {}

    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, ExtraTreesClassifier, GradientBoostingClassifier
    from sklearn.svm import SVC
    from sklearn.neural_network import MLPClassifier
    from sklearn.naive_bayes import GaussianNB

    if isinstance(model, LogisticRegression):
        param_distributions = {
            'C': np.logspace(-3, 3, 10),
            'penalty': ['l2'],
            'solver': ['lbfgs', 'liblinear', 'saga'],
            'max_iter': [1000, 2000, 3000]
        }
    elif isinstance(model, DecisionTreeClassifier):
        param_distributions = {
            'max_depth': [3, 5, 7, 10, 15, None],
            'min_samples_split': [2, 5, 10, 20],
            'min_samples_leaf': [1, 2, 4, 8],
            'criterion': ['gini', 'entropy'],
            'max_features': [None, 'sqrt', 'log2']
        }
    elif isinstance(model, RandomForestClassifier):
        param_distributions = {
            'n_estimators': [50, 100, 200, 300],
            'max_depth': [5, 10, 15, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'bootstrap': [True, False],
            'criterion': ['gini', 'entropy'],
            'max_features': ['sqrt', 'log2', None]
        }
    elif isinstance(model, SVC):
        param_distributions = {
            'C': [0.1, 1],
            'gamma': ['scale'],
            'kernel': ['rbf'],
            'probability': [True]
        }
    elif isinstance(model, MLPClassifier):
        param_distributions = {
            'hidden_layer_sizes': [(50,), (100,)],
            'activation': ['relu'],
            'alpha': [1e-4, 1e-2],
            'learning_rate': ['adaptive'],
            'max_iter': [2000],
            'batch_size': ['auto']
        }
    elif isinstance(model, XGBClassifier):
        param_distributions = {
            'n_estimators': [50, 100, 150],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.05, 0.1, 0.2],
            'subsample': [0.8, 1.0],
            'colsample_bytree': [0.8, 1.0],
            'gamma': [0, 0.1],
            'reg_alpha': [0, 0.1],
            'reg_lambda': [1, 2],
            'verbosity': [0]
        }
    elif isinstance(model, LGBMClassifier):
        param_distributions = {
            'n_estimators': [50, 100, 150],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.05, 0.1, 0.2],
            'num_leaves': [31, 63, 127],
            'subsample': [0.8, 1.0],
            'colsample_bytree': [0.8, 1.0],
            'reg_alpha': [0, 0.1],
            'reg_lambda': [0, 0.1],
            'verbose': [-1]
        }
    elif isinstance(model, GaussianNB):
        param_distributions = {
            'var_smoothing': np.logspace(-12, -4, 9)
        }
    elif isinstance(model, KNeighborsClassifier):
        param_distributions = {
            'n_neighbors': [3, 5, 7, 9],
            'weights': ['uniform', 'distance'],
            'p': [1, 2]
        }
    elif isinstance(model, GradientBoostingClassifier):
        param_distributions = {
            'n_estimators': [50, 100, 150],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.05, 0.1],
            'subsample': [0.8, 1.0],
            'min_samples_split': [2, 5],
        }
    elif isinstance(model, AdaBoostClassifier):
        param_distributions = {
            'n_estimators': [50, 100, 150],
            'learning_rate': [0.5, 1.0, 1.5],
        }
    elif isinstance(model, ExtraTreesClassifier):
        param_distributions = {
            'n_estimators': [50, 100, 200],
            'max_depth': [5, 10, None],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2],
            'bootstrap': [True, False]
        }

    if param_distributions:
        try:
            random_search = RandomizedSearchCV(
                model,
                param_distributions=param_distributions,
                n_iter=20,
                cv=5,
                scoring='roc_auc',
                n_jobs=n_jobs,
                random_state=RANDOM_STATE,
                verbose=0,
                return_train_score=False
            )
            random_search.fit(X_train, y_train)
            logger.info(f"    最佳参数: {random_search.best_params_}")
            best_score = random_search.best_score_
            if np.isnan(best_score):
                logger.warning("交叉验证 AUC 为 nan，使用默认模型并重新计算交叉验证 AUC。")
                raise ValueError("best_score is nan")
            # 获取每折AUC详情
            cv_results = random_search.cv_results_
            best_idx = random_search.best_index_
            fold_scores = [cv_results[f'split{i}_test_score'][best_idx] for i in range(5)]
            cv_std = np.std(fold_scores)
            logger.info(f"    最佳交叉验证 AUC: {best_score:.4f} (std={cv_std:.4f})")
            logger.info(f"    各折AUC: {[round(x,4) for x in fold_scores]}")
            return random_search.best_estimator_, best_score, cv_std, fold_scores
        except Exception as e:
            logger.warning(f"超参数搜索出错：{e}，使用默认模型并计算交叉验证 AUC。")
            # 回退：使用原始模型（未超参优化）重新计算交叉验证 AUC
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
            fold_aucs = []
            try:
                for train_idx, val_idx in cv.split(X_train, y_train):
                    X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
                    y_tr, y_val = y_train[train_idx], y_train[val_idx]
                    model_clone = clone(model)
                    model_clone.fit(X_tr, y_tr)
                    proba = model_clone.predict_proba(X_val)[:, 1]
                    auc = roc_auc_score(y_val, proba)
                    fold_aucs.append(auc)
                cv_auc = np.mean(fold_aucs)
                cv_std = np.std(fold_aucs)
            except Exception as e2:
                logger.warning(f"交叉验证计算失败：{e2}，将 AUC 设为 0.5")
                cv_auc = 0.5
                cv_std = 0.0
                fold_aucs = [0.5]*5
            # 确保模型已拟合（若未拟合则拟合）
            try:
                model.fit(X_train, y_train)
            except Exception as e3:
                logger.warning(f"模型拟合失败：{e3}，返回未拟合模型")
            return model, cv_auc, cv_std, fold_aucs
    else:
        logger.info(f"未定义 {model_name} 的超参数搜索空间，使用原模型。")
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        fold_aucs = []
        try:
            for train_idx, val_idx in cv.split(X_train, y_train):
                X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
                y_tr, y_val = y_train[train_idx], y_train[val_idx]
                model_clone = clone(model)
                model_clone.fit(X_tr, y_tr)
                proba = model_clone.predict_proba(X_val)[:, 1]
                auc = roc_auc_score(y_val, proba)
                fold_aucs.append(auc)
            cv_auc = np.mean(fold_aucs)
            cv_std = np.std(fold_aucs)
        except Exception as e:
            logger.warning(f"交叉验证计算失败：{e}，将 AUC 设为 0.5")
            cv_auc = 0.5
            cv_std = 0.0
            fold_aucs = [0.5]*5
        return model, cv_auc, cv_std, fold_aucs

# ==================== 交叉验证Brier分数计算 ====================
def cross_val_brier(model, X_train, y_train):
    """计算交叉验证Brier分数均值和标准差"""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    briers = []
    try:
        for train_idx, val_idx in cv.split(X_train, y_train):
            X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_tr, y_val = y_train[train_idx], y_train[val_idx]
            model_clone = clone(model)
            model_clone.fit(X_tr, y_tr)
            proba = model_clone.predict_proba(X_val)[:, 1]
            brier = brier_score_loss(y_val, proba)
            briers.append(brier)
        return np.mean(briers), np.std(briers)
    except Exception as e:
        logger.warning(f"交叉验证Brier计算失败: {e}，返回0.5,0")
        return 0.5, 0.0

# ==================== 主函数 ====================
def main():
    start_time = time.time()
    logger.info("=" * 60)
    logger.info("模块2：超参数优化 开始运行")
    logger.info("=" * 60)

    # 设置环境变量（CPU亲和性、线程数限制）
    setup_environment()

    # 创建输出目录
    model_save_dir = os.path.join(OUTPUT_BASE, "models")
    os.makedirs(model_save_dir, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    # 读取预处理结果
    logger.info("加载预处理数据...")
    X_train = joblib.load(os.path.join(OUTPUT_BASE, "X_train.joblib"))
    y_train = pickle.load(open(os.path.join(OUTPUT_BASE, "y_train.pkl"), "rb"))
    feature_names = pickle.load(open(os.path.join(OUTPUT_BASE, "feature_names.pkl"), "rb"))

    logger.info(f"训练集大小: {X_train.shape[0]} 样本, {X_train.shape[1]} 特征")
    logger.info(f"训练集阳性率（多次中招）: {y_train.mean():.3f}")

    # 获取模型字典
    models = get_models()
    logger.info(f"待优化模型: {list(models.keys())}")

    # 存储结果
    cv_scores = {}          # 交叉验证AUC均值
    cv_scores_std = {}      # 交叉验证AUC标准差
    cv_fold_details = []    # 每折AUC详细记录
    cv_brier_scores = {}    # 交叉验证Brier均值
    cv_brier_std = {}       # 交叉验证Brier标准差
    base_results = {}       # 初始结果字典（仅包含模型对象）

    # 对每个模型进行超参数优化
    for name, clf in models.items():
        if clf is None:
            logger.info(f"跳过模型 {name}（未实现）")
            continue

        logger.info(f"处理模型: {name}")
        # 超参数优化
        best_clf, cv_auc, cv_std, fold_aucs = hyperopt_model(clf, X_train, y_train)
        cv_scores[name] = cv_auc
        cv_scores_std[name] = cv_std

        # 记录每折详情
        for fold_idx, auc_val in enumerate(fold_aucs):
            cv_fold_details.append({
                'Model': name,
                'Fold': fold_idx + 1,
                'AUC': auc_val
            })

        # 拟合模型（如果尚未拟合，确保在保存前拟合）
        try:
            if not hasattr(best_clf, "classes_"):
                best_clf.fit(X_train, y_train)
        except Exception as e:
            logger.warning(f"模型 {name} 拟合失败: {e}")

        # 保存最佳模型
        model_path = os.path.join(model_save_dir, f"{name}.joblib")
        joblib.dump(best_clf, model_path)
        logger.info(f"  模型已保存至: {model_path}")

        # 计算交叉验证Brier分数
        brier_mean, brier_std = cross_val_brier(best_clf, X_train, y_train)
        cv_brier_scores[name] = brier_mean
        cv_brier_std[name] = brier_std

        # 存储到 base_results
        base_results[name] = {
            'model': best_clf,
            'cv_auc': cv_auc,
            'cv_auc_std': cv_std,
            'cv_brier': brier_mean,
            'cv_brier_std': brier_std
        }

        logger.info(f"  {name} - CV AUC: {cv_auc:.4f} (std={cv_std:.4f}), CV Brier: {brier_mean:.4f} (std={brier_std:.4f})")

    # 保存 cv_scores, cv_scores_std, cv_brier_scores, cv_brier_std, base_results
    with open(os.path.join(OUTPUT_BASE, "cv_scores.pkl"), "wb") as f:
        pickle.dump(cv_scores, f)
    with open(os.path.join(OUTPUT_BASE, "cv_scores_std.pkl"), "wb") as f:
        pickle.dump(cv_scores_std, f)
    with open(os.path.join(OUTPUT_BASE, "cv_brier_scores.pkl"), "wb") as f:
        pickle.dump(cv_brier_scores, f)
    with open(os.path.join(OUTPUT_BASE, "cv_brier_std.pkl"), "wb") as f:
        pickle.dump(cv_brier_std, f)
    with open(os.path.join(OUTPUT_BASE, "base_results.pkl"), "wb") as f:
        pickle.dump(base_results, f)

    # 保存每折AUC详情CSV
    fold_df = pd.DataFrame(cv_fold_details)
    fold_df_path = os.path.join(OUTPUT_BASE, "cv_fold_details.csv")
    fold_df.to_csv(fold_df_path, index=False)
    logger.info(f"交叉验证每折AUC详情已保存至: {fold_df_path}")

    logger.info("超参数优化完成，结果已保存。")

    # 可选：保存一个模型列表文件
    model_names = list(models.keys())
    with open(os.path.join(OUTPUT_BASE, "model_names.pkl"), "wb") as f:
        pickle.dump(model_names, f)

    # 保存模型性能汇总表
    model_performance = pd.DataFrame({
        'Model': list(cv_scores.keys()),
        'CV_AUC_mean': list(cv_scores.values()),
        'CV_AUC_std': list(cv_scores_std.values()),
        'CV_Brier_mean': list(cv_brier_scores.values()),
        'CV_Brier_std': list(cv_brier_std.values())
    })
    model_performance = model_performance.sort_values('CV_AUC_mean', ascending=False)
    model_performance.to_csv(os.path.join(OUTPUT_BASE, "model_cv_performance.csv"), index=False)

    logger.info(f"模型交叉验证性能汇总表已保存: {OUTPUT_BASE}/model_cv_performance.csv")
    logger.info(f"最佳交叉验证AUC模型: {model_performance.iloc[0]['Model']} (AUC={model_performance.iloc[0]['CV_AUC_mean']:.4f} ± {model_performance.iloc[0]['CV_AUC_std']:.4f})")

    # 输出警告：如果存在AUC标准差极小的模型（可能泄漏）
    for _, row in model_performance.iterrows():
        if row['CV_AUC_mean'] > 0.99 and row['CV_AUC_std'] < 0.01:
            logger.warning(f"⚠️ 模型 {row['Model']} 交叉验证AUC过高且标准差过小 ({row['CV_AUC_mean']:.4f}±{row['CV_AUC_std']:.4f})，可能存在数据泄漏或特征高度相关结局。请检查特征是否包含泄漏变量。")

    # 结束计时
    end_time = time.time()
    elapsed = end_time - start_time
    logger.info(f"模块2运行结束，耗时 {elapsed:.2f} 秒 ({elapsed/60:.2f} 分钟)")
    logger.info("=" * 60)

if __name__ == "__main__":
    main()