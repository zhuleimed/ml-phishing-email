#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模块3：模型测试与全面评估（扩展版 V2.0）
================================================================================
功能概述：
    1. 加载测试集数据（X_test, y_test）和特征名列表。
    2. 加载模块2训练完成的所有基础模型（从 models/ 目录）。
    3. 在测试集上对每个模型进行预测，计算以下评估指标：
        - 准确率 (Accuracy)、精确率 (Precision)、召回率 (Recall)、F1分数
        - ROC曲线下面积 (AUC)、平均精确率 (AP)
        - Brier分数、对数损失 (LogLoss)
        - Cohen's Kappa系数、Matthews相关系数 (MCC)
    4. 结合模块2输出的交叉验证分数，计算综合指标 ABscore。
    5. 计算决策曲线 (DCA)、临床影响曲线 (CIC)、校准曲线、PR曲线数据。
    6. 生成并保存以下可视化结果：
        - 单模型曲线图（DCA、CIC、ROC、校准曲线、PR曲线）
        - 多模型组合叠加图（各类曲线对比）
        - 每个模型的九宫格综合评估图
        - 预测概率分布图
        - ABscore气泡图（若ABscore有效）
    7. 保存详细分类报告、指标表（base_metrics.csv）、结果字典（results.pkl）。
    8. 对 AUC > 0.99 的模型输出数据泄漏警告。

输出文件（均保存在 OUTPUT_BASE 目录下）：
    - base_metrics.csv                        : 各基础模型的评估指标表（含ABscore）
    - results.pkl                             : 包含每个模型详细预测结果和曲线数据的字典
    - single_models/                          : 每个模型的单模型曲线图（含数据CSV和解读文本）
    - combined_metrics/                       : 多模型组合叠加图及ABscore气泡图
    - nine_grids/                             : 每个模型的九宫格综合评估图
    - classification_reports/                 : 每个模型的分类报告（CSV和TXT）
    - probability_distributions/              : 每个模型的预测概率分布图
    - model_ranking.txt                       : 基于ABscore或AUC的模型性能排名

依赖模块：
    - config : 全局配置（随机种子、特征排除列表等）
    - utils  : 公共工具函数（指标计算、曲线计算、绘图保存等）
================================================================================
"""

import os
import sys
import time
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import pickle
from sklearn.metrics import (
    roc_curve, auc, confusion_matrix, precision_recall_curve,
    classification_report, accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, brier_score_loss, log_loss,
    cohen_kappa_score, matthews_corrcoef, average_precision_score
)
from sklearn.calibration import calibration_curve

import seaborn as sns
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
        OUTPUT_BASE, RANDOM_STATE, get_models, setup_environment,
        FEATURES_TO_EXCLUDE
    )
    from utils import (
        setup_plotting,
        calculate_metrics,
        calculate_dca,
        calculate_cic,
        plot_single_model_curves,
        plot_combined_curves,
        plot_model_nine_grid,
        save_plot_data_text,
        save_dataframe_with_info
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
        logging.FileHandler(os.path.join(LOG_DIR, "03_model_evaluation.log"), encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


# ==================== ABscore计算函数 ====================
def calculate_abscore(cv_auc, test_auc, cv_brier, test_brier):
    """
    计算综合指标 ABscore，平衡区分能力与校准能力。

    公式：
        ABscore = 0.5 * (平均AUC) + 0.5 * (1 - 平均Brier)
        其中 平均AUC = (cv_auc + test_auc) / 2
             平均Brier = (cv_brier + test_brier) / 2

    参数：
        cv_auc : float, 交叉验证AUC均值
        test_auc : float, 测试集AUC
        cv_brier : float, 交叉验证Brier分数均值
        test_brier : float, 测试集Brier分数

    返回：
        abscore : float, ABscore值（0~1，越高越好）
    """
    mean_auc = (cv_auc + test_auc) / 2
    mean_brier = (cv_brier + test_brier) / 2
    abscore = 0.5 * mean_auc + 0.5 * (1 - mean_brier)
    return abscore


# ==================== 主函数 ====================
def main():
    start_time = time.time()
    logger.info("=" * 70)
    logger.info("模块3：模型测试与全面评估（扩展版 V2.0）开始运行")
    logger.info("=" * 70)

    # 设置环境变量和绘图风格
    setup_environment()
    setup_plotting()

    # 创建输出目录
    single_models_dir = os.path.join(OUTPUT_BASE, "single_models")
    combined_dir = os.path.join(OUTPUT_BASE, "combined_metrics")
    nine_grids_dir = os.path.join(OUTPUT_BASE, "nine_grids")
    classification_reports_dir = os.path.join(OUTPUT_BASE, "classification_reports")
    prob_dist_dir = os.path.join(OUTPUT_BASE, "probability_distributions")
    os.makedirs(single_models_dir, exist_ok=True)
    os.makedirs(combined_dir, exist_ok=True)
    os.makedirs(nine_grids_dir, exist_ok=True)
    os.makedirs(classification_reports_dir, exist_ok=True)
    os.makedirs(prob_dist_dir, exist_ok=True)

    # 为每个模型创建子目录（用于单模型曲线）
    models = get_models()
    for name in models.keys():
        os.makedirs(os.path.join(single_models_dir, name), exist_ok=True)
    os.makedirs(os.path.join(single_models_dir, "Ensemble"), exist_ok=True)  # 为集成模型预留

    # 加载测试数据
    logger.info("加载测试数据...")
    X_test = joblib.load(os.path.join(OUTPUT_BASE, "X_test.joblib"))
    y_test = pickle.load(open(os.path.join(OUTPUT_BASE, "y_test.pkl"), "rb"))
    feature_names = pickle.load(open(os.path.join(OUTPUT_BASE, "feature_names.pkl"), "rb"))
    logger.info(f"测试集大小: {X_test.shape[0]} 样本, {X_test.shape[1]} 特征")
    logger.info(f"测试集阳性率（多次中招）: {y_test.mean():.3f}")

    # 加载交叉验证分数（用于计算ABscore）
    cv_scores_path = os.path.join(OUTPUT_BASE, "cv_scores.pkl")
    cv_brier_scores_path = os.path.join(OUTPUT_BASE, "cv_brier_scores.pkl")
    if os.path.exists(cv_scores_path) and os.path.exists(cv_brier_scores_path):
        with open(cv_scores_path, "rb") as f:
            cv_scores = pickle.load(f)
        with open(cv_brier_scores_path, "rb") as f:
            cv_brier_scores = pickle.load(f)
        logger.info("已加载交叉验证AUC和Brier分数，将计算ABscore。")
    else:
        cv_scores = {}
        cv_brier_scores = {}
        logger.warning("未找到交叉验证分数文件，将跳过ABscore计算。")

    # 定义阈值范围（用于DCA和CIC）
    thresholds = np.linspace(0, 0.5, 51)

    # 加载模型并评估
    model_dir = os.path.join(OUTPUT_BASE, "models")
    results = {}
    metrics_list = []
    all_classification_reports = []

    for name in models.keys():
        model_path = os.path.join(model_dir, f"{name}.joblib")
        if not os.path.exists(model_path):
            logger.warning(f"模型文件不存在: {model_path}，跳过 {name}")
            continue

        logger.info(f"评估模型: {name}")
        model = joblib.load(model_path)

        # 预测
        proba = model.predict_proba(X_test)
        if proba.ndim == 2 and proba.shape[1] == 2:
            y_prob = proba[:, 1]   # 正类（多次中招）的概率
        else:
            y_prob = proba
        y_pred = model.predict(X_test)

        # 计算各项评估指标
        metrics = calculate_metrics(y_test, y_prob, y_pred)
        metrics['Model'] = name

        # 补充一些额外指标（部分已在calculate_metrics中计算，但确保完整性）
        metrics['Accuracy'] = accuracy_score(y_test, y_pred)
        metrics['Precision'] = precision_score(y_test, y_pred, zero_division=0)
        metrics['Recall'] = recall_score(y_test, y_pred, zero_division=0)
        metrics['F1'] = f1_score(y_test, y_pred, zero_division=0)
        metrics['AUC'] = roc_auc_score(y_test, y_prob)
        metrics['Brier'] = brier_score_loss(y_test, y_prob)
        metrics['LogLoss'] = log_loss(y_test, y_prob)
        metrics['Kappa'] = cohen_kappa_score(y_test, y_pred)
        metrics['MCC'] = matthews_corrcoef(y_test, y_pred)
        metrics['AP'] = average_precision_score(y_test, y_prob)

        # 计算ABscore（若交叉验证分数存在）
        if name in cv_scores and name in cv_brier_scores:
            cv_auc = cv_scores[name]
            test_auc = metrics['AUC']
            cv_brier = cv_brier_scores[name]
            test_brier = metrics['Brier']
            abscore = calculate_abscore(cv_auc, test_auc, cv_brier, test_brier)
            metrics['ABscore'] = abscore
            logger.info(f"  {name} - ABscore: {abscore:.4f} (CV AUC={cv_auc:.4f}, Test AUC={test_auc:.4f})")
        else:
            metrics['ABscore'] = np.nan
            logger.info(f"  {name} - 无交叉验证分数，ABscore设为NaN")

        # 保存分类报告
        class_report = classification_report(y_test, y_pred, target_names=['未中招', '多次中招'], output_dict=True)
        report_df = pd.DataFrame(class_report).transpose()
        report_csv = os.path.join(classification_reports_dir, f"{name}_classification_report.csv")
        report_df.to_csv(report_csv)
        # 同时保存文本格式
        report_text = classification_report(y_test, y_pred, target_names=['未中招', '多次中招'])
        report_txt = os.path.join(classification_reports_dir, f"{name}_classification_report.txt")
        with open(report_txt, 'w', encoding='utf-8') as f:
            f.write(f"模型: {name}\n")
            f.write("=" * 50 + "\n")
            f.write(report_text)
        logger.info(f"  分类报告已保存: {report_txt}")

        # 记录到列表用于汇总
        all_classification_reports.append({'Model': name, 'report_text': report_text})

        metrics_list.append(metrics)

        # 计算各类曲线数据
        dca = calculate_dca(y_test, y_prob, thresholds)
        cic = calculate_cic(y_prob, thresholds)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=10)
        precision, recall, _ = precision_recall_curve(y_test, y_prob)
        cm = confusion_matrix(y_test, y_pred)

        # 提取特征重要性（若模型支持）
        if hasattr(model, 'feature_importances_'):
            feature_importances = model.feature_importances_
        else:
            feature_importances = None

        # 存储结果到字典
        results[name] = {
            'y_true': y_test,
            'y_prob': y_prob,
            'y_pred': y_pred,
            'model': model,
            'dca': dca,
            'cic': cic,
            'roc': (fpr, tpr, roc_auc),
            'calibration': (prob_true, prob_pred),
            'pr': (precision, recall),
            'cm': cm,
            'feature_importances': feature_importances
        }

        logger.info(f"  {name} - AUC: {metrics['AUC']:.4f}, AP: {metrics['AP']:.4f}, Brier: {metrics['Brier']:.4f}")

        # 警告：AUC过高可能数据泄漏
        if metrics['AUC'] > 0.99:
            logger.warning(f"  ⚠️ 模型 {name} 测试集AUC = {metrics['AUC']:.4f} (>0.99)，可能存在数据泄漏。已排除特征: {FEATURES_TO_EXCLUDE}")

        # 绘制预测概率分布图
        fig_prob, ax_prob = plt.subplots(figsize=(8, 5))
        ax_prob.hist(y_prob[y_test == 0], bins=30, alpha=0.5, label='未中招', color='blue')
        ax_prob.hist(y_prob[y_test == 1], bins=30, alpha=0.5, label='多次中招', color='red')
        ax_prob.set_xlabel('预测概率')
        ax_prob.set_ylabel('频数')
        ax_prob.set_title(f'预测概率分布 - {name}')
        ax_prob.legend()
        prob_dist_path = os.path.join(prob_dist_dir, f"{name}_prob_dist.png")
        plt.savefig(prob_dist_path, dpi=150)
        plt.close()
        logger.info(f"  概率分布图已保存: {prob_dist_path}")

    # 保存指标表（包含ABscore）
    metrics_df = pd.DataFrame(metrics_list).set_index('Model')
    metrics_csv_path = os.path.join(OUTPUT_BASE, "base_metrics.csv")
    metrics_df.to_csv(metrics_csv_path)
    logger.info(f"基础模型指标已保存至: {metrics_csv_path}")

    # 保存结果字典
    results_path = os.path.join(OUTPUT_BASE, "results.pkl")
    with open(results_path, "wb") as f:
        pickle.dump(results, f)
    logger.info(f"评估结果字典已保存至: {results_path}")

    # 生成单模型曲线图
    logger.info("生成单模型曲线图...")
    for name, data in results.items():
        save_dir = os.path.join(single_models_dir, name)
        plot_single_model_curves(name, data, thresholds, metrics_df.loc[name], save_dir)
        logger.info(f"  {name} 单模型曲线图已生成")

    # 生成组合叠加图
    logger.info("生成组合叠加图...")
    plot_combined_curves(results, thresholds, combined_dir)
    logger.info("组合叠加图已生成")

    # 生成ABscore气泡图（仅当有ABscore值时）
    abscore_data = metrics_df[['AUC', 'ABscore']].dropna(subset=['ABscore'])
    if not abscore_data.empty:
        logger.info("生成ABscore气泡图...")
        fig_ab, ax_ab = plt.subplots(figsize=(10, 6))
        models_list = abscore_data.index.tolist()
        scores = abscore_data['ABscore'].values
        aucs = abscore_data['AUC'].values
        sizes = [auc * 500 for auc in aucs]  # 气泡大小映射AUC
        sc = ax_ab.scatter(range(len(models_list)), scores, s=sizes, c=scores, cmap='viridis', alpha=0.6)
        ax_ab.set_xticks(range(len(models_list)))
        ax_ab.set_xticklabels(models_list, rotation=45, ha='right')
        ax_ab.set_ylabel('ABscore')
        ax_ab.set_title('模型ABscore对比（气泡大小 = AUC）')
        plt.colorbar(sc, label='ABscore')
        plt.tight_layout()

        # 保存气泡图及其数据和描述
        ab_data = {'Model': models_list, 'ABscore': scores, 'AUC': aucs}
        desc_ab = "ABscore综合了AUC和Brier分数，值越高表示模型综合性能越好。气泡大小代表AUC。"
        save_plot_data_text(fig_ab, ab_data, desc_ab, combined_dir, 'abscore_bubble')
        logger.info("ABscore气泡图已生成")
    else:
        logger.warning("无有效ABscore值，跳过ABscore气泡图生成。")

    # 生成九宫格图
    logger.info("生成九宫格深度分析图...")
    for name, data in results.items():
        save_dir = nine_grids_dir
        plot_model_nine_grid(name, data, thresholds, feature_names, metrics_df.loc[name], save_dir)
        logger.info(f"  {name} 九宫格图已生成")

    # 生成模型性能排名表
    if 'ABscore' in metrics_df.columns and not metrics_df['ABscore'].isna().all():
        ranked_models = metrics_df.sort_values('ABscore', ascending=False)
    else:
        ranked_models = metrics_df.sort_values('AUC', ascending=False)

    rank_path = os.path.join(OUTPUT_BASE, "model_ranking.txt")
    with open(rank_path, 'w', encoding='utf-8') as f:
        f.write("钓鱼邮件中招风险预测模型性能排名（扩展版 V2.0）\n")
        f.write("=" * 70 + "\n")
        f.write(f"生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"测试集样本数: {len(y_test)}, 阳性率: {y_test.mean():.3f}\n")
        f.write(f"已排除的泄漏特征: {FEATURES_TO_EXCLUDE}\n")
        f.write(f"特征总数: {len(feature_names)}\n\n")

        if 'ABscore' in ranked_models.columns:
            f.write("基于ABscore排名（综合AUC和Brier分数）:\n")
            f.write("-" * 70 + "\n")
            for i, (model_name, row) in enumerate(ranked_models.iterrows(), 1):
                f.write(f"{i}. {model_name}: ABscore={row['ABscore']:.4f}, AUC={row['AUC']:.4f}, Brier={row['Brier']:.4f}\n")
        else:
            f.write("基于AUC排名:\n")
            f.write("-" * 70 + "\n")
            for i, (model_name, row) in enumerate(ranked_models.iterrows(), 1):
                f.write(f"{i}. {model_name}: AUC={row['AUC']:.4f}, AP={row['AP']:.4f}, Brier={row['Brier']:.4f}\n")

        f.write("\n" + "=" * 70 + "\n")
        f.write("注：ABscore = 0.5 * 平均AUC + 0.5 * (1 - 平均Brier)\n")
        f.write("平均AUC = (交叉验证AUC + 测试集AUC) / 2\n")
        f.write("平均Brier = (交叉验证Brier + 测试集Brier) / 2\n")
        f.write("\n警告：若AUC > 0.99，强烈建议检查是否仍有泄漏特征未被排除。\n")

    logger.info(f"模型性能排名已保存至: {rank_path}")

    # 保存所有分类报告到一个汇总文件
    combined_report_path = os.path.join(classification_reports_dir, "all_models_classification_reports.txt")
    with open(combined_report_path, 'w', encoding='utf-8') as f:
        f.write("所有模型分类报告汇总\n")
        f.write("=" * 70 + "\n")
        for item in all_classification_reports:
            f.write(f"\n模型: {item['Model']}\n")
            f.write("-" * 50 + "\n")
            f.write(item['report_text'])
            f.write("\n")
    logger.info(f"所有模型分类报告汇总已保存至: {combined_report_path}")

    # 结束计时
    end_time = time.time()
    elapsed = end_time - start_time
    logger.info(f"模块3运行结束，耗时 {elapsed:.2f} 秒 ({elapsed/60:.2f} 分钟)")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()