#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模块4：加权软投票集成模型构建（扩展版 V2.0）
================================================================================
功能概述：
    1. 读取模块3输出的基础模型测试集预测概率（results.pkl）和模块2输出的交叉验证
       AUC分数（cv_scores.pkl）。
    2. 基于各基础模型的交叉验证AUC计算归一化权重（AUC越高权重越大）。
    3. 构建加权软投票集成模型：对各基础模型的预测概率进行加权平均，得到集成概率。
    4. 以0.5为阈值生成集成模型的预测类别。
    5. 计算集成模型在测试集上的各项评估指标（AUC、Brier、AP、准确率、F1等）。
    6. 计算集成模型的DCA、CIC、校准曲线、PR曲线等临床评价曲线数据。
    7. 将集成模型的结果添加到results.pkl中，并更新最终指标表metrics_final.csv。
    8. 为集成模型生成单模型曲线图和九宫格综合评估图。
    9. 保存集成模型权重文件（ensemble_model_weights.pkl）。
    10. 生成集成模型与最佳基础模型的性能对比报告（ensemble_comparison.txt）。

输出文件（均保存在 OUTPUT_BASE 目录下）：
    - metrics_final.csv                   : 包含所有基础模型和集成模型的最终指标表
    - ensemble_model_weights.pkl          : 集成模型的各基础模型权重字典
    - ensemble_results.pkl                : 集成模型的详细结果字典（可选）
    - single_models/Ensemble/             : 集成模型的单模型曲线图、数据CSV和解读文本
    - nine_grids/Ensemble_9grid.png       : 集成模型的九宫格综合评估图
    - probability_distributions/Ensemble_prob_dist.png : 集成模型预测概率分布图
    - ensemble_comparison.txt             : 集成模型与最佳基础模型的对比报告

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
import pickle
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve, auc, confusion_matrix, precision_recall_curve,
    roc_auc_score, brier_score_loss, log_loss, cohen_kappa_score,
    matthews_corrcoef, average_precision_score, accuracy_score,
    precision_score, recall_score, f1_score
)
from sklearn.calibration import calibration_curve

# 设置绘图风格
plt.style.use('seaborn-v0_8-whitegrid')
# 设置中文字体
plt.rcParams['font.sans-serif'] = [
    'Noto Sans CJK SC', 'Noto Sans CJK TC', 'Noto Sans CJK JP',
    'Droid Sans Fallback', 'DejaVu Sans'
]
plt.rcParams['axes.unicode_minus'] = False

# 导入配置和工具函数
try:
    from config import (
        OUTPUT_BASE, RANDOM_STATE, setup_environment, FEATURES_TO_EXCLUDE
    )
    from utils import (
        setup_plotting,
        calculate_metrics,
        calculate_dca,
        calculate_cic,
        plot_single_model_curves,
        plot_model_nine_grid,
        save_plot_data_text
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
        logging.FileHandler(os.path.join(LOG_DIR, "04_ensemble_model.log"), encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


# ==================== 主函数 ====================
def main():
    start_time = time.time()
    logger.info("=" * 70)
    logger.info("模块4：加权软投票集成模型构建（扩展版 V2.0）开始运行")
    logger.info("=" * 70)

    # 设置环境变量和绘图风格
    setup_environment()
    setup_plotting()

    # 创建输出目录
    single_models_dir = os.path.join(OUTPUT_BASE, "single_models")
    nine_grids_dir = os.path.join(OUTPUT_BASE, "nine_grids")
    prob_dist_dir = os.path.join(OUTPUT_BASE, "probability_distributions")
    os.makedirs(os.path.join(single_models_dir, "Ensemble"), exist_ok=True)
    os.makedirs(nine_grids_dir, exist_ok=True)
    os.makedirs(prob_dist_dir, exist_ok=True)

    # 加载基础模型的结果和交叉验证分数
    logger.info("加载基础模型结果和交叉验证分数...")
    results_path = os.path.join(OUTPUT_BASE, "results.pkl")
    if not os.path.exists(results_path):
        raise FileNotFoundError(f"未找到 results.pkl，请先运行模块3。")
    with open(results_path, "rb") as f:
        results = pickle.load(f)

    cv_scores_path = os.path.join(OUTPUT_BASE, "cv_scores.pkl")
    if not os.path.exists(cv_scores_path):
        raise FileNotFoundError(f"未找到 cv_scores.pkl，请先运行模块2。")
    with open(cv_scores_path, "rb") as f:
        cv_scores = pickle.load(f)

    # 加载特征名和测试集标签（用于九宫格图和评估）
    feature_names_path = os.path.join(OUTPUT_BASE, "feature_names.pkl")
    with open(feature_names_path, "rb") as f:
        feature_names = pickle.load(f)

    y_test_path = os.path.join(OUTPUT_BASE, "y_test.pkl")
    with open(y_test_path, "rb") as f:
        y_test = pickle.load(f)

    logger.info(f"共加载 {len(results)} 个基础模型的结果。")
    logger.info(f"测试集样本数: {len(y_test)}，阳性率: {y_test.mean():.3f}")

    # 定义阈值范围（用于DCA和CIC）
    thresholds = np.linspace(0, 0.5, 51)

    # 收集各基础模型的预测概率和对应的交叉验证AUC权重
    probs = []
    weights = []
    valid_models = []

    for name, data in results.items():
        # 跳过可能已存在的 Ensemble 结果（正常情况下还没有）
        if name == 'Ensemble':
            continue
        # 检查该模型是否有交叉验证AUC
        if name not in cv_scores:
            logger.warning(f"模型 {name} 在 cv_scores 中无权重，跳过。")
            continue
        w = cv_scores[name]
        if w <= 0:
            logger.warning(f"模型 {name} 的交叉验证AUC为 {w}，跳过。")
            continue
        probs.append(data['y_prob'])
        weights.append(w)
        valid_models.append(name)

    if len(probs) == 0:
        logger.error("没有有效的基础模型可用于集成，程序退出。")
        sys.exit(1)

    # 归一化权重，使权重和为1
    weights = np.array(weights)
    weights = weights / weights.sum()
    logger.info(f"集成模型权重（基于交叉验证AUC归一化）: {dict(zip(valid_models, weights))}")

    # 加权平均概率
    weighted_prob = np.average(probs, axis=0, weights=weights)
    # 以0.5为阈值生成预测类别
    y_pred_avg = (weighted_prob >= 0.5).astype(int)

    # 计算集成模型的各项指标
    metrics = calculate_metrics(y_test, weighted_prob, y_pred_avg)
    metrics['Model'] = 'Ensemble'

    # 补充完整指标（确保所有指标都存在）
    metrics['AUC'] = roc_auc_score(y_test, weighted_prob)
    metrics['Brier'] = brier_score_loss(y_test, weighted_prob)
    metrics['LogLoss'] = log_loss(y_test, weighted_prob)
    metrics['Kappa'] = cohen_kappa_score(y_test, y_pred_avg)
    metrics['MCC'] = matthews_corrcoef(y_test, y_pred_avg)
    metrics['AP'] = average_precision_score(y_test, weighted_prob)
    metrics['Accuracy'] = accuracy_score(y_test, y_pred_avg)
    metrics['Precision'] = precision_score(y_test, y_pred_avg, zero_division=0)
    metrics['Recall'] = recall_score(y_test, y_pred_avg, zero_division=0)
    metrics['F1'] = f1_score(y_test, y_pred_avg, zero_division=0)

    # 计算ABscore（如果存在交叉验证Brier分数，但集成模型无交叉验证Brier，这里简单使用测试集指标近似，也可留空）
    # 注意：集成模型的交叉验证Brier分数需要重新计算，但为简化，此处不计算ABscore，留待后续模块从metrics_final读取已有ABscore列
    # 由于集成模型没有交叉验证阶段，其ABscore在后续模块中会被标记为NaN，但不影响使用
    metrics['ABscore'] = np.nan

    logger.info(f"集成模型 - AUC: {metrics['AUC']:.4f}, AP: {metrics['AP']:.4f}, Brier: {metrics['Brier']:.4f}")

    # 警告：集成模型AUC过高
    if metrics['AUC'] > 0.99:
        logger.warning(f"⚠️ 集成模型测试集AUC = {metrics['AUC']:.4f} (>0.99)，可能存在数据泄漏。请检查排除特征列表: {FEATURES_TO_EXCLUDE}")

    # 计算曲线数据
    dca = calculate_dca(y_test, weighted_prob, thresholds)
    cic = calculate_cic(weighted_prob, thresholds)
    fpr, tpr, _ = roc_curve(y_test, weighted_prob)
    roc_auc = auc(fpr, tpr)
    prob_true, prob_pred = calibration_curve(y_test, weighted_prob, n_bins=10)
    precision, recall, _ = precision_recall_curve(y_test, weighted_prob)
    cm = confusion_matrix(y_test, y_pred_avg)

    # 集成模型无单一特征重要性
    feature_importances = None

    # 存储集成模型结果
    ensemble_data = {
        'y_true': y_test,
        'y_prob': weighted_prob,
        'y_pred': y_pred_avg,
        'model': None,  # 集成模型无单一模型对象
        'dca': dca,
        'cic': cic,
        'roc': (fpr, tpr, roc_auc),
        'calibration': (prob_true, prob_pred),
        'pr': (precision, recall),
        'cm': cm,
        'feature_importances': feature_importances
    }

    # 将集成模型结果添加到 results 字典中
    results['Ensemble'] = ensemble_data

    # 保存更新后的 results.pkl
    with open(results_path, "wb") as f:
        pickle.dump(results, f)
    logger.info(f"已更新 results.pkl，添加集成模型结果。")

    # 更新指标表
    base_metrics_path = os.path.join(OUTPUT_BASE, "base_metrics.csv")
    if os.path.exists(base_metrics_path):
        base_metrics_df = pd.read_csv(base_metrics_path, index_col=0)
    else:
        base_metrics_df = pd.DataFrame()

    # 将集成模型指标添加为一行
    metrics_df = base_metrics_df.copy()
    # 确保索引类型一致
    metrics_df = pd.concat([metrics_df, pd.DataFrame([metrics]).set_index('Model')])

    # 保存最终指标表
    final_metrics_path = os.path.join(OUTPUT_BASE, "metrics_final.csv")
    metrics_df.to_csv(final_metrics_path)
    logger.info(f"最终指标表已保存至: {final_metrics_path}")

    # 保存集成模型权重
    weights_dict = {name: w for name, w in zip(valid_models, weights)}
    weights_path = os.path.join(OUTPUT_BASE, "ensemble_model_weights.pkl")
    with open(weights_path, "wb") as f:
        pickle.dump(weights_dict, f)
    logger.info(f"集成模型权重已保存至: {weights_path}")

    # 可选：保存单独的集成结果字典
    ensemble_results_path = os.path.join(OUTPUT_BASE, "ensemble_results.pkl")
    with open(ensemble_results_path, "wb") as f:
        pickle.dump(ensemble_data, f)

    # 为集成模型生成单模型曲线图
    logger.info("生成集成模型的单模型曲线图...")
    save_dir = os.path.join(single_models_dir, "Ensemble")
    plot_single_model_curves("Ensemble", ensemble_data, thresholds, metrics, save_dir)
    logger.info("集成模型单模型曲线图已生成")

    # 为集成模型生成九宫格图
    logger.info("生成集成模型的九宫格图...")
    plot_model_nine_grid("Ensemble", ensemble_data, thresholds, feature_names, metrics, nine_grids_dir)
    logger.info("集成模型九宫格图已生成")

    # 绘制集成模型预测概率分布图
    fig_prob, ax_prob = plt.subplots(figsize=(8, 5))
    ax_prob.hist(weighted_prob[y_test == 0], bins=30, alpha=0.5, label='未中招', color='blue')
    ax_prob.hist(weighted_prob[y_test == 1], bins=30, alpha=0.5, label='多次中招', color='red')
    ax_prob.set_xlabel('预测概率')
    ax_prob.set_ylabel('频数')
    ax_prob.set_title('集成模型预测概率分布')
    ax_prob.legend()
    prob_dist_path = os.path.join(prob_dist_dir, "Ensemble_prob_dist.png")
    plt.savefig(prob_dist_path, dpi=150)
    plt.close()
    logger.info(f"集成模型概率分布图已保存: {prob_dist_path}")

    # 生成集成模型与最佳基础模型的对比报告
    # 找出最佳基础模型（基于ABscore或AUC）
    if 'ABscore' in metrics_df.columns and not metrics_df['ABscore'].isna().all():
        # 排除集成模型自身（可能为NaN）
        base_ab = metrics_df.loc[metrics_df.index != 'Ensemble', 'ABscore'].dropna()
        if not base_ab.empty:
            best_base = base_ab.idxmax()
            best_base_score = base_ab.max()
            best_ensemble_score = metrics_df.loc['Ensemble', 'ABscore'] if 'Ensemble' in metrics_df.index else np.nan
            metric_used = 'ABscore'
        else:
            best_base = metrics_df.loc[metrics_df.index != 'Ensemble', 'AUC'].idxmax()
            best_base_score = metrics_df.loc[best_base, 'AUC']
            best_ensemble_score = metrics_df.loc['Ensemble', 'AUC'] if 'Ensemble' in metrics_df.index else np.nan
            metric_used = 'AUC'
    else:
        best_base = metrics_df.loc[metrics_df.index != 'Ensemble', 'AUC'].idxmax()
        best_base_score = metrics_df.loc[best_base, 'AUC']
        best_ensemble_score = metrics_df.loc['Ensemble', 'AUC'] if 'Ensemble' in metrics_df.index else np.nan
        metric_used = 'AUC'

    comparison_path = os.path.join(OUTPUT_BASE, "ensemble_comparison.txt")
    with open(comparison_path, 'w', encoding='utf-8') as f:
        f.write("钓鱼邮件中招风险预测 - 集成模型对比报告（扩展版 V2.0）\n")
        f.write("=" * 70 + "\n")
        f.write(f"生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"已排除泄漏特征: {FEATURES_TO_EXCLUDE}\n\n")

        f.write("【集成模型组成】\n")
        f.write(f"参与集成的模型数量: {len(valid_models)}\n")
        f.write(f"参与模型: {', '.join(valid_models)}\n")
        f.write("权重分配（基于交叉验证AUC归一化）:\n")
        for name, w in weights_dict.items():
            f.write(f"  {name}: {w:.4f}\n")

        f.write("\n【性能对比】\n")
        f.write("-" * 50 + "\n")
        f.write(f"最佳基础模型: {best_base}\n")
        f.write(f"最佳基础模型 {metric_used}: {best_base_score:.4f}\n")
        f.write(f"集成模型 {metric_used}: {best_ensemble_score:.4f}\n")
        if not np.isnan(best_ensemble_score):
            improvement = best_ensemble_score - best_base_score
            f.write(f"提升幅度: {improvement:+.4f}\n")
            if improvement > 0:
                f.write("结论: 集成模型性能优于最佳基础模型。\n")
            else:
                f.write("结论: 集成模型性能未优于最佳基础模型。\n")
        else:
            f.write("结论: 无法计算集成模型的ABscore，请参考其他指标。\n")

        f.write("\n【集成模型详细指标】\n")
        f.write("-" * 50 + "\n")
        f.write(f"AUC: {metrics['AUC']:.4f}\n")
        f.write(f"准确率: {metrics['Accuracy']:.4f}\n")
        f.write(f"精确率: {metrics['Precision']:.4f}\n")
        f.write(f"召回率: {metrics['Recall']:.4f}\n")
        f.write(f"F1分数: {metrics['F1']:.4f}\n")
        f.write(f"Brier分数: {metrics['Brier']:.4f}\n")
        f.write(f"AP: {metrics['AP']:.4f}\n")
        f.write(f"ABscore: {metrics['ABscore']}\n")

        f.write("\n【最佳基础模型详细指标】\n")
        f.write("-" * 50 + "\n")
        base_row = metrics_df.loc[best_base]
        f.write(f"AUC: {base_row['AUC']:.4f}\n")
        f.write(f"准确率: {base_row['Accuracy']:.4f}\n")
        f.write(f"精确率: {base_row['Precision']:.4f}\n")
        f.write(f"召回率: {base_row['Recall']:.4f}\n")
        f.write(f"F1分数: {base_row['F1']:.4f}\n")
        f.write(f"Brier分数: {base_row['Brier']:.4f}\n")
        f.write(f"AP: {base_row['AP']:.4f}\n")
        if 'ABscore' in base_row:
            f.write(f"ABscore: {base_row['ABscore']:.4f}\n")

        f.write("\n" + "=" * 70 + "\n")
        if metrics['AUC'] > 0.99:
            f.write("⚠️ 警告：集成模型AUC > 0.99，可能存在数据泄漏。请确保已排除 RISK_LEVEL 等泄漏特征。\n")

    logger.info(f"集成模型对比报告已保存至: {comparison_path}")

    # 生成集成模型分析报告（原有风格）
    report_path = os.path.join(OUTPUT_BASE, "ensemble_analysis_report.txt")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("钓鱼邮件中招风险预测 - 集成模型分析报告（扩展版 V2.0）\n")
        f.write("=" * 70 + "\n")
        f.write(f"生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"集成模型类型: 加权软投票集成\n")
        f.write(f"集成模型数量: {len(valid_models)}\n")
        f.write(f"集成模型: {', '.join(valid_models)}\n\n")

        f.write("各模型权重（基于交叉验证AUC）:\n")
        f.write("-" * 40 + "\n")
        for name, weight in weights_dict.items():
            f.write(f"{name}: {weight:.4f}\n")

        f.write("\n集成模型性能指标:\n")
        f.write("-" * 40 + "\n")
        f.write(f"AUC: {metrics['AUC']:.4f}\n")
        f.write(f"准确率: {metrics['Accuracy']:.4f}\n")
        f.write(f"精确率: {metrics['Precision']:.4f}\n")
        f.write(f"召回率: {metrics['Recall']:.4f}\n")
        f.write(f"F1分数: {metrics['F1']:.4f}\n")
        f.write(f"Brier分数: {metrics['Brier']:.4f}\n")
        f.write(f"AP: {metrics['AP']:.4f}\n")
        f.write(f"ABscore: {metrics['ABscore']}\n")

        f.write("\n与最佳基础模型对比:\n")
        f.write("-" * 40 + "\n")
        f.write(f"最佳基础模型: {best_base} (AUC={base_row['AUC']:.4f})\n")
        f.write(f"集成模型AUC提升: {metrics['AUC'] - base_row['AUC']:.4f}\n")
        if metrics['AUC'] > base_row['AUC']:
            f.write("集成模型性能优于最佳基础模型。\n")
        else:
            f.write("集成模型性能未优于最佳基础模型。\n")

        f.write("\n" + "=" * 70 + "\n")
        f.write("注：集成模型通过加权平均各基础模型的预测概率实现，\n")
        f.write("权重基于各模型的交叉验证AUC计算，AUC越高权重越大。\n")

    logger.info(f"集成模型分析报告已保存至: {report_path}")

    # 结束计时
    end_time = time.time()
    elapsed = end_time - start_time
    logger.info(f"模块4运行结束，耗时 {elapsed:.2f} 秒 ({elapsed/60:.2f} 分钟)")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()