#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模块7：阈值优化与决策点识别（扩展版 V2.0）
================================================================================
功能概述：
    1. 读取测试集的真实标签（y_test.pkl）和所有模型（含集成模型）的预测概率（results.pkl）。
    2. 在阈值范围 [0, 1] 内以指定步长（默认0.01）计算每个模型的性能指标：
        - 灵敏度（召回率）、特异度、精确率、F1分数
        - Youden指数（灵敏度 + 特异度 - 1）
        - 净获益（Net Benefit，用于决策曲线）
    3. 提供多种最优阈值选择策略：
        - 最大化 Youden 指数（平衡灵敏度与特异度）
        - 最大化 F1 分数（平衡精确率与召回率）
        - 最大化净获益（决策曲线最大净获益点，限制在0.01~0.5区间）
        - 满足预设灵敏度目标（如≥90%）时的最高特异度（筛查场景）
        - 满足预设特异度目标（如≥90%）时的最高灵敏度（确诊场景）
    4. 使用 Bootstrap 重采样估计 Youden 最优阈值的稳定性（95%置信区间）。
    5. 对 AUC > 0.99 的模型输出额外泄漏警告。
    6. 生成阈值-性能多指标叠加曲线图、带最优阈值标注的决策曲线、所有模型阈值对比图。
    7. 将最佳模型（基于ABscore或AUC）的 Youden 最优阈值保存为独立文件，供 Web 部署模块自动加载。

输出文件（均保存在 OUTPUT_BASE/threshold_optimization/ 目录下）：
    - optimal_thresholds.csv               : 所有模型各策略最优阈值汇总表
    - bootstrap_ci.csv                     : Youden最优阈值的Bootstrap置信区间
    - threshold_comparison.png/csv         : 各模型最优阈值对比图及数据
    - {model_name}/                        : 每个模型的子目录，包含：
        - {model_name}_threshold_performance.csv  : 全量阈值性能数据
        - {model_name}_threshold_curves.png       : 阈值-性能曲线
        - {model_name}_decision_curve_optimal.png : 带标注的决策曲线
    - threshold_optimization_report.txt    : 阈值优化综合分析报告
    - best_youden_threshold.txt            : 最佳模型的Youden最优阈值（供部署调用）
    - threshold_selection_info.txt         : 阈值选择详细信息

依赖模块：
    - config : 全局配置（阈值步长、目标值、特征排除列表等）
    - utils  : 公共工具函数（指标计算、绘图保存）
================================================================================
"""

import os
import sys
import time
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import joblib
from sklearn.metrics import (
    roc_curve, precision_recall_curve, confusion_matrix,
    recall_score, precision_score, f1_score, roc_auc_score
)
from sklearn.utils import resample

import seaborn as sns
# 设置绘图风格
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette('husl')

# 设置中文字体
plt.rcParams['font.sans-serif'] = [
    'Noto Sans CJK SC', 'Noto Sans CJK TC', 'Noto Sans CJK JP',
    'Droid Sans Fallback', 'DejaVu Sans'
]
plt.rcParams['axes.unicode_minus'] = False

# 导入配置和工具函数
try:
    from config import (
        OUTPUT_BASE, RANDOM_STATE, TEST_SIZE,
        SENSITIVITY_TARGET, SPECIFICITY_TARGET, THRESHOLD_GRID_STEP,
        setup_environment, FEATURES_TO_EXCLUDE
    )
    from utils import setup_plotting, save_plot_data_text, calculate_metrics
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
        logging.FileHandler(os.path.join(LOG_DIR, "07_threshold_optimization.log"), encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


# ==================== 辅助函数 ====================
def calculate_specificity(y_true, y_pred):
    """
    计算特异度 (Specificity) = TN / (TN + FP)

    参数：
        y_true : array-like, 真实标签 (0/1)
        y_pred : array-like, 预测类别 (0/1)

    返回：
        spec : float, 特异度值，范围 [0, 1]
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return tn / (tn + fp) if (tn + fp) > 0 else 0


def calculate_net_benefit(y_true, y_prob, threshold):
    """
    计算决策曲线分析 (DCA) 中的净获益 (Net Benefit)。

    公式: NB = (TP / N) - (FP / N) * (threshold / (1 - threshold))

    参数：
        y_true : array-like, 真实标签 (0/1)
        y_prob : array-like, 预测为正类的概率
        threshold : float, 当前阈值概率

    返回：
        nb : float, 净获益值
    """
    n = len(y_true)
    y_pred = (y_prob >= threshold).astype(int)
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    if threshold == 1:
        return 0.0
    return (tp / n) - (fp / n) * (threshold / (1 - threshold))


def find_optimal_threshold_by_youden(y_true, y_prob, thresholds):
    """
    基于 Youden 指数最大化选择最优阈值。

    参数：
        y_true : array-like, 真实标签
        y_prob : array-like, 预测概率
        thresholds : array-like, 候选阈值列表

    返回：
        best_threshold : float, 最优阈值
        best_youden : float, 对应的 Youden 指数
    """
    best_idx = 0
    best_youden = -1
    for i, thresh in enumerate(thresholds):
        y_pred = (y_prob >= thresh).astype(int)
        sens = recall_score(y_true, y_pred, zero_division=0)
        spec = calculate_specificity(y_true, y_pred)
        youden = sens + spec - 1
        if youden > best_youden:
            best_youden = youden
            best_idx = i
    return thresholds[best_idx], best_youden


def find_optimal_threshold_by_f1(y_true, y_prob, thresholds):
    """
    基于 F1 分数最大化选择最优阈值。

    参数：
        y_true : array-like, 真实标签
        y_prob : array-like, 预测概率
        thresholds : array-like, 候选阈值列表

    返回：
        best_threshold : float, 最优阈值
        best_f1 : float, 对应的 F1 分数
    """
    best_idx = 0
    best_f1 = -1
    for i, thresh in enumerate(thresholds):
        y_pred = (y_prob >= thresh).astype(int)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_idx = i
    return thresholds[best_idx], best_f1


def find_optimal_threshold_by_net_benefit(y_true, y_prob, thresholds):
    """
    基于净获益最大化选择最优阈值，但限制阈值在合理范围内 [0.01, 0.5]，
    避免极端低阈值（如0.0）导致柱状图无法显示。

    参数：
        y_true : array-like, 真实标签
        y_prob : array-like, 预测概率
        thresholds : array-like, 候选阈值列表

    返回：
        best_threshold : float, 最优阈值
        best_nb : float, 对应的最大净获益值
    """
    # 只考虑临床上有意义的阈值区间
    valid_indices = [i for i, th in enumerate(thresholds) if 0.01 <= th <= 0.5]
    if not valid_indices:
        # 如果没有有效阈值，则回退到0.5
        fallback_idx = np.argmin(np.abs(thresholds - 0.5))
        return thresholds[fallback_idx], calculate_net_benefit(y_true, y_prob, thresholds[fallback_idx])
    
    # 计算有效阈值下的净获益
    net_benefits = [calculate_net_benefit(y_true, y_prob, thresholds[i]) for i in valid_indices]
    best_local_idx = np.argmax(net_benefits)
    best_idx = valid_indices[best_local_idx]
    return thresholds[best_idx], net_benefits[best_local_idx]


def find_optimal_threshold_by_sensitivity_target(y_true, y_prob, thresholds, target_sens=0.9):
    """
    在满足灵敏度 ≥ target_sens 的阈值中，选择特异度最高的阈值。

    参数：
        y_true : array-like, 真实标签
        y_prob : array-like, 预测概率
        thresholds : array-like, 候选阈值列表
        target_sens : float, 灵敏度目标值，默认0.9

    返回：
        best_threshold : float, 最优阈值
        best_spec : float, 对应的特异度
    """
    best_thresh = 0.5
    best_spec = -1
    for thresh in thresholds:
        y_pred = (y_prob >= thresh).astype(int)
        sens = recall_score(y_true, y_pred, zero_division=0)
        if sens >= target_sens:
            spec = calculate_specificity(y_true, y_pred)
            if spec > best_spec:
                best_spec = spec
                best_thresh = thresh
    return best_thresh, best_spec


def find_optimal_threshold_by_specificity_target(y_true, y_prob, thresholds, target_spec=0.9):
    """
    在满足特异度 ≥ target_spec 的阈值中，选择灵敏度最高的阈值。

    参数：
        y_true : array-like, 真实标签
        y_prob : array-like, 预测概率
        thresholds : array-like, 候选阈值列表
        target_spec : float, 特异度目标值，默认0.9

    返回：
        best_threshold : float, 最优阈值
        best_sens : float, 对应的灵敏度
    """
    best_thresh = 0.5
    best_sens = -1
    for thresh in thresholds:
        y_pred = (y_prob >= thresh).astype(int)
        spec = calculate_specificity(y_true, y_pred)
        if spec >= target_spec:
            sens = recall_score(y_true, y_pred, zero_division=0)
            if sens > best_sens:
                best_sens = sens
                best_thresh = thresh
    return best_thresh, best_sens


def bootstrap_threshold_ci(y_true, y_prob, thresholds, n_bootstrap=100, alpha=0.05):
    """
    使用 Bootstrap 重采样估计 Youden 最优阈值的 95% 置信区间。

    参数：
        y_true : array-like, 真实标签
        y_prob : array-like, 预测概率
        thresholds : array-like, 候选阈值列表
        n_bootstrap : int, 重采样次数，默认100
        alpha : float, 置信水平，默认0.05 (95% CI)

    返回：
        mean_th : float, Bootstrap 阈值均值
        lower : float, 置信区间下界
        upper : float, 置信区间上界
    """
    n = len(y_true)
    boot_thresholds = []
    for _ in range(n_bootstrap):
        # 有放回抽样
        indices = resample(range(n), replace=True, n_samples=n, random_state=None)
        y_true_boot = y_true[indices]
        y_prob_boot = y_prob[indices]
        opt_th, _ = find_optimal_threshold_by_youden(y_true_boot, y_prob_boot, thresholds)
        boot_thresholds.append(opt_th)
    mean_th = np.mean(boot_thresholds)
    lower = np.percentile(boot_thresholds, 100 * alpha / 2)
    upper = np.percentile(boot_thresholds, 100 * (1 - alpha / 2))
    return mean_th, lower, upper


# ==================== 主函数 ====================
def main():
    start_time = time.time()
    logger.info("=" * 70)
    logger.info("模块7：阈值优化与决策点识别（扩展版 V2.0）开始运行")
    logger.info("=" * 70)

    # 设置环境变量和绘图风格
    setup_environment()
    setup_plotting()

    # 创建输出目录
    save_dir = os.path.join(OUTPUT_BASE, "threshold_optimization")
    os.makedirs(save_dir, exist_ok=True)

    # 1. 加载测试集标签
    y_test_path = os.path.join(OUTPUT_BASE, "y_test.pkl")
    if not os.path.exists(y_test_path):
        logger.error(f"未找到 {y_test_path}，请先运行模块1。")
        sys.exit(1)
    with open(y_test_path, "rb") as f:
        y_test = pickle.load(f)
    logger.info(f"加载测试集标签，共 {len(y_test)} 个样本，阳性率 {y_test.mean():.3f}")

    # 2. 加载模型预测概率（results.pkl）
    results_path = os.path.join(OUTPUT_BASE, "results.pkl")
    if not os.path.exists(results_path):
        logger.error(f"未找到 {results_path}，请先运行模块3。")
        sys.exit(1)
    with open(results_path, "rb") as f:
        results = pickle.load(f)
    logger.info(f"加载模型结果，共 {len(results)} 个模型（含集成模型）")

    # 3. 定义阈值网格
    thresholds = np.arange(0, 1 + THRESHOLD_GRID_STEP, THRESHOLD_GRID_STEP)
    logger.info(f"阈值网格: 从 0 到 1，步长 {THRESHOLD_GRID_STEP}，共 {len(thresholds)} 个点")

    # 4. 为每个模型计算阈值-性能数据，并寻找最优阈值
    all_optimal = []
    bootstrap_results = []

    for model_name, data in results.items():
        logger.info(f"处理模型: {model_name}")
        y_prob = data['y_prob']

        # 计算AUC并检查泄漏风险
        auc_val = roc_auc_score(y_test, y_prob)
        if auc_val > 0.99:
            logger.warning(f"  ⚠️ 模型 {model_name} 测试集AUC = {auc_val:.4f} (>0.99)，可能存在数据泄漏。已排除特征: {FEATURES_TO_EXCLUDE}")

        # 计算各阈值下的指标
        sensitivities = []
        specificities = []
        precisions = []
        f1_scores_list = []
        youden_indices = []
        net_benefits = []

        for thresh in thresholds:
            y_pred = (y_prob >= thresh).astype(int)
            sens = recall_score(y_test, y_pred, zero_division=0)
            sensitivities.append(sens)
            spec = calculate_specificity(y_test, y_pred)
            specificities.append(spec)
            prec = precision_score(y_test, y_pred, zero_division=0)
            precisions.append(prec)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            f1_scores_list.append(f1)
            youden_indices.append(sens + spec - 1)
            nb = calculate_net_benefit(y_test, y_prob, thresh)
            net_benefits.append(nb)

        # 保存阈值-性能数据到模型子目录
        model_subdir = os.path.join(save_dir, model_name)
        os.makedirs(model_subdir, exist_ok=True)
        perf_df = pd.DataFrame({
            'threshold': thresholds,
            'sensitivity': sensitivities,
            'specificity': specificities,
            'precision': precisions,
            'f1': f1_scores_list,
            'youden': youden_indices,
            'net_benefit': net_benefits
        })
        perf_df.to_csv(os.path.join(model_subdir, f"{model_name}_threshold_performance.csv"), index=False)

        # 寻找多种最优阈值
        opt_youden_th, opt_youden_val = find_optimal_threshold_by_youden(y_test, y_prob, thresholds)
        opt_f1_th, opt_f1_val = find_optimal_threshold_by_f1(y_test, y_prob, thresholds)
        opt_nb_th, opt_nb_val = find_optimal_threshold_by_net_benefit(y_test, y_prob, thresholds)
        opt_sens90_th, opt_sens90_spec = find_optimal_threshold_by_sensitivity_target(
            y_test, y_prob, thresholds, target_sens=SENSITIVITY_TARGET
        )
        opt_spec90_th, opt_spec90_sens = find_optimal_threshold_by_specificity_target(
            y_test, y_prob, thresholds, target_spec=SPECIFICITY_TARGET
        )

        # Bootstrap 置信区间（对 Youden 阈值）
        if auc_val > 0.8:  # 仅对性能较好的模型计算，节省时间
            mean_th, lower_ci, upper_ci = bootstrap_threshold_ci(y_test, y_prob, thresholds, n_bootstrap=100)
            bootstrap_results.append({
                'model': model_name,
                'youden_threshold_mean': mean_th,
                'youden_threshold_ci_lower': lower_ci,
                'youden_threshold_ci_upper': upper_ci
            })
        else:
            bootstrap_results.append({
                'model': model_name,
                'youden_threshold_mean': np.nan,
                'youden_threshold_ci_lower': np.nan,
                'youden_threshold_ci_upper': np.nan
            })

        # 记录最优结果
        optimal_dict = {
            'model': model_name,
            'auc': auc_val,
            'youden_optimal_threshold': opt_youden_th,
            'youden_index': opt_youden_val,
            'f1_optimal_threshold': opt_f1_th,
            'f1_score': opt_f1_val,
            'net_benefit_optimal_threshold': opt_nb_th,
            'max_net_benefit': opt_nb_val,
            f'sens_ge{SENSITIVITY_TARGET*100:.0f}_threshold': opt_sens90_th,
            'spec_at_sens_target': opt_sens90_spec,
            f'spec_ge{SPECIFICITY_TARGET*100:.0f}_threshold': opt_spec90_th,
            'sens_at_spec_target': opt_spec90_sens
        }
        all_optimal.append(optimal_dict)

        # 绘制阈值-性能曲线（多指标叠加）
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(thresholds, sensitivities, label='灵敏度（召回率）', linewidth=2)
        ax.plot(thresholds, specificities, label='特异度', linewidth=2)
        ax.plot(thresholds, precisions, label='精确率', linewidth=2)
        ax.plot(thresholds, f1_scores_list, label='F1分数', linewidth=2)
        ax.plot(thresholds, youden_indices, label='Youden指数', linestyle='--', linewidth=2)
        ax.set_xlabel('阈值')
        ax.set_ylabel('得分')
        ax.set_title(f'阈值-性能曲线 - {model_name}')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        ax.axvline(x=opt_youden_th, color='red', linestyle=':', alpha=0.7,
                   label=f'Youden最优 (阈值={opt_youden_th:.2f})')
        ax.legend(loc='best')
        plt.tight_layout()
        curve_path = os.path.join(model_subdir, f"{model_name}_threshold_curves.png")
        plt.savefig(curve_path, dpi=150)
        plt.close()
        logger.info(f"  阈值性能曲线已保存: {curve_path}")

        # 决策曲线 + 标注最大净获益点
        fig_dca, ax_dca = plt.subplots(figsize=(8, 6))
        ax_dca.plot(thresholds, net_benefits, label=f'{model_name} 净获益', color='blue')
        ax_dca.plot(thresholds, np.zeros_like(thresholds), 'k--', label='全部不干预')
        prevalence = y_test.mean()
        nb_all = prevalence - (1 - prevalence) * thresholds / (1 - thresholds)
        nb_all[thresholds == 1] = 0
        ax_dca.plot(thresholds, nb_all, 'k:', label='全部干预')
        ax_dca.axvline(x=opt_nb_th, color='red', linestyle='--',
                       label=f'最大净获益 (阈值={opt_nb_th:.2f})')
        ax_dca.set_xlabel('阈值概率')
        ax_dca.set_ylabel('净获益')
        ax_dca.set_title(f'决策曲线与最优阈值 - {model_name}')
        ax_dca.legend(loc='best')
        plt.tight_layout()
        dca_path = os.path.join(model_subdir, f"{model_name}_decision_curve_optimal.png")
        plt.savefig(dca_path, dpi=150)
        plt.close()
        logger.info(f"  决策曲线已保存: {dca_path}")

    # 汇总所有模型的最优阈值
    optimal_df = pd.DataFrame(all_optimal)
    optimal_csv = os.path.join(save_dir, "optimal_thresholds.csv")
    optimal_df.to_csv(optimal_csv, index=False)
    logger.info(f"最优阈值汇总表已保存: {optimal_csv}")

    # 保存 Bootstrap 置信区间结果
    bootstrap_df = pd.DataFrame(bootstrap_results)
    bootstrap_csv = os.path.join(save_dir, "bootstrap_ci.csv")
    bootstrap_df.to_csv(bootstrap_csv, index=False)
    logger.info(f"Bootstrap 置信区间已保存: {bootstrap_csv}")

    # 生成文本报告
    report_lines = []
    report_lines.append("=" * 70)
    report_lines.append("阈值优化与决策点识别报告 - 钓鱼邮件中招风险预测（V2.0）")
    report_lines.append("=" * 70)
    report_lines.append(f"生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append(f"测试集样本数: {len(y_test)}, 阳性率: {y_test.mean():.3f}")
    report_lines.append(f"测试集比例: {TEST_SIZE}")
    report_lines.append(f"灵敏度目标值: {SENSITIVITY_TARGET}")
    report_lines.append(f"特异度目标值: {SPECIFICITY_TARGET}")
    report_lines.append(f"已排除泄漏特征: {FEATURES_TO_EXCLUDE}")
    report_lines.append("")
    report_lines.append("【最优阈值选择策略说明】")
    report_lines.append("1. Youden指数最大化：平衡灵敏度与特异度，适用于两类错误成本相当的情况。")
    report_lines.append("2. F1分数最大化：平衡精确率与召回率，适用于正类样本稀少的情况。")
    report_lines.append("3. 净获益最大化：基于决策曲线，追求临床干预的最大净获益（限制在0.01~0.5区间）。")
    report_lines.append(f"4. 灵敏度≥{SENSITIVITY_TARGET*100:.0f}%时的最高特异度：优先保证检出率，适用于筛查场景。")
    report_lines.append(f"5. 特异度≥{SPECIFICITY_TARGET*100:.0f}%时的最高灵敏度：优先保证阴性排除准确率，适用于确诊场景。")
    report_lines.append("")

    for idx, row in optimal_df.iterrows():
        report_lines.append(f"模型: {row['model']}")
        report_lines.append(f"  - AUC: {row['auc']:.4f}")
        report_lines.append(f"  - Youden最优阈值: {row['youden_optimal_threshold']:.3f} (Youden指数={row['youden_index']:.3f})")
        report_lines.append(f"  - F1最优阈值: {row['f1_optimal_threshold']:.3f} (F1分数={row['f1_score']:.3f})")
        report_lines.append(f"  - 最大净获益阈值: {row['net_benefit_optimal_threshold']:.3f} (净获益={row['max_net_benefit']:.4f})")
        report_lines.append(f"  - 灵敏度≥{SENSITIVITY_TARGET*100:.0f}%阈值: {row[f'sens_ge{SENSITIVITY_TARGET*100:.0f}_threshold']:.3f} (对应特异度={row['spec_at_sens_target']:.3f})")
        report_lines.append(f"  - 特异度≥{SPECIFICITY_TARGET*100:.0f}%阈值: {row[f'spec_ge{SPECIFICITY_TARGET*100:.0f}_threshold']:.3f} (对应灵敏度={row['sens_at_spec_target']:.3f})")
        boot_row = bootstrap_df[bootstrap_df['model'] == row['model']]
        if not boot_row.empty and not pd.isna(boot_row['youden_threshold_mean'].iloc[0]):
            mean_th = boot_row['youden_threshold_mean'].iloc[0]
            lower = boot_row['youden_threshold_ci_lower'].iloc[0]
            upper = boot_row['youden_threshold_ci_upper'].iloc[0]
            report_lines.append(f"  - Youden阈值 Bootstrap 95% CI: [{lower:.3f}, {upper:.3f}] (均值={mean_th:.3f})")
        report_lines.append("")

    report_lines.append("=" * 70)
    report_lines.append("【临床应用建议】")
    report_lines.append("-" * 70)
    report_lines.append("1. 筛查场景（优先保证检出率）：")
    report_lines.append(f"   推荐使用灵敏度≥{SENSITIVITY_TARGET*100:.0f}%对应的阈值")
    report_lines.append("2. 确诊场景（优先保证准确性）：")
    report_lines.append(f"   推荐使用特异度≥{SPECIFICITY_TARGET*100:.0f}%对应的阈值")
    report_lines.append("3. 常规干预决策：")
    report_lines.append("   推荐使用Youden指数或最大净获益对应的阈值")
    report_lines.append("=" * 70)

    report_path = os.path.join(save_dir, "threshold_optimization_report.txt")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(report_lines))
    logger.info(f"文本报告已保存: {report_path}")

    # 将最佳模型的 Youden 阈值写入临时文件供部署模块使用
    metrics_path = os.path.join(OUTPUT_BASE, "metrics_final.csv")
    if os.path.exists(metrics_path):
        metrics_df = pd.read_csv(metrics_path, index_col=0)
        if 'ABscore' in metrics_df.columns and not metrics_df['ABscore'].isna().all():
            best_model = metrics_df['ABscore'].idxmax()
            best_score = metrics_df.loc[best_model, 'ABscore']
            logger.info(f"基于ABscore选择最佳模型: {best_model} (ABscore={best_score:.4f})")
        else:
            best_model = metrics_df['AUC'].idxmax()
            best_score = metrics_df.loc[best_model, 'AUC']
            logger.info(f"基于AUC选择最佳模型: {best_model} (AUC={best_score:.4f})")

        if best_model in optimal_df['model'].values:
            best_row = optimal_df[optimal_df['model'] == best_model].iloc[0]
            best_youden_th = best_row['youden_optimal_threshold']

            deploy_th_path = os.path.join(OUTPUT_BASE, "best_youden_threshold.txt")
            with open(deploy_th_path, 'w') as f:
                f.write(str(best_youden_th))
            logger.info(f"最佳模型 {best_model} 的 Youden 阈值 {best_youden_th:.3f} 已保存至 {deploy_th_path}")

            deploy_info_path = os.path.join(OUTPUT_BASE, "threshold_selection_info.txt")
            with open(deploy_info_path, 'w', encoding='utf-8') as f:
                f.write("阈值选择信息\n")
                f.write("=" * 50 + "\n")
                f.write(f"最佳模型: {best_model}\n")
                f.write(f"选择标准: Youden指数最大化\n")
                f.write(f"最优阈值: {best_youden_th:.4f}\n")
                f.write(f"Youden指数: {best_row['youden_index']:.4f}\n")
                y_prob_best = results[best_model]['y_prob']
                y_pred_best = (y_prob_best >= best_youden_th).astype(int)
                sens = recall_score(y_test, y_pred_best, zero_division=0)
                spec = calculate_specificity(y_test, y_pred_best)
                f.write(f"对应灵敏度: {sens:.4f}\n")
                f.write(f"对应特异度: {spec:.4f}\n")
                f.write(f"生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            logger.info(f"阈值选择详细信息已保存至: {deploy_info_path}")
        else:
            logger.warning(f"最佳模型 {best_model} 未在阈值优化结果中找到，跳过阈值保存。")
    else:
        logger.warning("未找到最终指标表，跳过最佳阈值保存。")

    # 生成所有模型的阈值对比图
    generate_threshold_comparison_plot(optimal_df, save_dir)

    # 结束计时
    end_time = time.time()
    elapsed = end_time - start_time
    logger.info(f"模块7运行结束，耗时 {elapsed:.2f} 秒 ({elapsed/60:.2f} 分钟)")
    logger.info("=" * 70)


def generate_threshold_comparison_plot(optimal_df, save_dir):
    """
    生成所有模型的阈值对比图（2x2子图布局）。

    子图说明：
        1. Youden最优阈值对比：条形高度为阈值，标注显示阈值（主）和Youden指数（辅）。
        2. F1最优阈值对比：条形高度为阈值，标注显示阈值（主）和F1分数（辅）。
        3. 净获益最优阈值对比：条形高度为阈值（若有效），标注显示阈值（主）和净获益值（辅）。
           若所有模型阈值均为0，则改用净获益值作为高度，并修改标题说明。
        4. Youden阈值 vs F1阈值散点图。

    参数：
        optimal_df : pd.DataFrame, 包含各模型最优阈值的汇总表
        save_dir : str, 保存目录
    """
    if len(optimal_df) < 2:
        logger.info("模型数量不足，跳过阈值对比图生成。")
        return

    # 创建2x2子图布局
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.ravel()

    models = optimal_df['model'].values
    youden_thresholds = optimal_df['youden_optimal_threshold'].values
    youden_indices = optimal_df['youden_index'].values

    # ========== 子图1：Youden最优阈值对比 ==========
    axes[0].bar(models, youden_thresholds, color='skyblue', alpha=0.7)
    axes[0].set_xlabel('模型')
    axes[0].set_ylabel('Youden最优阈值')
    axes[0].set_title('各模型Youden最优阈值对比')
    axes[0].tick_params(axis='x', rotation=45)
    # 在每个柱顶标注：主要显示阈值，辅助显示Youden指数
    for i, (model, thresh, youden_idx) in enumerate(zip(models, youden_thresholds, youden_indices)):
        # 主标注：阈值
        axes[0].text(i, thresh + 0.01, f'{thresh:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        # 辅助标注：Youden指数（小字，置于主标注上方）
        axes[0].text(i, thresh + 0.06, f'Youden={youden_idx:.2f}', ha='center', va='bottom', fontsize=7, color='darkblue')

    # ========== 子图2：F1最优阈值对比 ==========
    f1_thresholds = optimal_df['f1_optimal_threshold'].values
    f1_scores = optimal_df['f1_score'].values
    axes[1].bar(models, f1_thresholds, color='lightgreen', alpha=0.7)
    axes[1].set_xlabel('模型')
    axes[1].set_ylabel('F1最优阈值')
    axes[1].set_title('各模型F1最优阈值对比')
    axes[1].tick_params(axis='x', rotation=45)
    # 在每个柱顶标注：主要显示阈值，辅助显示F1分数
    for i, (model, thresh, f1_val) in enumerate(zip(models, f1_thresholds, f1_scores)):
        axes[1].text(i, thresh + 0.01, f'{thresh:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        axes[1].text(i, thresh + 0.06, f'F1={f1_val:.2f}', ha='center', va='bottom', fontsize=7, color='darkgreen')

    # ========== 子图3：净获益最优阈值对比 ==========
    nb_thresholds = optimal_df['net_benefit_optimal_threshold'].values
    nb_values = optimal_df['max_net_benefit'].values

    # 检查是否所有模型的净获益最优阈值均为0（浮点数近似）
    all_zero = np.allclose(nb_thresholds, 0.0, atol=1e-6)

    if all_zero:
        # 特殊情况：阈值全为0，条形高度改用净获益值，标题提示阈值均为0
        bar_heights = nb_values
        axes[2].bar(models, bar_heights, color='lightcoral', alpha=0.7)
        axes[2].set_ylabel('最大净获益值')
        axes[2].set_title('各模型净获益最优阈值对比（阈值均为0.00，显示净获益值）')
        for i, (model, height) in enumerate(zip(models, bar_heights)):
            axes[2].text(i, height + 0.01, f'NB={height:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    else:
        # 正常情况：条形高度为阈值，标注显示阈值（主）和净获益值（辅）
        axes[2].bar(models, nb_thresholds, color='lightcoral', alpha=0.7)
        axes[2].set_ylabel('净获益最优阈值')
        axes[2].set_title('各模型净获益最优阈值对比')
        for i, (model, thresh, nb_val) in enumerate(zip(models, nb_thresholds, nb_values)):
            # 主标注：阈值
            axes[2].text(i, thresh + 0.01, f'{thresh:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
            # 辅助标注：净获益值（小字，颜色区分）
            if thresh < 0.05:
                # 阈值较小时，为避免重叠，将辅助标注置于柱顶下方
                axes[2].text(i, thresh - 0.02, f'NB={nb_val:.3f}', ha='center', va='top', fontsize=7, color='darkred')
            else:
                axes[2].text(i, thresh + 0.06, f'NB={nb_val:.3f}', ha='center', va='bottom', fontsize=7, color='darkred')
    axes[2].tick_params(axis='x', rotation=45)

    # ========== 子图4：Youden阈值 vs F1阈值散点图 ==========
    axes[3].scatter(youden_thresholds, f1_thresholds, s=100, alpha=0.6)
    axes[3].set_xlabel('Youden阈值')
    axes[3].set_ylabel('F1阈值')
    axes[3].set_title('Youden阈值 vs F1阈值')
    # 为每个点添加模型名称标签
    for i, model in enumerate(models):
        axes[3].annotate(model, (youden_thresholds[i], f1_thresholds[i]), fontsize=8, alpha=0.7)
    # 添加对角线参考线
    min_val = min(min(youden_thresholds), min(f1_thresholds))
    max_val = max(max(youden_thresholds), max(f1_thresholds))
    axes[3].plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.3)

    # 全局标题
    plt.suptitle('钓鱼邮件中招风险预测模型阈值优化结果对比', fontsize=14, y=0.98)
    plt.tight_layout()
    comparison_path = os.path.join(save_dir, "threshold_comparison.png")
    plt.savefig(comparison_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"阈值对比图已保存: {comparison_path}")

    # 保存阈值对比数据CSV
    comparison_df = pd.DataFrame({
        'model': models,
        'youden_threshold': youden_thresholds,
        'youden_index': youden_indices,
        'f1_threshold': f1_thresholds,
        'f1_score': f1_scores,
        'nb_threshold': nb_thresholds,
        'max_net_benefit': nb_values
    })
    comparison_csv = os.path.join(save_dir, "threshold_comparison.csv")
    comparison_df.to_csv(comparison_csv, index=False)
    logger.info(f"阈值对比数据已保存: {comparison_csv}")


if __name__ == "__main__":
    main()