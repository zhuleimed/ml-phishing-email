#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模块9：综合报告生成与结果归档（队列分析版，基于 V2.0 改编）
================================================================================
功能概述：
    1. 加载最终指标表（metrics_final.csv）和结果字典（results.pkl）。
    2. 生成综合分析报告（analysis_report.txt），包含模型性能评级。
    3. 生成带评级的指标CSV（evaluation_metrics_with_ratings.csv）。
    4. 提取各树模型的特征重要性，保存为 feature_importance_top10.csv。
    5. 生成数据泄漏总结报告（基于模块1的检测结果）。
    6. 生成模型性能雷达图（可选）和关键指标对比表。
    7. 整合核心变量分析模块（模块08）的结果，在项目总结报告中增加核心变量横截面关联分析摘要。
    8. 检查模型文件和标准化器完整性。
    9. 生成项目总结报告（project_summary.txt）和项目完成标志文件（project_completion.txt）。

与横截面版的主要区别：
    - 结局变量为 IS_HIT_2026，泄漏检测报告列名相应调整。
    - 报告文字描述改用“2026年是否再次中招”等队列术语。
    - 修正了 generate_data_leakage_summary 中对列名的硬编码问题，改为动态匹配。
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
import matplotlib.pyplot as plt
from math import pi

# 导入配置和工具函数
try:
    from config import (
        OUTPUT_BASE, setup_environment, FEATURES_TO_EXCLUDE,
        CORE_VAR_OUTPUT_SUBDIR, DO_CORE_VARIABLES_ANALYSIS
    )
    from utils import setup_plotting, save_plot_data_text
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
        logging.FileHandler(os.path.join(LOG_DIR, "09_report_and_save.log"), encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


# ==================== 辅助函数 ====================
def auc_rating(auc):
    """根据AUC值返回评级"""
    if auc >= 0.9:
        return '优秀'
    elif auc >= 0.8:
        return '良好'
    elif auc >= 0.7:
        return '中等'
    elif auc >= 0.6:
        return '较差'
    else:
        return '极差'


def abscore_rating(abscore):
    """根据ABscore值返回评级"""
    if abscore >= 0.85:
        return '优秀'
    elif abscore >= 0.75:
        return '良好'
    elif abscore >= 0.65:
        return '中等'
    elif abscore >= 0.55:
        return '较差'
    else:
        return '极差'


def generate_data_leakage_summary(output_dir):
    """
    从泄漏检测目录读取结果，生成总结报告。
    修正：动态识别包含特征与结局变量相关系数的列名，避免硬编码 'Correlation_with_MULTI_HIT'。
    """
    leakage_dir = os.path.join(output_dir, "leakage_detection")
    summary_path = os.path.join(output_dir, "data_leakage_summary.txt")

    if not os.path.exists(leakage_dir):
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write("数据泄漏检测总结\n")
            f.write("=" * 60 + "\n")
            f.write("未找到泄漏检测目录，请确保模块1已运行并启用泄漏检测。\n")
        logger.warning("未找到泄漏检测目录，跳过详细泄漏总结。")
        return

    # 读取特征-结局相关系数
    corr_csv = os.path.join(leakage_dir, "feature_outcome_correlation.csv")
    if os.path.exists(corr_csv):
        corr_df = pd.read_csv(corr_csv)
        # 动态获取相关系数列名（列名可能是 'Correlation_with_IS_HIT_2026' 或 'Correlation_with_MULTI_HIT'）
        corr_col = [col for col in corr_df.columns if col.startswith('Correlation_with_')]
        if corr_col:
            corr_col = corr_col[0]  # 取第一个匹配的列
            # 按绝对值排序
            corr_df = corr_df.reindex(corr_df[corr_col].abs().sort_values(ascending=False).index)
            high_corr = corr_df[abs(corr_df[corr_col]) > 0.8]
        else:
            high_corr = pd.DataFrame()
            corr_col = None
    else:
        corr_df = pd.DataFrame()
        high_corr = pd.DataFrame()
        corr_col = None

    # 读取卡方检验结果
    crosstab_files = [f for f in os.listdir(leakage_dir) if f.startswith("crosstab_") and f.endswith(".txt")]

    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("数据泄漏检测总结报告（队列分析版）\n")
        f.write("=" * 70 + "\n")
        f.write(f"生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"结局变量: IS_HIT_2026 (2026年是否再次中招)\n")
        f.write(f"已排除的泄漏特征（配置）: {FEATURES_TO_EXCLUDE}\n\n")

        f.write("【特征-结局相关性分析】\n")
        f.write("-" * 50 + "\n")
        if corr_col and not corr_df.empty:
            f.write("Top 10 高相关特征（与 IS_HIT_2026）:\n")
            for _, row in corr_df.head(10).iterrows():
                corr_val = row[corr_col]
                p_val = row['p_value'] if 'p_value' in row else float('nan')
                flag = " ⚠️ 高度可疑泄漏" if abs(corr_val) > 0.8 else ""
                f.write(f"  {row['Feature']}: {corr_val:.4f} (p={p_val:.4e}){flag}\n")

            if not high_corr.empty:
                f.write("\n【警告】以下特征与结局相关性 > 0.8，强烈建议排除：\n")
                for _, row2 in high_corr.iterrows():
                    f.write(f"  - {row2['Feature']} (corr={row2[corr_col]:.4f})\n")
        else:
            f.write("未找到特征-结局相关系数文件或无法解析。\n")

        f.write("\n【分类变量卡方检验结果】\n")
        f.write("-" * 50 + "\n")
        if crosstab_files:
            for txt_file in crosstab_files[:10]:
                feat_name = txt_file.replace("crosstab_", "").replace(".txt", "")
                with open(os.path.join(leakage_dir, txt_file), 'r', encoding='utf-8') as cf:
                    lines = cf.readlines()
                    p_line = [l for l in lines if "卡方检验" in l]
                    if p_line:
                        f.write(f"{feat_name}: {p_line[0].strip()}\n")
        else:
            f.write("未找到卡方检验结果文件。\n")

        f.write("\n" + "=" * 70 + "\n")
        f.write("建议：如果存在高度相关特征（|corr|>0.8），请将其添加到 config.py 的 FEATURES_TO_EXCLUDE 列表中，\n")
        f.write("然后重新运行整个流程，以避免数据泄漏导致的虚假高性能。\n")

    logger.info(f"数据泄漏总结报告已保存至: {summary_path}")


def generate_radar_chart(metrics_df, output_dir):
    """生成模型性能雷达图（基于标准化后的多个指标）"""
    radar_metrics = ['AUC', 'AP', 'F1', 'Recall', 'Precision']
    available = [m for m in radar_metrics if m in metrics_df.columns]
    if len(available) < 3:
        logger.info("指标不足，跳过雷达图生成。")
        return

    df_plot = metrics_df[available].dropna(how='all')
    if df_plot.empty or len(df_plot) > 20:
        logger.info(f"模型数量 {len(df_plot)} 过多或为空，跳过雷达图生成。")
        return

    df_norm = df_plot.copy()
    for col in available:
        min_val = df_plot[col].min()
        max_val = df_plot[col].max()
        if max_val > min_val:
            df_norm[col] = (df_plot[col] - min_val) / (max_val - min_val)
        else:
            df_norm[col] = 0.5

    categories = available
    N = len(categories)
    angles = [n / float(N) * 2 * pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    for model_name in df_norm.index:
        values = df_norm.loc[model_name, categories].values.flatten().tolist()
        values += values[:1]
        ax.plot(angles, values, linewidth=1, linestyle='solid', label=model_name)
        ax.fill(angles, values, alpha=0.1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories)
    ax.set_ylim(0, 1)
    ax.set_title('模型性能雷达图（标准化后）', size=14)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    plt.tight_layout()

    radar_path = os.path.join(output_dir, "model_performance_radar.png")
    plt.savefig(radar_path, dpi=150)
    plt.close()
    logger.info(f"雷达图已保存至: {radar_path}")


def generate_key_metrics_comparison(metrics_df, output_dir):
    """生成关键指标对比表，高亮最佳模型"""
    key_metrics = ['AUC', 'AP', 'F1', 'Recall', 'Precision', 'Brier']
    available = [m for m in key_metrics if m in metrics_df.columns]
    if not available:
        return

    comp_df = metrics_df[available].copy()
    for col in available:
        if col == 'Brier':
            comp_df[f'{col}_Rank'] = comp_df[col].rank(ascending=True).astype(int)
        else:
            comp_df[f'{col}_Rank'] = comp_df[col].rank(ascending=False).astype(int)

    rank_cols = [f'{col}_Rank' for col in available]
    comp_df['Avg_Rank'] = comp_df[rank_cols].mean(axis=1)
    comp_df['Overall_Rank'] = comp_df['Avg_Rank'].rank().astype(int)
    comp_df = comp_df.sort_values('Overall_Rank')

    csv_path = os.path.join(output_dir, "key_metrics_comparison.csv")
    comp_df.to_csv(csv_path)
    logger.info(f"关键指标对比表已保存至: {csv_path}")

    txt_path = os.path.join(output_dir, "model_ranking_detailed.txt")
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write("模型性能详细排名（基于关键指标）队列分析版\n")
        f.write("=" * 70 + "\n")
        f.write(f"生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"结局变量: IS_HIT_2026\n")
        f.write(f"已排除泄漏特征: {FEATURES_TO_EXCLUDE}\n\n")
        f.write("排名越靠前（Overall_Rank越小）表示综合性能越好。\n")
        f.write("-" * 70 + "\n")
        for idx, (model, row) in enumerate(comp_df.iterrows(), 1):
            f.write(f"{idx}. {model} (综合排名 {row['Overall_Rank']})\n")
            for col in available:
                f.write(f"   {col}: {row[col]:.4f} (排名 {row[f'{col}_Rank']})\n")
            f.write("\n")
    logger.info(f"详细排名表已保存至: {txt_path}")


def integrate_core_variables_summary(output_dir, summary_lines):
    """读取核心变量分析模块的输出，将其关键发现添加到项目总结报告中。"""
    core_dir = os.path.join(output_dir, CORE_VAR_OUTPUT_SUBDIR)
    if not os.path.exists(core_dir):
        summary_lines.append("\n【核心变量分析】未找到核心变量分析结果目录，请确认模块08是否运行。")
        return

    # ... 保持原有整合逻辑，但更新文字描述，将“多次中招”相关改为“IS_HIT_2026” ...
    desc_stats_path = os.path.join(core_dir, "descriptive_stats.csv")
    chi2_summary_path = os.path.join(core_dir, "chi2_summary_IS_HIT_2026.csv")  # 主要关注2026结局
    corr_matrix_path = os.path.join(core_dir, "correlation_matrix.csv")
    cond_prob_t_max_path = os.path.join(core_dir, "cond_prob_T_MAX_TYPE_vs_IS_HIT_2026.csv")
    cond_prob_s_max_path = os.path.join(core_dir, "cond_prob_S_MAX_TYPE_vs_IS_HIT_2026.csv")

    summary_lines.append("\n【核心变量横截面关联分析摘要（队列版，结局: IS_HIT_2026）】")
    summary_lines.append("-" * 50)

    if os.path.exists(desc_stats_path):
        desc_df = pd.read_csv(desc_stats_path)
        multi_hit_pct = desc_df[(desc_df['变量'] == 'IS_HIT_2026') & (desc_df['水平'] == 'Y')]['占比(%)'].values
        if len(multi_hit_pct) > 0:
            summary_lines.append(f"样本2026年中招比例: {multi_hit_pct[0]:.2f}%")

    if os.path.exists(chi2_summary_path):
        chi2_df = pd.read_csv(chi2_summary_path)
        summary_lines.append("\n卡方检验结果（各变量与IS_HIT_2026的关联）:")
        for _, row in chi2_df.iterrows():
            summary_lines.append(f"  {row['变量']}: chi2={row['卡方值']:.2f}, p={row['p值']:.4e}, Cramér's V={row['Cramer_V']:.3f}")

    if os.path.exists(corr_matrix_path):
        corr_df = pd.read_csv(corr_matrix_path, index_col=0)
        summary_lines.append("\n核心变量间Spearman相关系数:")
        summary_lines.append(corr_df.to_string())

    if os.path.exists(cond_prob_t_max_path):
        cond_df = pd.read_csv(cond_prob_t_max_path)
        summary_lines.append("\n导师中招等级(T_MAX_TYPE)与2026年中招条件概率:")
        for _, row in cond_df.iterrows():
            summary_lines.append(f"  T_MAX_TYPE={row['T_MAX_TYPE']}: 概率={row['Probability']*100:.2f}%, 风险比={row['Risk_Ratio']:.3f}")

    if os.path.exists(cond_prob_s_max_path):
        cond_df = pd.read_csv(cond_prob_s_max_path)
        summary_lines.append("\n学生中招等级(S_MAX_TYPE)与2026年中招条件概率:")
        for _, row in cond_df.iterrows():
            summary_lines.append(f"  S_MAX_TYPE={row['S_MAX_TYPE']}: 概率={row['Probability']*100:.2f}%, 风险比={row['Risk_Ratio']:.3f}")

    summary_lines.append(f"\n更多可视化结果请查看目录: {core_dir}")


def generate_analysis_report(metrics_df, output_dir):
    """生成综合文本报告，并保存带评级的指标CSV"""
    df_rating = metrics_df.copy()
    df_rating['AUC_Rating'] = df_rating['AUC'].apply(auc_rating)
    if 'ABscore' in df_rating.columns:
        df_rating['ABscore_Rating'] = df_rating['ABscore'].apply(abscore_rating)

    lines = []
    lines.append("=" * 70)
    lines.append("钓鱼邮件中招风险预测模型综合评价分析报告（队列分析版，结局: IS_HIT_2026）")
    lines.append("=" * 70)
    lines.append(f"生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"已排除泄漏特征: {FEATURES_TO_EXCLUDE}")
    lines.append("")

    best_auc_model = df_rating['AUC'].idxmax()
    best_auc_value = df_rating.loc[best_auc_model, 'AUC']
    lines.append(f"最佳AUC模型: {best_auc_model} (AUC={best_auc_value:.4f})")

    if 'ABscore' in df_rating.columns:
        best_ab_model = df_rating['ABscore'].idxmax()
        best_ab_value = df_rating.loc[best_ab_model, 'ABscore']
        lines.append(f"最佳ABscore模型: {best_ab_model} (ABscore={best_ab_value:.4f})")

    lines.append("")
    lines.append("【各模型AUC评级】")
    for model in df_rating.index:
        lines.append(f"  {model}: AUC={df_rating.loc[model, 'AUC']:.4f} -> {df_rating.loc[model, 'AUC_Rating']}")

    if 'ABscore' in df_rating.columns:
        lines.append("【各模型ABscore评级】")
        for model in df_rating.index:
            lines.append(f"  {model}: ABscore={df_rating.loc[model, 'ABscore']:.4f} -> {df_rating.loc[model, 'ABscore_Rating']}")

    lines.append("")
    lines.append("=" * 70)

    report_path = os.path.join(output_dir, 'analysis_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))
    logger.info(f"分析报告已保存至: {report_path}")

    rating_csv_path = os.path.join(output_dir, 'evaluation_metrics_with_ratings.csv')
    df_rating.to_csv(rating_csv_path)
    logger.info(f"带评级的指标CSV已保存至: {rating_csv_path}")

    return df_rating


def save_feature_importance(results, feature_names, output_dir):
    """提取每个模型的特征重要性（前10），保存为CSV和汇总报告"""
    importance_data = []
    for name, data in results.items():
        if data.get('feature_importances') is not None:
            importances = data['feature_importances']
            indices = np.argsort(importances)[-10:][::-1]
            for i, idx in enumerate(indices):
                importance_data.append({
                    'Model': name,
                    'Rank': i + 1,
                    'Feature': feature_names[idx],
                    'Importance': importances[idx],
                    'Importance_Percentage': (importances[idx] / importances.sum()) * 100
                })

    if importance_data:
        df_imp = pd.DataFrame(importance_data)
        csv_path = os.path.join(output_dir, 'feature_importance_top10.csv')
        df_imp.to_csv(csv_path, index=False)
        logger.info(f"特征重要性（前10）已保存至: {csv_path}")
        generate_feature_importance_report(df_imp, feature_names, output_dir)
    else:
        logger.warning("没有找到任何模型的特征重要性，跳过保存。")


def generate_feature_importance_report(df_imp, feature_names, output_dir):
    """生成特征重要性汇总报告"""
    report_path = os.path.join(output_dir, 'feature_importance_summary.txt')
    feature_summary = df_imp.groupby('Feature').agg({
        'Importance': 'mean',
        'Importance_Percentage': 'mean',
        'Model': lambda x: ', '.join(sorted(set(x)))
    }).sort_values('Importance', ascending=False)

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("钓鱼邮件中招风险预测 - 特征重要性汇总报告（队列分析版）\n")
        f.write("=" * 70 + "\n")
        f.write(f"结局变量: IS_HIT_2026\n")
        f.write(f"生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"分析模型数量: {df_imp['Model'].nunique()}\n\n")
        for i, (feat, row) in enumerate(feature_summary.head(10).iterrows(), 1):
            f.write(f"{i}. {feat}:\n")
            f.write(f"   平均重要性: {row['Importance']:.4f} ({row['Importance_Percentage']:.1f}%)\n")
            f.write(f"   出现模型: {row['Model']}\n\n")
    logger.info(f"特征重要性汇总报告已保存至: {report_path}")


def generate_project_summary(metrics_df, output_dir):
    """生成项目总结报告（整合核心变量分析结果）"""
    summary_path = os.path.join(output_dir, "project_summary.txt")

    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("钓鱼邮件中招风险预测项目总结报告（队列分析版，结局: IS_HIT_2026）\n")
        f.write("=" * 70 + "\n")
        f.write(f"生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"已排除泄漏特征: {FEATURES_TO_EXCLUDE}\n\n")

        f.write("【项目概述】\n")
        f.write("-" * 70 + "\n")
        f.write("项目目标: 基于2023-2025年历史数据，构建机器学习模型预测研究生2026年再次中招钓鱼邮件的风险\n")
        f.write("结局变量: IS_HIT_2026（2026年是否再次中招）\n")
        f.write("特征变量: 学生背景（8个）+ 学生自身中招行为（2个）+ 导师中招行为（2个），共12个原始特征\n")
        f.write("分析方法: 队列研究设计，结合预测建模、可解释性分析、因果推断与核心变量深度分析\n\n")

        f.write("【技术路线】\n")
        f.write("-" * 70 + "\n")
        f.write("1. 数据预处理: 特征编码、0值处理、交互特征生成、缺失值填补、标准化\n")
        f.write("2. 模型训练: 12种机器学习模型超参数优化\n")
        f.write("3. 模型评估: 测试集性能评估、ABscore计算\n")
        f.write("4. 集成模型: 加权软投票集成\n")
        f.write("5. 可解释性: SHAP特征重要性分析\n")
        f.write("6. 因果推断: Double Machine Learning因果效应估计 + 中介效应分析\n")
        f.write("7. 阈值优化: 5种最优阈值选择策略 + Bootstrap置信区间\n")
        f.write("8. 核心变量分析: 七变量横截面关联深度挖掘、三阶段桑基图\n")
        f.write("9. 报告生成: 综合性能分析与特征重要性报告\n")
        f.write("10. Web部署: 一键式预测服务\n\n")

        f.write("【模型性能总结】\n")
        f.write("-" * 70 + "\n")
        f.write(f"评估模型总数: {len(metrics_df)}\n")
        f.write(f"AUC均值: {metrics_df['AUC'].mean():.4f}\n")
        f.write(f"AUC范围: [{metrics_df['AUC'].min():.4f}, {metrics_df['AUC'].max():.4f}]\n")

        if 'ABscore' in metrics_df.columns:
            f.write(f"ABscore均值: {metrics_df['ABscore'].mean():.4f}\n")
            f.write(f"ABscore范围: [{metrics_df['ABscore'].min():.4f}, {metrics_df['ABscore'].max():.4f}]\n")

        # 整合核心变量分析结果
        summary_lines = []
        if DO_CORE_VARIABLES_ANALYSIS:
            integrate_core_variables_summary(output_dir, summary_lines)
            f.write("\n".join(summary_lines))
            f.write("\n\n")

        f.write("【应用建议】\n")
        f.write("-" * 70 + "\n")
        f.write("1. 模型部署: 推荐使用最佳模型进行实际预测\n")
        f.write("2. 阈值选择: 根据具体应用场景选择合适阈值\n")
        f.write("3. 干预措施: 基于特征重要性结果制定针对性干预方案\n")
        f.write("4. 持续优化: 定期更新数据和模型，保持预测准确性\n")
        f.write("5. 风险教育: 结合模型结果开展网络安全教育\n\n")
        f.write("=" * 70 + "\n")

    logger.info(f"项目总结报告已保存至: {summary_path}")


# ==================== 主函数 ====================
def main():
    start_time = time.time()
    logger.info("=" * 70)
    logger.info("模块9：综合报告生成与结果归档（队列分析版）开始运行")
    logger.info("=" * 70)

    setup_environment()
    setup_plotting()

    os.makedirs(OUTPUT_BASE, exist_ok=True)

    # 1. 检查文件完整性
    logger.info("检查文件完整性...")
    required_files = [
        "X_train.joblib", "X_test.joblib",
        "y_train.pkl", "y_test.pkl",
        "scaler.joblib", "feature_names.pkl",
        "metrics_final.csv", "results.pkl"
    ]
    missing_files = [f for f in required_files if not os.path.exists(os.path.join(OUTPUT_BASE, f))]
    if missing_files:
        logger.warning(f"以下文件缺失: {missing_files}，但将继续生成报告。")
    else:
        logger.info("所有核心文件完整。")

    # 2. 加载最终指标表
    metrics_path = os.path.join(OUTPUT_BASE, "metrics_final.csv")
    if not os.path.exists(metrics_path):
        logger.error(f"未找到最终指标表: {metrics_path}，请先运行模块4。")
        sys.exit(1)
    metrics_df = pd.read_csv(metrics_path, index_col=0)
    logger.info(f"加载指标表，共 {len(metrics_df)} 个模型。")

    # 3. 加载结果字典和特征名
    results_path = os.path.join(OUTPUT_BASE, "results.pkl")
    results = None
    if os.path.exists(results_path):
        with open(results_path, "rb") as f:
            results = pickle.load(f)
        logger.info("已加载结果字典 results.pkl")

    feature_names_path = os.path.join(OUTPUT_BASE, "feature_names.pkl")
    feature_names = None
    if os.path.exists(feature_names_path):
        with open(feature_names_path, "rb") as f:
            feature_names = pickle.load(f)
        logger.info(f"已加载特征名，共 {len(feature_names)} 个特征。")

    # 4. 生成综合分析报告和带评级CSV
    logger.info("生成综合分析报告...")
    df_rating = generate_analysis_report(metrics_df, OUTPUT_BASE)

    # 5. 提取特征重要性
    if results is not None and feature_names is not None:
        logger.info("提取特征重要性...")
        save_feature_importance(results, feature_names, OUTPUT_BASE)

    # 6. 生成数据泄漏总结报告
    logger.info("生成数据泄漏总结报告...")
    generate_data_leakage_summary(OUTPUT_BASE)

    # 7. 生成关键指标对比表
    logger.info("生成关键指标对比表...")
    generate_key_metrics_comparison(metrics_df, OUTPUT_BASE)

    # 8. 生成雷达图
    logger.info("生成模型性能雷达图...")
    generate_radar_chart(metrics_df, OUTPUT_BASE)

    # 9. 检查模型文件和标准化器
    models_dir = os.path.join(OUTPUT_BASE, "models")
    if os.path.exists(models_dir):
        model_files = [f for f in os.listdir(models_dir) if f.endswith('.joblib')]
        logger.info(f"模型目录存在，包含 {len(model_files)} 个模型文件。")

    # 10. 生成项目总结报告
    generate_project_summary(metrics_df, OUTPUT_BASE)

    # 11. 生成完成标志
    completion_path = os.path.join(OUTPUT_BASE, "project_completion.txt")
    with open(completion_path, 'w', encoding='utf-8') as f:
        f.write("钓鱼邮件中招风险预测项目完成报告（队列分析版）\n")
        f.write("=" * 60 + "\n")
        f.write(f"完成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"结局变量: IS_HIT_2026\n")
        f.write(f"输出目录: {OUTPUT_BASE}\n")
        f.write(f"评估模型数量: {len(metrics_df)}\n")
        f.write(f"已排除泄漏特征: {FEATURES_TO_EXCLUDE}\n")

        if 'ABscore' in metrics_df.columns and not metrics_df['ABscore'].isna().all():
            best_model = metrics_df['ABscore'].idxmax()
            best_score = metrics_df.loc[best_model, 'ABscore']
            f.write(f"最佳模型（ABscore）: {best_model} (ABscore={best_score:.4f})\n")
        else:
            best_model = metrics_df['AUC'].idxmax()
            best_score = metrics_df.loc[best_model, 'AUC']
            f.write(f"最佳模型（AUC）: {best_model} (AUC={best_score:.4f})\n")

    logger.info(f"项目完成报告已保存至: {completion_path}")

    end_time = time.time()
    elapsed = end_time - start_time
    logger.info(f"模块9运行结束，耗时 {elapsed:.2f} 秒 ({elapsed/60:.2f} 分钟)")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()