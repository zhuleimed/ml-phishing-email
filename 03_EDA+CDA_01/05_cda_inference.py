#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模块5：验证性数据分析（CDA）—— 统计推断与假设检验
================================================================================
功能概述：
    本模块基于预设的研究问题，对研究生钓鱼邮件中招数据集进行验证性统计分析。
    主要回答以下问题：
        1. 各分类特征（学科、学院、学生类别等）与结局变量（MULTI_HIT）是否存在显著关联？
        2. 各数值特征（中招年份、中招等级等）与结局变量是否存在显著相关？
        3. 不同风险等级下，核心行为特征的分布差异是否显著？
    分析内容包括：
        - 分类特征与 MULTI_HIT 的卡方检验，输出 p 值、Cramér's V 效应量
        - 数值特征与 MULTI_HIT 的点双列相关检验，输出相关系数、p 值、置信区间
        - 多组比较（如不同风险等级下 S_HIT_YEARS 的 Kruskal-Wallis 检验）
        - 事后两两比较（Dunn 检验）
        - 效应量排序可视化（森林图、条形图）
        - 综合统计推断报告

输入文件：
    - ./input/risk_data_example_01.csv （实际路径由 config_eda.CSV_PATH 指定）

输出文件（均保存在 OUTPUT_BASE/05_cda_results/ 目录下）：
    - chi_square_results.csv                  : 所有分类特征的卡方检验结果汇总
    - point_biserial_results.csv              : 所有数值特征的点双列相关结果汇总
    - kruskal_wallis_results.csv              : 多组比较的 Kruskal-Wallis 检验结果
    - dunn_posthoc_results.csv                : Dunn 事后检验结果
    - effect_size_forest_plot.png             : 效应量森林图（Cramér's V 与点双列相关）
    - chi_square_heatmap.png                  : 分类特征卡方检验 -log10(p) 热力图
    - correlation_barplot.png                 : 点双列相关系数条形图（带置信区间）
    - cda_inference_report.txt                : 验证性数据分析综合报告

依赖模块：
    - config_eda : 全局配置（路径、变量类型、显著性水平等）
    - utils_eda  : 公共工具函数（统计检验、数据编码、绘图保存）

运行方式：
    python 05_cda_inference.py

版本：V1.0
创建日期：2026-04-14
================================================================================
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import chi2_contingency, pointbiserialr, kruskal, mannwhitneyu
from statsmodels.stats.multitest import multipletests
from datetime import datetime


# 尝试导入 Dunn 事后检验（可选）
try:
    from scikit_posthocs import posthoc_dunn
    DUNN_AVAILABLE = True
except ImportError:
    DUNN_AVAILABLE = False
    print("警告：scikit-posthocs 未安装，Dunn 事后检验将跳过。可通过 pip install scikit-posthocs 安装。")

# 导入配置和工具函数
try:
    from config_eda import (
        CSV_PATH, OUTPUT_BASE, RANDOM_STATE, FIGURE_DPI, SIGNIFICANCE_LEVEL,
        VAR_TYPES, ORDINAL_MAPPINGS, BINARY_MAPPING,
        get_numeric_variables, get_categorical_variables,
        TARGET_VARIABLE, RISK_VARIABLE, BEHAVIOR_VARIABLES, SHOW_EXACT_P_VALUE
    )
    from utils_eda import (
        setup_logging, setup_plotting_environment,
        load_and_validate_data, create_output_subdirs,
        save_figure, save_dataframe_with_description,
        cramers_v, chi_square_test, point_biserial_correlation,
        format_p_value, logger as utils_logger
    )
except ImportError as e:
    print(f"错误：无法导入配置或工具模块。请确保 config_eda.py 和 utils_eda.py 在同一目录。详细错误: {e}")
    sys.exit(1)

# ==================== 模块日志配置 ====================
logger = setup_logging('05_cda_inference')


# ==================== 卡方检验汇总 ====================
def perform_all_chi_square_tests(df, categorical_cols, target_col, output_dir):
    """
    对所有分类特征与目标变量执行卡方检验，计算 Cramér's V，并保存结果。

    参数：
        df : pd.DataFrame, 数据框
        categorical_cols : list, 分类型列名列表
        target_col : str, 目标变量列名
        output_dir : str, 输出目录

    返回：
        results_df : pd.DataFrame, 卡方检验结果汇总表
    """
    logger.info("执行分类特征与目标变量的卡方检验...")
    results = []
    for col in categorical_cols:
        res = chi_square_test(df, col, target_col)
        results.append({
            '特征': col,
            '卡方值': res['chi2'],
            '自由度': res['dof'],
            'p值': res['p_value'],
            'Cramér_V': res['cramers_v'],
            '样本量': res['n'],
            '显著性': '显著' if res['p_value'] < SIGNIFICANCE_LEVEL else '不显著'
        })
    results_df = pd.DataFrame(results).dropna(subset=['卡方值'])
    if not results_df.empty:
        results_df = results_df.sort_values('Cramér_V', ascending=False)
        chi2_csv = os.path.join(output_dir, 'chi_square_results.csv')
        results_df.to_csv(chi2_csv, index=False, encoding='utf-8-sig')
        logger.info(f"  卡方检验结果已保存: {chi2_csv}")

        # 绘制 -log10(p) 热力图（显示关联强度）
        if len(results_df) > 1:
            plot_chi_square_heatmap(results_df, output_dir)

    return results_df


def plot_chi_square_heatmap(results_df, output_dir):
    """绘制卡方检验显著性热力图（基于 -log10(p)）"""
    df_plot = results_df.copy()
    df_plot['-log10(p)'] = -np.log10(df_plot['p值'].clip(lower=1e-10))
    df_plot = df_plot.sort_values('-log10(p)', ascending=False)
    
    plt.figure(figsize=(10, max(6, len(df_plot) * 0.4)))
    bars = plt.barh(df_plot['特征'], df_plot['-log10(p)'], color='skyblue', edgecolor='black')
    plt.xlabel('-log10(p 值)')
    plt.title('分类特征与目标变量的卡方检验显著性')
    # 添加显著性星号标注
    for i, (_, row) in enumerate(df_plot.iterrows()):
        p = row['p值']
        if p < 0.001:
            sig = '***'
        elif p < 0.01:
            sig = '**'
        elif p < 0.05:
            sig = '*'
        else:
            sig = 'ns'
        plt.text(row['-log10(p)'] + 0.1, i, sig, va='center', fontsize=12)
    # 添加参考线 (alpha=0.05 对应 -log10(0.05)=1.3)
    plt.axvline(x=-np.log10(0.05), color='red', linestyle='--', alpha=0.7, label='p=0.05')
    plt.legend()
    plt.tight_layout()
    heatmap_path = os.path.join(output_dir, 'chi_square_heatmap.png')
    save_figure(plt.gcf(), heatmap_path, dpi=FIGURE_DPI)
    logger.info(f"  卡方检验热力图已保存: {heatmap_path}")


# ==================== 点双列相关汇总 ====================
def perform_all_point_biserial_tests(df, numeric_cols, target_col, output_dir):
    """
    对所有数值特征与目标变量执行点双列相关检验，并计算置信区间。

    参数：
        df : pd.DataFrame, 数据框
        numeric_cols : list, 数值型列名列表
        target_col : str, 目标变量列名
        output_dir : str, 输出目录

    返回：
        results_df : pd.DataFrame, 点双列相关结果汇总表
    """
    logger.info("执行数值特征与目标变量的点双列相关检验...")
    results = []
    for col in numeric_cols:
        res = point_biserial_correlation(df, col, target_col)
        # 计算相关系数的 95% 置信区间（基于 Fisher z 变换）
        r = res['correlation']
        n = res['n']
        if not np.isnan(r) and n > 3:
            # Fisher z 变换
            z = np.arctanh(r)
            se = 1 / np.sqrt(n - 3)
            z_ci_low = z - stats.norm.ppf(0.975) * se
            z_ci_high = z + stats.norm.ppf(0.975) * se
            ci_low = np.tanh(z_ci_low)
            ci_high = np.tanh(z_ci_high)
        else:
            ci_low, ci_high = np.nan, np.nan
        results.append({
            '特征': col,
            '相关系数': r,
            '95%_CI_下限': ci_low,
            '95%_CI_上限': ci_high,
            'p值': res['p_value'],
            '样本量': n,
            '显著性': '显著' if res['p_value'] < SIGNIFICANCE_LEVEL else '不显著'
        })
    results_df = pd.DataFrame(results).dropna(subset=['相关系数'])
    if not results_df.empty:
        results_df = results_df.sort_values('相关系数', key=abs, ascending=False)
        pb_csv = os.path.join(output_dir, 'point_biserial_results.csv')
        results_df.to_csv(pb_csv, index=False, encoding='utf-8-sig')
        logger.info(f"  点双列相关结果已保存: {pb_csv}")

        # 绘制带置信区间的条形图
        plot_point_biserial_with_ci(results_df, output_dir)

    return results_df


def plot_point_biserial_with_ci(results_df, output_dir):
    """绘制点双列相关系数条形图（带 95% 置信区间）"""
    df_plot = results_df.head(20).copy()  # 最多显示20个特征
    df_plot = df_plot.iloc[::-1]  # 反转顺序，使最大的在上面
    
    fig, ax = plt.subplots(figsize=(10, max(6, len(df_plot) * 0.4)))
    y_pos = np.arange(len(df_plot))
    colors = ['red' if c > 0 else 'blue' for c in df_plot['相关系数']]
    bars = ax.barh(y_pos, df_plot['相关系数'], color=colors, alpha=0.7)
    
    # 添加误差线（置信区间）
    errors = np.array([
        df_plot['相关系数'] - df_plot['95%_CI_下限'],
        df_plot['95%_CI_上限'] - df_plot['相关系数']
    ])
    ax.errorbar(df_plot['相关系数'], y_pos, xerr=errors, fmt='none', 
                ecolor='black', capsize=3, alpha=0.6)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_plot['特征'])
    ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
    ax.set_xlabel('点双列相关系数')
    ax.set_title('数值特征与目标变量的点双列相关 (带 95% CI)')
    
    # 添加显著性标注
    for i, (_, row) in enumerate(df_plot.iterrows()):
        p = row['p值']
        if p < 0.001:
            sig = '***'
        elif p < 0.01:
            sig = '**'
        elif p < 0.05:
            sig = '*'
        else:
            sig = ''
        if sig:
            ax.text(row['相关系数'] + (0.02 if row['相关系数'] >= 0 else -0.06),
                    i, sig, va='center', fontsize=11)
    plt.tight_layout()
    bar_path = os.path.join(output_dir, 'correlation_barplot.png')
    save_figure(fig, bar_path, dpi=FIGURE_DPI)
    logger.info(f"  点双列相关条形图已保存: {bar_path}")


# ==================== 多组比较：Kruskal-Wallis 检验 ====================
def perform_kruskal_wallis_tests(df, numeric_cols, group_col, output_dir):
    """
    对每个数值特征在不同分组（如风险等级）下的分布进行 Kruskal-Wallis 检验。

    参数：
        df : pd.DataFrame, 数据框
        numeric_cols : list, 数值型列名列表
        group_col : str, 分组变量列名（如 RISK_VARIABLE）
        output_dir : str, 输出目录

    返回：
        results_df : pd.DataFrame, Kruskal-Wallis 检验结果汇总表
    """
    if group_col not in df.columns:
        logger.warning(f"分组变量 {group_col} 不存在，跳过多组比较。")
        return pd.DataFrame()

    logger.info(f"执行数值特征在不同 {group_col} 水平下的 Kruskal-Wallis 检验...")
    results = []
    for col in numeric_cols:
        # 按分组提取数据
        groups = [group[col].dropna().values for name, group in df.groupby(group_col) if len(group) > 0]
        if len(groups) < 2:
            continue
        h_stat, p_val = kruskal(*groups)
        results.append({
            '特征': col,
            'H统计量': h_stat,
            'p值': p_val,
            '显著性': '显著' if p_val < SIGNIFICANCE_LEVEL else '不显著',
            '组数': len(groups)
        })
    results_df = pd.DataFrame(results)
    if not results_df.empty:
        results_df = results_df.sort_values('p值')
        kw_csv = os.path.join(output_dir, 'kruskal_wallis_results.csv')
        results_df.to_csv(kw_csv, index=False, encoding='utf-8-sig')
        logger.info(f"  Kruskal-Wallis 检验结果已保存: {kw_csv}")

    return results_df


# ==================== 事后两两比较：Dunn 检验 ====================
def perform_dunn_posthoc(df, numeric_cols, group_col, output_dir):
    """
    对 Kruskal-Wallis 检验显著的特征，执行 Dunn 事后两两比较。

    参数：
        df : pd.DataFrame, 数据框
        numeric_cols : list, 数值型列名列表
        group_col : str, 分组变量列名
        output_dir : str, 输出目录
    """
    if not DUNN_AVAILABLE:
        logger.warning("scikit-posthocs 未安装，跳过 Dunn 事后检验。")
        return

    if group_col not in df.columns:
        return

    logger.info(f"执行 Dunn 事后检验...")
    all_posthoc_results = []
    for col in numeric_cols:
        # 执行 Kruskal-Wallis 预检验
        groups = [group[col].dropna().values for name, group in df.groupby(group_col) if len(group) > 0]
        if len(groups) < 2:
            continue
        _, p_kw = kruskal(*groups)
        if p_kw >= SIGNIFICANCE_LEVEL:
            continue  # 不显著则跳过

        # Dunn 检验
        try:
            dunn_result = posthoc_dunn(df, val_col=col, group_col=group_col, p_adjust='bonferroni')
            # 将矩阵转换为长格式
            for i, row_name in enumerate(dunn_result.index):
                for j, col_name in enumerate(dunn_result.columns):
                    if i < j:
                        all_posthoc_results.append({
                            '特征': col,
                            '组1': row_name,
                            '组2': col_name,
                            '调整后p值': dunn_result.iloc[i, j]
                        })
        except Exception as e:
            logger.warning(f"  {col} 的 Dunn 检验失败: {e}")

    if all_posthoc_results:
        posthoc_df = pd.DataFrame(all_posthoc_results)
        posthoc_df['显著性'] = posthoc_df['调整后p值'].apply(
            lambda p: '显著' if p < SIGNIFICANCE_LEVEL else '不显著'
        )
        posthoc_csv = os.path.join(output_dir, 'dunn_posthoc_results.csv')
        posthoc_df.to_csv(posthoc_csv, index=False, encoding='utf-8-sig')
        logger.info(f"  Dunn 事后检验结果已保存: {posthoc_csv}")


# ==================== 效应量森林图 ====================
def plot_effect_size_forest(chi2_df, pb_df, output_dir):
    """
    将卡方检验的 Cramér's V 和点双列相关系数整合为森林图样式。

    参数：
        chi2_df : pd.DataFrame, 卡方检验结果表
        pb_df : pd.DataFrame, 点双列相关结果表
        output_dir : str, 输出目录
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 10))
    
    # 左侧：Cramér's V
    if not chi2_df.empty:
        df_cramer = chi2_df.dropna(subset=['Cramér_V']).sort_values('Cramér_V', ascending=False).head(15)
        y_pos = np.arange(len(df_cramer))
        axes[0].barh(y_pos, df_cramer['Cramér_V'], color='steelblue', alpha=0.7)
        axes[0].set_yticks(y_pos)
        axes[0].set_yticklabels(df_cramer['特征'])
        axes[0].set_xlabel("Cramér's V")
        axes[0].set_title("分类特征效应量 (Cramér's V)")
        # 添加参考线
        axes[0].axvline(x=0.1, color='gray', linestyle='--', alpha=0.5, label='小效应')
        axes[0].axvline(x=0.3, color='gray', linestyle='--', alpha=0.5, label='中效应')
        axes[0].axvline(x=0.5, color='gray', linestyle='--', alpha=0.5, label='大效应')
        axes[0].legend(loc='lower right')
    
    # 右侧：点双列相关
    if not pb_df.empty:
        df_pb = pb_df.dropna(subset=['相关系数']).sort_values('相关系数', key=abs, ascending=False).head(15)
        y_pos = np.arange(len(df_pb))
        colors = ['red' if c > 0 else 'blue' for c in df_pb['相关系数']]
        axes[1].barh(y_pos, df_pb['相关系数'], color=colors, alpha=0.7)
        # 添加置信区间
        errors = np.array([
            df_pb['相关系数'] - df_pb['95%_CI_下限'],
            df_pb['95%_CI_上限'] - df_pb['相关系数']
        ])
        axes[1].errorbar(df_pb['相关系数'], y_pos, xerr=errors, fmt='none',
                         ecolor='black', capsize=3, alpha=0.6)
        axes[1].set_yticks(y_pos)
        axes[1].set_yticklabels(df_pb['特征'])
        axes[1].axvline(x=0, color='black', linestyle='-', linewidth=0.8)
        axes[1].set_xlabel('点双列相关系数')
        axes[1].set_title('数值特征效应量 (点双列相关, 95% CI)')
    
    plt.suptitle('效应量森林图', fontsize=14)
    plt.tight_layout()
    forest_path = os.path.join(output_dir, 'effect_size_forest_plot.png')
    save_figure(fig, forest_path, dpi=FIGURE_DPI)
    logger.info(f"  效应量森林图已保存: {forest_path}")


# ==================== 生成 CDA 综合报告 ====================
def generate_cda_report(output_dir, chi2_df, pb_df, kw_df):
    """
    整合所有统计推断结果，生成综合验证性数据分析报告。

    参数：
        output_dir : str, 输出目录
        chi2_df : pd.DataFrame, 卡方检验结果
        pb_df : pd.DataFrame, 点双列相关结果
        kw_df : pd.DataFrame, Kruskal-Wallis 结果
    """
    report_path = os.path.join(output_dir, 'cda_inference_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("研究生钓鱼邮件中招数据集 - 验证性数据分析（CDA）统计推断报告\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"显著性水平 α = {SIGNIFICANCE_LEVEL}\n")
        f.write("=" * 80 + "\n\n")

        # 1. 卡方检验摘要
        f.write("【一、分类特征与多次中招（MULTI_HIT）的关联性检验】\n")
        f.write("-" * 60 + "\n")
        if not chi2_df.empty:
            sig_chi2 = chi2_df[chi2_df['显著性'] == '显著']
            f.write(f"检验特征总数: {len(chi2_df)}，显著特征数: {len(sig_chi2)}\n")
            f.write("\n显著特征列表（按效应量排序）:\n")
            for _, row in sig_chi2.iterrows():
                p_str = format_p_value(row['p值'], exact=SHOW_EXACT_P_VALUE)
                f.write(f"  {row['特征']}: χ²={row['卡方值']:.2f}, p={p_str}, V={row['Cramér_V']:.3f}\n")
        else:
            f.write("无有效卡方检验结果。\n")
        f.write("\n")

        # 2. 点双列相关摘要
        f.write("【二、数值特征与多次中招的相关性检验】\n")
        f.write("-" * 60 + "\n")
        if not pb_df.empty:
            sig_pb = pb_df[pb_df['显著性'] == '显著']
            f.write(f"检验特征总数: {len(pb_df)}，显著特征数: {len(sig_pb)}\n")
            f.write("\n显著特征列表（按相关系数绝对值排序）:\n")
            for _, row in sig_pb.iterrows():
                p_str = format_p_value(row['p值'], exact=SHOW_EXACT_P_VALUE)
                f.write(f"  {row['特征']}: r={row['相关系数']:.3f} (95% CI: [{row['95%_CI_下限']:.3f}, {row['95%_CI_上限']:.3f}]), p={p_str}\n")
        else:
            f.write("无有效点双列相关结果。\n")
        f.write("\n")

        # 3. 多组比较摘要
        f.write(f"【三、不同风险等级（{RISK_VARIABLE}）下数值特征的分布差异】\n")
        f.write("-" * 60 + "\n")
        if not kw_df.empty:
            sig_kw = kw_df[kw_df['显著性'] == '显著']
            f.write(f"检验特征总数: {len(kw_df)}，显著特征数: {len(sig_kw)}\n")
            f.write("\n显著特征列表（按 p 值排序）:\n")
            for _, row in sig_kw.iterrows():
                p_str = format_p_value(row['p值'], exact=SHOW_EXACT_P_VALUE)
                f.write(f"  {row['特征']}: H={row['H统计量']:.2f}, p={p_str}\n")
        else:
            f.write("无有效 Kruskal-Wallis 检验结果。\n")
        f.write("\n")

        f.write("=" * 80 + "\n")
        f.write("注：p 值标注 * p<0.05, ** p<0.01, *** p<0.001\n")
        f.write("详细数据请查看同目录下的 CSV 文件。\n")

    logger.info(f"CDA 综合报告已保存至: {report_path}")


# ==================== 主函数 ====================
def main():
    """模块5主执行函数"""
    start_time = time.time()
    logger.info("=" * 80)
    logger.info("模块5：验证性数据分析（CDA）- 开始运行")
    logger.info("=" * 80)

    # 1. 设置绘图环境
    setup_plotting_environment()

    # 2. 创建输出子目录
    subdirs = create_output_subdirs()
    output_dir = subdirs['cda']
    logger.info(f"输出目录: {output_dir}")

    # 3. 加载数据
    try:
        df, var_types = load_and_validate_data(CSV_PATH)
    except Exception as e:
        logger.error(f"数据加载失败: {e}")
        sys.exit(1)

    logger.info(f"数据加载成功。形状: {df.shape}")

    # 4. 获取特征列表
    numeric_cols = get_numeric_variables()
    numeric_cols = [c for c in numeric_cols if c in df.columns]
    categorical_cols = get_categorical_variables()
    categorical_cols = [c for c in categorical_cols if c in df.columns]

    target_col = TARGET_VARIABLE
    if target_col not in df.columns:
        logger.error(f"目标变量 {target_col} 不在数据集中，无法继续。")
        sys.exit(1)

    # 5. 执行卡方检验（分类特征 vs 目标）
    chi2_results = perform_all_chi_square_tests(df, categorical_cols, target_col, output_dir)

    # 6. 执行点双列相关（数值特征 vs 目标）
    pb_results = perform_all_point_biserial_tests(df, numeric_cols, target_col, output_dir)

    # 7. 多组比较（数值特征在不同风险等级下的差异）
    risk_col = RISK_VARIABLE
    if risk_col in df.columns:
        kw_results = perform_kruskal_wallis_tests(df, numeric_cols, risk_col, output_dir)
        if DUNN_AVAILABLE:
            perform_dunn_posthoc(df, numeric_cols, risk_col, output_dir)
    else:
        kw_results = pd.DataFrame()

    # 8. 绘制效应量森林图
    if not chi2_results.empty or not pb_results.empty:
        plot_effect_size_forest(chi2_results, pb_results, output_dir)

    # 9. 生成 CDA 综合报告
    generate_cda_report(output_dir, chi2_results, pb_results, kw_results)

    # 10. 运行完成
    end_time = time.time()
    elapsed = end_time - start_time
    logger.info(f"模块5运行完成，总耗时: {elapsed:.2f} 秒 ({elapsed/60:.2f} 分钟)")
    logger.info("=" * 80)

    # 11. 写入完成标志文件
    done_file = os.path.join(subdirs['log'], "05_cda_inference.done")
    with open(done_file, 'w', encoding='utf-8') as f:
        f.write(f"完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"卡方检验特征数: {len(chi2_results)}\n")
        f.write(f"点双列相关特征数: {len(pb_results)}\n")

    logger.info(f"完成标志文件已创建: {done_file}")

    return 0


# ==================== 脚本入口 ====================
if __name__ == "__main__":
    sys.exit(main())