#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模块2：单变量探索性分析（EDA）（修正版 V1.2）
================================================================================
功能概述：
    本模块对数据集中的每个特征进行单独的可视化探索，生成分布图和描述性统计。
    根据变量类型（数值型、二值型、有序分类、无序分类），自动选择合适的可视化方案。
    修正说明：
        - V1.1：修复对二值变量错误调用数值分布图的问题。
        - V1.2：修复 plot_target_distribution 中 bar.get_label() 返回 '_nolegend_' 导致的 KeyError。

输入文件：
    - ./input/risk_data_example_01.csv

输出文件（均保存在 OUTPUT_BASE/02_univariate_plots/ 目录下）：
    - {feature_name}_distribution.png          : 每个特征的复合分布图
    - MULTI_HIT_distribution.png               : 结局变量分布图（分类）
    - RISK_LEVEL_distribution.png              : 风险等级分布图
    - univariate_analysis_summary.txt          : 单变量分析摘要报告

依赖模块：
    - config_eda : 全局配置
    - utils_eda  : 公共工具函数

版本：V1.2
创建日期：2026-04-14
最后修改：2026-04-14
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
from datetime import datetime



try:
    from config_eda import (
        CSV_PATH, OUTPUT_BASE, FIGURE_DPI, DEFAULT_FIGSIZE,
        VAR_TYPES, ORDINAL_MAPPINGS, BINARY_MAPPING,
        get_numeric_variables, get_categorical_variables,
        TARGET_VARIABLE, RISK_VARIABLE, BEHAVIOR_VARIABLES,
        MAX_CATEGORIES_FOR_LABEL
    )
    from utils_eda import (
        setup_logging, setup_plotting_environment,
        load_and_validate_data, create_output_subdirs,
        save_figure, get_sorted_categories
    )
except ImportError as e:
    print(f"错误：无法导入配置或工具模块。请确保 config_eda.py 和 utils_eda.py 在同一目录。详细错误: {e}")
    sys.exit(1)

logger = setup_logging('02_univariate_eda')


# ==================== 数值型特征复合图（仅用于纯数值列） ====================
def plot_numeric_distribution(feature_name, data, output_dir, figsize=(16, 10)):
    """
    为纯数值型特征绘制 2x3 复合分布图。
    注意：此函数不适用于 binary 类型，binary 应使用分类分布图。

    参数：
        feature_name : str, 特征名称
        data : pd.Series, 特征数据（应已转换为数值）
        output_dir : str, 输出目录
        figsize : tuple, 图形尺寸
    """
    # 安全转换为数值，并去除缺失值
    x = pd.to_numeric(data, errors='coerce').dropna().values
    if len(x) == 0:
        logger.warning(f"特征 {feature_name} 无有效数值数据，跳过绘图。")
        return

    fig, axes = plt.subplots(2, 3, figsize=figsize)
    axes = axes.flatten()

    # 1. 直方图 + KDE
    ax = axes[0]
    ax.hist(x, bins=30, density=True, alpha=0.6, color='steelblue', edgecolor='black', linewidth=0.5)
    sns.kdeplot(x, ax=ax, color='darkred', linewidth=2, label='KDE')
    mean_val = np.mean(x)
    median_val = np.median(x)
    ax.axvline(mean_val, color='green', linestyle='--', linewidth=1.5, label=f'均值: {mean_val:.3f}')
    ax.axvline(median_val, color='orange', linestyle='--', linewidth=1.5, label=f'中位数: {median_val:.3f}')
    ax.set_xlabel(feature_name)
    ax.set_ylabel('密度')
    ax.set_title('直方图 + 密度曲线')
    ax.legend(loc='best', fontsize=8)

    # 2. 水平箱线图
    ax = axes[1]
    ax.boxplot(x, vert=False, patch_artist=True, widths=0.6,
               boxprops=dict(facecolor='lightblue', alpha=0.7),
               medianprops=dict(color='red', linewidth=2),
               whiskerprops=dict(linewidth=1.5),
               capprops=dict(linewidth=1.5),
               flierprops=dict(marker='o', markerfacecolor='gray', markersize=4))
    ax.set_xlabel(feature_name)
    ax.set_title('箱线图（含异常值）')
    ax.set_yticks([])

    # 3. 小提琴图
    ax = axes[2]
    parts = ax.violinplot(x, vert=False, showmeans=True, showmedians=True)
    for pc in parts['bodies']:
        pc.set_facecolor('lightgreen')
        pc.set_alpha(0.7)
    parts['cmeans'].set_color('blue')
    parts['cmedians'].set_color('red')
    ax.set_xlabel(feature_name)
    ax.set_title('小提琴图')
    ax.set_yticks([])

    # 4. Q-Q 图
    ax = axes[3]
    (osm, osr), (slope, intercept, r) = stats.probplot(x, dist="norm", plot=ax)
    ax.get_lines()[0].set_markerfacecolor('steelblue')
    ax.get_lines()[0].set_markeredgecolor('steelblue')
    ax.get_lines()[0].set_markersize(4)
    ax.get_lines()[1].set_color('red')
    ax.get_lines()[1].set_linewidth(2)
    ax.set_title(f'Q-Q 图 (正态检验 R²={r**2:.4f})')
    ax.set_xlabel('理论分位数')
    ax.set_ylabel('样本分位数')

    # 5. ECDF 图
    ax = axes[4]
    sorted_x = np.sort(x)
    y_ecdf = np.arange(1, len(sorted_x) + 1) / len(sorted_x)
    ax.step(sorted_x, y_ecdf, where='post', color='purple', linewidth=2)
    ax.set_xlabel(feature_name)
    ax.set_ylabel('累积概率')
    ax.set_title('经验累积分布函数 (ECDF)')
    ax.grid(True, alpha=0.3)

    # 6. 统计量文本面板
    ax = axes[5]
    ax.axis('off')
    q1 = np.percentile(x, 25)
    q3 = np.percentile(x, 75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    outliers = np.sum((x < lower_bound) | (x > upper_bound))
    skew = stats.skew(x)
    kurt = stats.kurtosis(x)
    text = f"""统计量摘要
{'='*30}
样本量: {len(x)}
均值: {mean_val:.4f}
标准差: {np.std(x):.4f}
最小值: {np.min(x):.4f}
Q1: {q1:.4f}
中位数: {median_val:.4f}
Q3: {q3:.4f}
最大值: {np.max(x):.4f}
IQR: {iqr:.4f}
偏度: {skew:.4f}
峰度: {kurt:.4f}
变异系数: {np.std(x)/mean_val if mean_val != 0 else np.nan:.4f}
异常值(1.5IQR): {outliers} ({outliers/len(x)*100:.2f}%)"""
    ax.text(0.1, 0.5, text, transform=ax.transAxes, fontsize=10,
            verticalalignment='center',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.suptitle(f'特征分布分析：{feature_name} (数值型)', fontsize=14, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    save_path = os.path.join(output_dir, f'{feature_name}_distribution.png')
    save_figure(fig, save_path, dpi=FIGURE_DPI)
    logger.info(f"  数值特征 {feature_name} 分布图已保存")


# ==================== 分类型特征复合图（包含 binary） ====================
def plot_categorical_distribution(feature_name, data, var_type, ordinal_mappings, output_dir, figsize=(14, 8)):
    """
    为分类型特征（包括 binary）绘制复合分布图。
    
    参数：
        feature_name : str, 特征名称
        data : pd.Series, 特征数据
        var_type : str, 变量类型（'binary', 'ordinal', 'nominal'）
        ordinal_mappings : dict, 有序变量映射字典
        output_dir : str, 输出目录
        figsize : tuple, 图形尺寸
    """
    x = data.dropna()
    if len(x) == 0:
        logger.warning(f"特征 {feature_name} 无有效数据，跳过绘图。")
        return

    freq = x.value_counts()
    
    # 对有序变量按映射值排序
    if var_type == 'ordinal' and feature_name in ordinal_mappings:
        mapping = ordinal_mappings[feature_name]
        sorted_cats = sorted(freq.index, key=lambda c: mapping.get(c, float('inf')))
        freq = freq.reindex(sorted_cats)
    
    percent = (freq / len(x)) * 100

    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 5, width_ratios=[3, 2, 0, 0, 0], hspace=0.3, wspace=0.3)
    
    # 条形图
    ax_bar = fig.add_subplot(gs[:, 0:2])
    bars = ax_bar.bar(range(len(freq)), freq.values, color='skyblue', edgecolor='black', linewidth=0.8)
    ax_bar.set_xticks(range(len(freq)))
    if len(freq) > MAX_CATEGORIES_FOR_LABEL:
        ax_bar.set_xticklabels(freq.index, rotation=45, ha='right', fontsize=8)
    else:
        ax_bar.set_xticklabels(freq.index, fontsize=9)
    ax_bar.set_xlabel('类别')
    ax_bar.set_ylabel('频数')
    ax_bar.set_title(f'频数分布 (n={len(x)})')
    for bar, cnt in zip(bars, freq.values):
        ax_bar.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    str(cnt), ha='center', va='bottom', fontsize=9)

    # 饼图
    ax_pie = fig.add_subplot(gs[0, 2:])
    if len(freq) > 10:
        top_n = 8
        freq_pie = freq.head(top_n)
        other_sum = freq.iloc[top_n:].sum()
        if other_sum > 0:
            freq_pie['其他'] = other_sum
        title_suffix = f'（显示前{top_n}类）'
    else:
        freq_pie = freq
        title_suffix = ''
    wedges, texts, autotexts = ax_pie.pie(freq_pie.values, labels=freq_pie.index, autopct='%1.1f%%',
                                          startangle=90, textprops={'fontsize': 8})
    ax_pie.set_title(f'类别占比{title_suffix}')

    # 频数统计表
    ax_table = fig.add_subplot(gs[1, 2:])
    ax_table.axis('off')
    table_data = []
    for cat, cnt in freq.items():
        pct = percent[cat]
        table_data.append([str(cat), cnt, f"{pct:.2f}%"])
    max_rows = 15
    if len(table_data) > max_rows:
        table_data = table_data[:max_rows]
        table_data.append(['...', '...', '...'])
    col_labels = ['类别', '频数', '百分比']
    table = ax_table.table(cellText=table_data, colLabels=col_labels,
                           loc='center', cellLoc='center', colWidths=[0.4, 0.2, 0.2])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.5)
    ax_table.set_title('频数统计表', y=0.85)

    # 图形标题注明变量类型
    type_name = {'binary': '二值型', 'ordinal': '有序分类', 'nominal': '无序分类'}.get(var_type, var_type)
    plt.suptitle(f'特征分布分析：{feature_name} ({type_name})', fontsize=14, y=0.98)
    
    save_path = os.path.join(output_dir, f'{feature_name}_distribution.png')
    save_figure(fig, save_path, dpi=FIGURE_DPI)
    logger.info(f"  分类特征 {feature_name} 分布图已保存")


# ==================== 结局变量专项分布图（修正版） ====================
def plot_target_distribution(df, output_dir):
    """为 MULTI_HIT 绘制专项分布图"""
    feature_name = TARGET_VARIABLE
    if feature_name not in df.columns:
        logger.warning(f"结局变量 {feature_name} 不在数据集中，跳过专项绘图。")
        return

    x = df[feature_name].dropna()
    freq = x.value_counts()
    percent = (freq / len(x)) * 100

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    
    # 绘制条形图，使用类别名称作为 x 轴标签
    categories = freq.index.astype(str)
    bars = axes[0].bar(categories, freq.values, color=['#1f77b4', '#d62728'], edgecolor='black')
    axes[0].set_xlabel('MULTI_HIT')
    axes[0].set_ylabel('频数')
    axes[0].set_title('多次中招频数分布')
    
    # 修正：直接使用 freq.items() 迭代，避免 bar.get_label()
    for bar, (cat, cnt) in zip(bars, freq.items()):
        pct = percent[cat]
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                     f'{cnt}\n({pct:.1f}%)', ha='center', va='bottom')

    # 饼图
    axes[1].pie(freq.values, labels=freq.index, autopct='%1.1f%%', startangle=90,
                colors=['#1f77b4', '#d62728'], textprops={'fontsize': 10})
    axes[1].set_title('多次中招占比')

    plt.suptitle('结局变量 MULTI_HIT 分布', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_path = os.path.join(output_dir, f'{feature_name}_distribution.png')
    save_figure(fig, save_path, dpi=FIGURE_DPI)
    logger.info(f"  结局变量 {feature_name} 分布图已保存")


# ==================== 风险等级专项分布图 ====================
def plot_risk_level_distribution(df, output_dir):
    """为 RISK_LEVEL 绘制专项分布图（按有序顺序排列）"""
    feature_name = RISK_VARIABLE
    if feature_name not in df.columns:
        logger.warning(f"风险等级变量 {feature_name} 不在数据集中，跳过专项绘图。")
        return

    x = df[feature_name].dropna()
    freq = x.value_counts()
    percent = (freq / len(x)) * 100

    if feature_name in ORDINAL_MAPPINGS:
        mapping = ORDINAL_MAPPINGS[feature_name]
        sorted_cats = sorted(freq.index, key=lambda c: mapping.get(c, float('inf')))
        freq = freq.reindex(sorted_cats)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(freq)))
    bars = axes[0].bar(range(len(freq)), freq.values, color=colors, edgecolor='black')
    axes[0].set_xticks(range(len(freq)))
    axes[0].set_xticklabels(freq.index, rotation=30, ha='right', fontsize=9)
    axes[0].set_xlabel('风险等级')
    axes[0].set_ylabel('频数')
    axes[0].set_title('综合风险等级频数分布')
    for bar, (cat, cnt) in zip(bars, freq.items()):
        pct = percent[cat]
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                     f'{cnt}\n({pct:.1f}%)', ha='center', va='bottom', fontsize=8)

    axes[1].pie(freq.values, labels=freq.index, autopct='%1.1f%%', startangle=90,
                colors=colors, textprops={'fontsize': 9})
    axes[1].set_title('风险等级占比')

    plt.suptitle('综合风险等级 RISK_LEVEL 分布', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_path = os.path.join(output_dir, f'{feature_name}_distribution.png')
    save_figure(fig, save_path, dpi=FIGURE_DPI)
    logger.info(f"  风险等级 {feature_name} 分布图已保存")


# ==================== 生成单变量分析摘要报告 ====================
def generate_univariate_summary(df, numeric_cols, categorical_cols, output_dir):
    """生成单变量分析的摘要报告"""
    report_path = os.path.join(output_dir, 'univariate_analysis_summary.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("研究生钓鱼邮件中招数据集 - 单变量探索性分析摘要报告\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"总样本数: {len(df)}\n")
        f.write("=" * 80 + "\n\n")

        target = TARGET_VARIABLE
        if target in df.columns:
            f.write(f"【结局变量 {target}】\n")
            counts = df[target].value_counts(dropna=False)
            for val, cnt in counts.items():
                pct = cnt / len(df) * 100
                f.write(f"  {val}: {cnt} ({pct:.2f}%)\n")
            f.write("\n")

        risk = RISK_VARIABLE
        if risk in df.columns:
            f.write(f"【风险等级 {risk}】\n")
            counts = df[risk].value_counts(dropna=False)
            if risk in ORDINAL_MAPPINGS:
                mapping = ORDINAL_MAPPINGS[risk]
                sorted_cats = sorted(counts.index, key=lambda c: mapping.get(c, float('inf')))
                for cat in sorted_cats:
                    cnt = counts[cat]
                    pct = cnt / len(df) * 100
                    f.write(f"  {cat}: {cnt} ({pct:.2f}%)\n")
            f.write("\n")

        if numeric_cols:
            f.write("【数值型特征关键统计量】\n")
            f.write("-" * 70 + "\n")
            f.write(f"{'特征':<20} {'均值':>10} {'标准差':>10} {'中位数':>10} {'偏度':>10} {'峰度':>10}\n")
            for col in numeric_cols:
                data = pd.to_numeric(df[col], errors='coerce').dropna()
                if len(data) == 0:
                    continue
                f.write(f"{col:<20} {data.mean():>10.3f} {data.std():>10.3f} "
                        f"{data.median():>10.3f} {data.skew():>10.3f} {data.kurtosis():>10.3f}\n")
            f.write("\n")

        if categorical_cols:
            f.write("【分类型特征主要类别】\n")
            f.write("-" * 70 + "\n")
            for col in categorical_cols:
                data = df[col].dropna()
                if len(data) == 0:
                    continue
                top_cat = data.value_counts().index[0]
                top_cnt = data.value_counts().iloc[0]
                top_pct = top_cnt / len(data) * 100
                f.write(f"  {col}: 最常见类别 '{top_cat}' ({top_cnt}, {top_pct:.1f}%)\n")
            f.write("\n")

        f.write("=" * 80 + "\n")
        f.write("详细图表请查看各特征对应的 PNG 文件。\n")

    logger.info(f"单变量分析摘要报告已保存至: {report_path}")


# ==================== 主函数 ====================
def main():
    start_time = time.time()
    logger.info("=" * 80)
    logger.info("模块2：单变量探索性分析（EDA）- 开始运行（修正版 V1.2）")
    logger.info("=" * 80)

    setup_plotting_environment()

    subdirs = create_output_subdirs()
    output_dir = subdirs['univariate']
    logger.info(f"输出目录: {output_dir}")

    try:
        df, var_types = load_and_validate_data(CSV_PATH)
    except Exception as e:
        logger.error(f"数据加载失败: {e}")
        sys.exit(1)

    logger.info(f"数据加载成功。形状: {df.shape}")

    # 重要：获取纯数值列（不包括 binary）
    numeric_cols = get_numeric_variables()
    numeric_cols = [c for c in numeric_cols if c in df.columns]
    # 获取分类列（包括 binary, ordinal, nominal）
    categorical_cols = get_categorical_variables()
    categorical_cols = [c for c in categorical_cols if c in df.columns]

    logger.info(f"纯数值型特征 ({len(numeric_cols)} 个): {numeric_cols}")
    logger.info(f"分类型特征 (含二值) ({len(categorical_cols)} 个): {categorical_cols}")

    # 1. 为每个纯数值特征绘制分布图
    logger.info("开始生成数值型特征分布图...")
    for col in numeric_cols:
        logger.info(f"  处理数值特征: {col}")
        plot_numeric_distribution(col, df[col], output_dir)

    # 2. 为每个分类型特征（包括 binary）绘制分布图
    logger.info("开始生成分类型特征分布图...")
    for col in categorical_cols:
        vt = var_types.get(col, 'nominal')
        logger.info(f"  处理分类特征: {col} (类型: {vt})")
        plot_categorical_distribution(col, df[col], vt, ORDINAL_MAPPINGS, output_dir)

    # 3. 专项分析：结局变量 MULTI_HIT（已包含在分类循环中，这里再调用一次专用函数）
    logger.info("生成结局变量专项分布图...")
    plot_target_distribution(df, output_dir)

    # 4. 专项分析：风险等级 RISK_LEVEL
    logger.info("生成风险等级专项分布图...")
    plot_risk_level_distribution(df, output_dir)

    # 5. 生成摘要报告
    logger.info("生成单变量分析摘要报告...")
    generate_univariate_summary(df, numeric_cols, categorical_cols, output_dir)

    end_time = time.time()
    elapsed = end_time - start_time
    logger.info(f"模块2运行完成，总耗时: {elapsed:.2f} 秒 ({elapsed/60:.2f} 分钟)")
    total_plots = len(numeric_cols) + len(categorical_cols) + 2
    logger.info(f"共生成 {total_plots} 个分布图")
    logger.info("=" * 80)

    done_file = os.path.join(subdirs['log'], "02_univariate_eda.done")
    with open(done_file, 'w', encoding='utf-8') as f:
        f.write(f"完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"数值特征数: {len(numeric_cols)}\n")
        f.write(f"分类特征数: {len(categorical_cols)}\n")
        f.write(f"生成图表数: {total_plots}\n")

    logger.info(f"完成标志文件已创建: {done_file}")

    return 0


if __name__ == "__main__":
    sys.exit(main())