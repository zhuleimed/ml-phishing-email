#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模块3：双变量与多变量探索性分析（EDA）
================================================================================
功能概述：
    本模块对数据集中的特征进行两两关系分析，并重点探索各特征与结局变量（MULTI_HIT）
    的关联。根据变量类型组合，采用不同的可视化与统计方法：
        1. 数值型 vs 数值型：
            - Pearson / Spearman 相关系数热力图
            - 散点图矩阵（若特征数量适中）
            - 相关性网络图（展示强相关关系）
        2. 分类型 vs 分类型：
            - Cramér's V 关联强度热力图
            - 堆叠条形图 / 分组比例条形图
            - 马赛克图（针对重要变量对）
        3. 数值型 vs 分类型（重点：与 MULTI_HIT 的关联）：
            - 分组箱线图（按分类变量分组，展示数值分布差异）
            - 分组小提琴图
            - 点双列相关系数条形图（数值特征与二分类结局）
            - 各分类水平下的条件概率与风险比计算
    此外，本模块还会生成以下专项分析：
        - 核心行为特征（S_MAX_TYPE、T_MAX_TYPE）与 MULTI_HIT 的堆叠比例图
        - 风险等级（RISK_LEVEL）与 MULTI_HIT 的关联马赛克图
        - 导师行为与学生行为的交叉热力图

输入文件：
    - ./input/risk_data_example_01.csv （实际路径由 config_eda.CSV_PATH 指定）

输出文件（均保存在 OUTPUT_BASE/03_bivariate_plots/ 目录下）：
    - pearson_correlation_heatmap.png          : 数值特征 Pearson 相关热力图
    - spearman_correlation_heatmap.png         : 数值特征 Spearman 相关热力图
    - cramers_v_heatmap.png                    : 分类特征 Cramér's V 关联热力图
    - numeric_vs_target_boxplots.png           : 数值特征与 MULTI_HIT 分组箱线图
    - point_biserial_correlation_bar.png       : 点双列相关系数条形图
    - cat_vs_target_stacked_bars/              : 各分类特征与 MULTI_HIT 堆叠条形图
    - behavior_vs_target_plots/                : 行为特征专项分析图
    - bivariate_analysis_report.txt            : 双变量分析摘要报告
    - conditional_probability.csv              : 各分类水平下的多次中招条件概率表

依赖模块：
    - config_eda : 全局配置（路径、变量类型、有序映射等）
    - utils_eda  : 公共工具函数（日志、绘图、统计检验等）

运行方式：
    python 03_bivariate_eda.py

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
from scipy.cluster import hierarchy
from sklearn.preprocessing import LabelEncoder
from datetime import datetime



# 导入配置和工具函数
try:
    from config_eda import (
        CSV_PATH, OUTPUT_BASE, RANDOM_STATE, FIGURE_DPI, DEFAULT_FIGSIZE,
        HEATMAP_FIGSIZE, COLOR_PALETTE, SIGNIFICANCE_LEVEL,
        VAR_TYPES, ORDINAL_MAPPINGS, BINARY_MAPPING,
        get_numeric_variables, get_categorical_variables,
        TARGET_VARIABLE, RISK_VARIABLE, BEHAVIOR_VARIABLES,
        MAX_CATEGORIES_IN_HEATMAP
    )
    from utils_eda import (
        setup_logging, setup_plotting_environment,
        load_and_validate_data, create_output_subdirs,
        save_figure, save_dataframe_with_description,
        cramers_v, chi_square_test, point_biserial_correlation,
        format_p_value, get_sorted_categories,
        logger as utils_logger
    )
except ImportError as e:
    print(f"错误：无法导入配置或工具模块。请确保 config_eda.py 和 utils_eda.py 在同一目录。详细错误: {e}")
    sys.exit(1)

# 尝试导入 networkx 用于相关性网络图（可选）
try:
    import networkx as nx
    NETWORKX_AVAILABLE = True
except ImportError:
    NETWORKX_AVAILABLE = False
    print("警告：networkx 未安装，相关性网络图将跳过。")

# ==================== 模块日志配置 ====================
logger = setup_logging('03_bivariate_eda')


# ==================== 数值-数值：相关热力图 ====================
def plot_numeric_correlation_heatmap(df, numeric_cols, output_dir):
    """
    绘制数值型特征之间的 Pearson 和 Spearman 相关系数热力图。

    参数：
        df : pd.DataFrame, 数据框
        numeric_cols : list, 数值型列名列表
        output_dir : str, 输出目录
    """
    if len(numeric_cols) < 2:
        logger.info("数值型特征不足2个，跳过相关热力图。")
        return

    logger.info("计算数值特征相关矩阵...")
    X_num = df[numeric_cols].copy()

    # Pearson 相关
    corr_pearson = X_num.corr(method='pearson')
    plt.figure(figsize=HEATMAP_FIGSIZE)
    mask = np.triu(np.ones_like(corr_pearson, dtype=bool))
    sns.heatmap(corr_pearson, mask=mask, cmap='RdBu_r', center=0, vmin=-1, vmax=1,
                square=True, linewidths=0.5, annot=True, fmt='.2f',
                annot_kws={'size': 8}, cbar_kws={"shrink": 0.8})
    plt.title('数值特征 Pearson 相关系数矩阵')
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'pearson_correlation_heatmap.png')
    save_figure(plt.gcf(), save_path, dpi=FIGURE_DPI)
    logger.info(f"  Pearson 热力图已保存: {save_path}")

    # Spearman 相关
    corr_spearman = X_num.corr(method='spearman')
    plt.figure(figsize=HEATMAP_FIGSIZE)
    sns.heatmap(corr_spearman, mask=mask, cmap='RdBu_r', center=0, vmin=-1, vmax=1,
                square=True, linewidths=0.5, annot=True, fmt='.2f',
                annot_kws={'size': 8}, cbar_kws={"shrink": 0.8})
    plt.title('数值特征 Spearman 相关系数矩阵')
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'spearman_correlation_heatmap.png')
    save_figure(plt.gcf(), save_path, dpi=FIGURE_DPI)
    logger.info(f"  Spearman 热力图已保存: {save_path}")

    # 可选：相关性网络图（展示强相关关系，|r| > 0.7）
    if NETWORKX_AVAILABLE and len(numeric_cols) <= 30:
        G = nx.Graph()
        G.add_nodes_from(numeric_cols)
        for i in range(len(numeric_cols)):
            for j in range(i + 1, len(numeric_cols)):
                r = corr_pearson.iloc[i, j]
                if abs(r) > 0.7:
                    G.add_edge(numeric_cols[i], numeric_cols[j], weight=r)
        if len(G.edges) > 0:
            plt.figure(figsize=(12, 10))
            pos = nx.spring_layout(G, k=0.5, iterations=50, seed=RANDOM_STATE)
            edges = G.edges()
            weights = [G[u][v]['weight'] for u, v in edges]
            nx.draw_networkx_nodes(G, pos, node_size=800, node_color='lightblue')
            nx.draw_networkx_edges(G, pos, width=2, alpha=0.6, edge_color=weights,
                                   edge_cmap=plt.cm.RdBu_r, edge_vmin=-1, edge_vmax=1)
            nx.draw_networkx_labels(G, pos, font_size=9)
            plt.title('数值特征相关性网络 (|r| > 0.7)')
            plt.axis('off')
            plt.tight_layout()
            net_path = os.path.join(output_dir, 'correlation_network.png')
            save_figure(plt.gcf(), net_path, dpi=FIGURE_DPI)
            logger.info(f"  相关性网络图已保存: {net_path}")


# ==================== 分类-分类：Cramér's V 热力图 ====================
def plot_categorical_association_heatmap(df, categorical_cols, output_dir):
    """
    计算分类变量之间的 Cramér's V 关联强度，并绘制热力图。

    参数：
        df : pd.DataFrame, 数据框
        categorical_cols : list, 分类型列名列表
        output_dir : str, 输出目录
    """
    if len(categorical_cols) < 2:
        logger.info("分类型特征不足2个，跳过 Cramér's V 热力图。")
        return

    logger.info("计算分类特征 Cramér's V 关联矩阵...")

    n_cat = len(categorical_cols)
    cramer_matrix = np.zeros((n_cat, n_cat))
    for i, col1 in enumerate(categorical_cols):
        for j, col2 in enumerate(categorical_cols):
            if i == j:
                cramer_matrix[i, j] = 1.0
            elif i < j:
                crosstab = pd.crosstab(df[col1], df[col2])
                v = cramers_v(crosstab.values)
                cramer_matrix[i, j] = v
                cramer_matrix[j, i] = v

    cramer_df = pd.DataFrame(cramer_matrix, index=categorical_cols, columns=categorical_cols)

    plt.figure(figsize=HEATMAP_FIGSIZE)
    mask = np.triu(np.ones_like(cramer_df, dtype=bool))
    sns.heatmap(cramer_df, mask=mask, cmap='Blues', vmin=0, vmax=1,
                square=True, linewidths=0.5, annot=True, fmt='.2f',
                annot_kws={'size': 8}, cbar_kws={"shrink": 0.8})
    plt.title("分类特征 Cramér's V 关联强度矩阵")
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'cramers_v_heatmap.png')
    save_figure(plt.gcf(), save_path, dpi=FIGURE_DPI)
    logger.info(f"  Cramér's V 热力图已保存: {save_path}")

    # 保存 Cramér's V 矩阵为 CSV
    cramer_csv = os.path.join(output_dir, 'cramers_v_matrix.csv')
    cramer_df.to_csv(cramer_csv, encoding='utf-8-sig')
    logger.info(f"  Cramér's V 矩阵已保存: {cramer_csv}")


# ==================== 数值-分类：分组箱线图（重点与 MULTI_HIT） ====================
def plot_numeric_vs_target_boxplots(df, numeric_cols, target_col, output_dir):
    """
    为每个数值特征绘制按目标变量（MULTI_HIT）分组的箱线图和小提琴图。

    参数：
        df : pd.DataFrame, 数据框
        numeric_cols : list, 数值型列名列表
        target_col : str, 目标变量列名
        output_dir : str, 输出目录
    """
    if target_col not in df.columns:
        logger.warning(f"目标变量 {target_col} 不存在，跳过数值-目标分组图。")
        return

    # 确保目标变量是分类类型
    df_plot = df.copy()
    if df_plot[target_col].dtype == 'object':
        # 映射为更有意义的标签
        if target_col in BINARY_MAPPING:
            df_plot[target_col] = df_plot[target_col].map(BINARY_MAPPING[target_col])
    target_categories = df_plot[target_col].dropna().unique()

    for col in numeric_cols:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # 箱线图
        sns.boxplot(x=target_col, y=col, data=df_plot, ax=axes[0], palette='Set2')
        axes[0].set_title(f'{col} 按 {target_col} 分组箱线图')
        axes[0].set_xlabel(target_col)
        axes[0].set_ylabel(col)

        # 小提琴图
        sns.violinplot(x=target_col, y=col, data=df_plot, ax=axes[1], palette='Set2')
        axes[1].set_title(f'{col} 按 {target_col} 分组小提琴图')
        axes[1].set_xlabel(target_col)
        axes[1].set_ylabel(col)

        plt.suptitle(f'数值特征 {col} 与目标变量 {target_col} 的关系', fontsize=14)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        save_path = os.path.join(output_dir, f'{col}_vs_{target_col}_boxviolin.png')
        save_figure(fig, save_path, dpi=FIGURE_DPI)

    logger.info(f"  已生成 {len(numeric_cols)} 个数值特征与 {target_col} 的分组箱线图/小提琴图。")


# ==================== 点双列相关系数条形图 ====================
def plot_point_biserial_correlation(df, numeric_cols, target_col, output_dir):
    """
    计算每个数值特征与二分类目标变量的点双列相关系数，并绘制条形图。

    参数：
        df : pd.DataFrame, 数据框
        numeric_cols : list, 数值型列名列表
        target_col : str, 目标变量列名
        output_dir : str, 输出目录
    """
    if target_col not in df.columns:
        logger.warning(f"目标变量 {target_col} 不存在，跳过点双列相关分析。")
        return

    logger.info(f"计算数值特征与 {target_col} 的点双列相关系数...")

    results = []
    for col in numeric_cols:
        res = point_biserial_correlation(df, col, target_col)
        results.append({
            '特征': col,
            '相关系数': res['correlation'],
            'p值': res['p_value'],
            '样本量': res['n']
        })

    corr_df = pd.DataFrame(results).dropna(subset=['相关系数'])
    if corr_df.empty:
        logger.warning("没有有效的点双列相关系数，跳过绘图。")
        return

    corr_df = corr_df.sort_values('相关系数', key=abs, ascending=False)

    # 保存结果表
    corr_csv = os.path.join(output_dir, 'point_biserial_correlation.csv')
    corr_df.to_csv(corr_csv, index=False, encoding='utf-8-sig')
    logger.info(f"  点双列相关系数表已保存: {corr_csv}")

    # 绘制条形图
    plt.figure(figsize=(10, max(6, len(corr_df) * 0.4)))
    colors = ['red' if c > 0 else 'blue' for c in corr_df['相关系数']]
    bars = plt.barh(corr_df['特征'], corr_df['相关系数'], color=colors, alpha=0.7)
    plt.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
    plt.xlabel('点双列相关系数')
    plt.title(f'数值特征与 {target_col} 的点双列相关系数')
    # 添加显著性标注
    for i, (_, row) in enumerate(corr_df.iterrows()):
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
            plt.text(row['相关系数'] + (0.01 if row['相关系数'] >= 0 else -0.05),
                     i, sig, va='center', fontsize=12)
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'point_biserial_correlation_bar.png')
    save_figure(plt.gcf(), save_path, dpi=FIGURE_DPI)
    logger.info(f"  点双列相关系数条形图已保存: {save_path}")


# ==================== 分类特征与目标变量堆叠条形图 ====================
def plot_categorical_vs_target_stacked_bars(df, categorical_cols, target_col, output_dir):
    """
    为每个分类特征绘制与目标变量的堆叠条形图（展示频数）和分组比例条形图。

    参数：
        df : pd.DataFrame, 数据框
        categorical_cols : list, 分类型列名列表
        target_col : str, 目标变量列名
        output_dir : str, 输出目录
    """
    if target_col not in df.columns:
        logger.warning(f"目标变量 {target_col} 不存在，跳过分类-目标堆叠图。")
        return

    # 创建子目录
    stack_dir = os.path.join(output_dir, 'cat_vs_target_stacked_bars')
    os.makedirs(stack_dir, exist_ok=True)

    for col in categorical_cols:
        # 如果类别数过多，只显示前 N 个最频繁的类别
        top_cats = df[col].value_counts().head(MAX_CATEGORIES_IN_HEATMAP).index.tolist()
        df_plot = df[df[col].isin(top_cats)].copy()

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # 堆叠条形图（频数）
        crosstab_counts = pd.crosstab(df_plot[col], df_plot[target_col])
        crosstab_counts.plot(kind='bar', stacked=True, ax=axes[0], colormap='Set2')
        axes[0].set_title(f'{col} 与 {target_col} 频数堆叠图')
        axes[0].set_xlabel(col)
        axes[0].set_ylabel('频数')
        axes[0].tick_params(axis='x', rotation=45)
        axes[0].legend(title=target_col)

        # 分组比例条形图（显示 target=1 的比例）
        prop_df = crosstab_counts.div(crosstab_counts.sum(axis=1), axis=0)
        # 假设 target_col 的正类为 1 或 'Y'
        positive_class = 1 if 1 in prop_df.columns else prop_df.columns[0]
        prop_positive = prop_df[positive_class]
        bars = axes[1].bar(range(len(prop_positive)), prop_positive.values, color='coral', alpha=0.7)
        axes[1].set_xticks(range(len(prop_positive)))
        axes[1].set_xticklabels(prop_positive.index, rotation=45, ha='right')
        axes[1].set_ylabel(f'{target_col} = {positive_class} 的比例')
        axes[1].set_title(f'{col} 各类别中 {target_col} 阳性比例')
        # 添加比例标签
        for bar, p in zip(bars, prop_positive.values):
            axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                         f'{p:.1%}', ha='center', va='bottom', fontsize=9)

        plt.suptitle(f'分类特征 {col} 与目标变量 {target_col} 的关系', fontsize=14)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        save_path = os.path.join(stack_dir, f'{col}_vs_{target_col}_stacked.png')
        save_figure(fig, save_path, dpi=FIGURE_DPI)

    logger.info(f"  已生成 {len(categorical_cols)} 个分类特征与 {target_col} 的堆叠条形图。")


# ==================== 条件概率与风险比计算 ====================
def compute_conditional_probability(df, feature_col, target_col, output_dir):
    """
    计算给定分类特征各水平下的目标变量阳性条件概率及风险比。

    参数：
        df : pd.DataFrame, 数据框
        feature_col : str, 特征列名
        target_col : str, 目标变量列名
        output_dir : str, 输出目录

    返回：
        prob_df : pd.DataFrame, 条件概率表
    """
    # 确保目标变量为 0/1 数值
    if df[target_col].dtype == 'object':
        if target_col in BINARY_MAPPING:
            target_num = df[target_col].map(BINARY_MAPPING[target_col])
        else:
            le = LabelEncoder()
            target_num = le.fit_transform(df[target_col].astype(str))
    else:
        target_num = df[target_col]

    grouped = df.groupby(feature_col)
    results = []
    for level, group in grouped:
        n = len(group)
        n_pos = target_num.loc[group.index].sum()
        prob = n_pos / n if n > 0 else np.nan
        results.append({
            '特征': feature_col,
            '水平': level,
            '样本量': n,
            '阳性数': n_pos,
            '条件概率': prob
        })

    prob_df = pd.DataFrame(results)
    if len(prob_df) > 0:
        # 计算风险比（以第一个水平为参照）
        ref_prob = prob_df.iloc[0]['条件概率']
        if ref_prob > 0:
            prob_df['风险比'] = prob_df['条件概率'] / ref_prob
        else:
            prob_df['风险比'] = np.nan

        # 按有序映射排序（如果有）
        if feature_col in ORDINAL_MAPPINGS:
            mapping = ORDINAL_MAPPINGS[feature_col]
            prob_df['排序键'] = prob_df['水平'].map(mapping)
            prob_df = prob_df.sort_values('排序键').drop('排序键', axis=1)

    return prob_df


def compute_all_conditional_probabilities(df, categorical_cols, target_col, output_dir):
    """
    计算所有分类特征的条件概率，并汇总保存。

    参数：
        df : pd.DataFrame, 数据框
        categorical_cols : list, 分类型列名列表
        target_col : str, 目标变量列名
        output_dir : str, 输出目录
    """
    all_probs = []
    for col in categorical_cols:
        prob_df = compute_conditional_probability(df, col, target_col, output_dir)
        all_probs.append(prob_df)

    if all_probs:
        combined_df = pd.concat(all_probs, ignore_index=True)
        prob_csv = os.path.join(output_dir, 'conditional_probability_all.csv')
        combined_df.to_csv(prob_csv, index=False, encoding='utf-8-sig')
        logger.info(f"  条件概率汇总表已保存: {prob_csv}")


# ==================== 核心行为特征与目标变量专项分析 ====================
def plot_behavior_vs_target_special(df, output_dir):
    """
    针对核心行为特征（S_MAX_TYPE、T_MAX_TYPE）绘制与 MULTI_HIT 的分组比例图，
    以及导师-学生行为的交叉热力图。

    参数：
        df : pd.DataFrame, 数据框
        output_dir : str, 输出目录
    """
    behavior_dir = os.path.join(output_dir, 'behavior_vs_target_plots')
    os.makedirs(behavior_dir, exist_ok=True)

    target_col = TARGET_VARIABLE
    behavior_cols = [c for c in BEHAVIOR_VARIABLES if c in df.columns]

    # 1. S_MAX_TYPE 和 T_MAX_TYPE 与 MULTI_HIT 的堆叠比例图
    for col in ['S_MAX_TYPE', 'T_MAX_TYPE']:
        if col not in df.columns:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        crosstab = pd.crosstab(df[col], df[target_col])
        # 堆叠条形图
        crosstab.plot(kind='bar', stacked=True, ax=axes[0], colormap='Set2')
        axes[0].set_title(f'{col} 与 {target_col} 频数堆叠')
        axes[0].set_xlabel(col)
        axes[0].tick_params(axis='x', rotation=0)

        # 比例图
        prop = crosstab.div(crosstab.sum(axis=1), axis=0)
        positive_class = prop.columns[-1]  # 假设最后一列是 Y
        prop[positive_class].plot(kind='bar', ax=axes[1], color='coral', alpha=0.7)
        axes[1].set_title(f'{col} 各类别中 {target_col}={positive_class} 比例')
        axes[1].set_ylabel('比例')
        axes[1].tick_params(axis='x', rotation=0)
        # 添加比例标签
        for i, p in enumerate(prop[positive_class].values):
            axes[1].text(i, p + 0.01, f'{p:.1%}', ha='center', va='bottom', fontsize=10)

        plt.suptitle(f'行为特征 {col} 与多次中招关系', fontsize=14)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        save_path = os.path.join(behavior_dir, f'{col}_vs_target.png')
        save_figure(fig, save_path, dpi=FIGURE_DPI)

    # 2. 导师行为 vs 学生行为交叉热力图（T_MAX_TYPE vs S_MAX_TYPE）
    if 'T_MAX_TYPE' in df.columns and 'S_MAX_TYPE' in df.columns:
        crosstab_ts = pd.crosstab(df['T_MAX_TYPE'], df['S_MAX_TYPE'])
        plt.figure(figsize=(8, 6))
        sns.heatmap(crosstab_ts, annot=True, fmt='d', cmap='YlGnBu', cbar_kws={'label': '频数'})
        plt.title('导师中招等级 vs 学生中招等级 交叉频数')
        plt.xlabel('S_MAX_TYPE (学生行为等级)')
        plt.ylabel('T_MAX_TYPE (导师行为等级)')
        plt.tight_layout()
        save_path = os.path.join(behavior_dir, 'T_MAX_TYPE_vs_S_MAX_TYPE_heatmap.png')
        save_figure(plt.gcf(), save_path, dpi=FIGURE_DPI)
        logger.info(f"  导师-学生行为交叉热力图已保存: {save_path}")

    # 3. 风险等级与目标变量马赛克图（可选）
    if RISK_VARIABLE in df.columns and target_col in df.columns:
        from statsmodels.graphics.mosaicplot import mosaic
        try:
            fig, _ = mosaic(df, [RISK_VARIABLE, target_col], title='风险等级与多次中招马赛克图')
            plt.tight_layout()
            save_path = os.path.join(behavior_dir, 'risk_level_mosaic.png')
            save_figure(fig, save_path, dpi=FIGURE_DPI)
            logger.info(f"  风险等级马赛克图已保存: {save_path}")
        except Exception as e:
            logger.warning(f"  绘制马赛克图失败: {e}")


# ==================== 生成双变量分析摘要报告 ====================
def generate_bivariate_summary(df, numeric_cols, categorical_cols, target_col, output_dir):
    """
    生成双变量分析的摘要报告，包含关键关联发现。

    参数：
        df : pd.DataFrame, 数据框
        numeric_cols : list, 数值型列名列表
        categorical_cols : list, 分类型列名列表
        target_col : str, 目标变量列名
        output_dir : str, 输出目录
    """
    report_path = os.path.join(output_dir, 'bivariate_analysis_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("研究生钓鱼邮件中招数据集 - 双变量探索性分析摘要报告\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 80 + "\n\n")

        # 点双列相关 Top5
        f.write("【数值特征与 MULTI_HIT 点双列相关系数 Top5】\n")
        corr_list = []
        for col in numeric_cols:
            res = point_biserial_correlation(df, col, target_col)
            if not np.isnan(res['correlation']):
                corr_list.append((col, res['correlation'], res['p_value']))
        corr_list.sort(key=lambda x: abs(x[1]), reverse=True)
        for i, (col, corr, p) in enumerate(corr_list[:5], 1):
            sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
            f.write(f"  {i}. {col}: r = {corr:.3f} {sig}\n")
        f.write("\n")

        # 卡方检验 Top5
        f.write("【分类特征与 MULTI_HIT 卡方检验关联强度 Top5 (Cramér's V)】\n")
        chi2_list = []
        for col in categorical_cols:
            res = chi_square_test(df, col, target_col)
            if not np.isnan(res['cramers_v']):
                chi2_list.append((col, res['cramers_v'], res['p_value']))
        chi2_list.sort(key=lambda x: x[1], reverse=True)
        for i, (col, v, p) in enumerate(chi2_list[:5], 1):
            sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
            f.write(f"  {i}. {col}: V = {v:.3f} {sig}\n")
        f.write("\n")

        # 条件概率摘要
        f.write("【关键行为特征条件概率】\n")
        for col in ['S_MAX_TYPE', 'T_MAX_TYPE']:
            if col in df.columns:
                prob_df = compute_conditional_probability(df, col, target_col, output_dir)
                f.write(f"\n{col}:\n")
                for _, row in prob_df.iterrows():
                    f.write(f"  水平 {row['水平']}: 多次中招概率 = {row['条件概率']:.2%}, 风险比 = {row['风险比']:.2f}\n")

        f.write("\n" + "=" * 80 + "\n")
        f.write("详细图表请查看 03_bivariate_plots 目录下的 PNG 文件。\n")

    logger.info(f"双变量分析摘要报告已保存至: {report_path}")


# ==================== 主函数 ====================
def main():
    """模块3主执行函数"""
    start_time = time.time()
    logger.info("=" * 80)
    logger.info("模块3：双变量与多变量探索性分析（EDA）- 开始运行")
    logger.info("=" * 80)

    # 1. 设置绘图环境
    setup_plotting_environment()

    # 2. 创建输出子目录
    subdirs = create_output_subdirs()
    output_dir = subdirs['bivariate']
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

    # 目标变量
    target_col = TARGET_VARIABLE
    if target_col not in df.columns:
        logger.error(f"目标变量 {target_col} 不在数据集中，无法继续核心分析。")
        sys.exit(1)

    # 5. 数值-数值相关分析
    logger.info("进行数值特征间相关性分析...")
    plot_numeric_correlation_heatmap(df, numeric_cols, output_dir)

    # 6. 分类-分类关联分析
    logger.info("进行分类特征间关联分析...")
    plot_categorical_association_heatmap(df, categorical_cols, output_dir)

    # 7. 数值特征与目标变量关系
    logger.info("分析数值特征与目标变量的关系...")
    plot_numeric_vs_target_boxplots(df, numeric_cols, target_col, output_dir)
    plot_point_biserial_correlation(df, numeric_cols, target_col, output_dir)

    # 8. 分类特征与目标变量关系
    logger.info("分析分类特征与目标变量的关系...")
    plot_categorical_vs_target_stacked_bars(df, categorical_cols, target_col, output_dir)
    compute_all_conditional_probabilities(df, categorical_cols, target_col, output_dir)

    # 9. 核心行为特征专项分析
    logger.info("进行核心行为特征专项分析...")
    plot_behavior_vs_target_special(df, output_dir)

    # 10. 生成摘要报告
    logger.info("生成双变量分析摘要报告...")
    generate_bivariate_summary(df, numeric_cols, categorical_cols, target_col, output_dir)

    # 11. 运行完成
    end_time = time.time()
    elapsed = end_time - start_time
    logger.info(f"模块3运行完成，总耗时: {elapsed:.2f} 秒 ({elapsed/60:.2f} 分钟)")
    logger.info("=" * 80)

    # 12. 写入完成标志文件
    done_file = os.path.join(subdirs['log'], "03_bivariate_eda.done")
    with open(done_file, 'w', encoding='utf-8') as f:
        f.write(f"完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"数值特征数: {len(numeric_cols)}\n")
        f.write(f"分类特征数: {len(categorical_cols)}\n")

    logger.info(f"完成标志文件已创建: {done_file}")

    return 0


# ==================== 脚本入口 ====================
if __name__ == "__main__":
    sys.exit(main())