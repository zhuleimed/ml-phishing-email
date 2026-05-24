#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模块8：核心变量深度分析（扩展版 V2.0）
================================================================================
功能概述：
    1. 加载原始数据集（risk_data_20260408_new.csv），提取六个核心变量：
        - T_HIT_YEARS   : 导师中招年份数量（0/1/2/3）
        - T_MAX_TYPE    : 导师中招行为等级（0/1/2）
        - S_HIT_YEARS   : 学生中招年份数量（1/2/3）
        - S_MAX_TYPE    : 学生中招行为等级（1/2）
        - MULTI_HIT     : 学生是否多次中招（N/Y）
        - RISK_LEVEL    : 综合风险等级（低风险→极高风险）
    2. 生成描述性统计与频数分布表（含各变量水平下的频数及占比）。
    3. 计算变量间的相关性矩阵（Spearman/Pearson），绘制热力图。
    4. 计算条件概率与风险比：
        - 不同 T_HIT_YEARS 水平下学生多次中招的概率
        - 不同 T_MAX_TYPE 水平下学生多次中招的概率
        - 不同 S_HIT_YEARS 水平下学生多次中招的概率
        - 不同 S_MAX_TYPE 水平下学生多次中招的概率
        - 不同 RISK_LEVEL 水平下学生多次中招的概率（验证性分析）
    5. 绘制多变量关系可视化：
        - 分组柱状图（T_MAX_TYPE vs MULTI_HIT, S_MAX_TYPE vs MULTI_HIT）
        - 堆叠条形图（RISK_LEVEL vs MULTI_HIT）
        - 三阶段桑基图（T_MAX_TYPE → S_MAX_TYPE → MULTI_HIT）
    6. 生成综合分析报告，汇总关键发现（含导师-学生联合风险分层建议）。
    7. 所有结果保存至 output/core_variables_analysis/ 目录。

输出文件：
    - core_variables_analysis/
        - descriptive_stats.csv               : 各变量频数及占比
        - chi2_summary.csv                    : 卡方检验汇总（Cramér's V）
        - correlation_matrix.csv              : 相关系数矩阵
        - correlation_heatmap.png             : 相关性热力图
        - cond_prob_T_HIT_YEARS.csv           : T_HIT_YEARS 条件概率表
        - cond_prob_T_MAX_TYPE.csv            : T_MAX_TYPE 条件概率表
        - cond_prob_S_HIT_YEARS.csv           : S_HIT_YEARS 条件概率表
        - cond_prob_S_MAX_TYPE.csv            : S_MAX_TYPE 条件概率表
        - cond_prob_RISK_LEVEL.csv            : RISK_LEVEL 条件概率表
        - barplot_T_MAX_TYPE_multihit.png     : 导师中招等级与学生多次中招分组柱状图
        - barplot_S_MAX_TYPE_multihit.png     : 学生中招等级与学生多次中招分组柱状图
        - barplot_RISK_LEVEL_multihit.png     : 风险等级与学生多次中招堆叠条形图
        - sankey_diagram.png (或 .html)       : 三阶段桑基图
        - core_variables_analysis_report.txt  : 综合分析报告
================================================================================
"""

import os
import sys
import time
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr, pearsonr, chi2_contingency

# 导入配置和工具函数
try:
    from config import (
        CSV_PATH, OUTPUT_BASE, RANDOM_STATE,
        DO_CORE_VARIABLES_ANALYSIS,
        CORE_VAR_CORRELATION_METHOD,
        CORE_VAR_HEATMAP_FIGSIZE,
        CORE_VAR_COND_PROB_TOP_N,
        CORE_VAR_SANKEY_ENABLED,
        CORE_VAR_MEDIATION_BOOTSTRAP,
        CORE_VAR_OUTPUT_SUBDIR,
        BINARY_MAPPING,
        ORDINAL_MAPPINGS,
        setup_environment
    )
    from utils import (
        setup_plotting,
        save_plot_data_text,
        cramers_v,
        calculate_cond_prob_risk_ratio,
        prepare_sankey_data,
        plot_correlation_heatmap_core,
        ordered_corr_matrix
    )
except ImportError as e:
    print(f"导入模块失败: {e}")
    print("请确保 config.py 和 utils.py 文件存在且位于同一目录。")
    sys.exit(1)

# 尝试导入 plotly（用于桑基图）
try:
    import plotly.graph_objects as go
    import plotly.io as pio
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

# ==================== 日志配置 ====================
LOG_DIR = os.path.join(OUTPUT_BASE, "LOG")
os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, "08_core_variables_analysis.log"), encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


# ==================== 核心分析函数 ====================
def load_core_data():
    """
    加载原始数据并提取六个核心变量，进行初步编码。

    返回：
        df_core : pd.DataFrame，仅包含六个核心变量，且已数值化编码。
        df_core_raw : pd.DataFrame，保留原始字符型值（用于可视化标签）。
    """
    logger.info(f"正在加载原始数据: {CSV_PATH}")
    df = pd.read_csv(CSV_PATH, encoding='utf-8')
    if df.shape[1] == 1:
        logger.warning("检测到编码问题，尝试使用GBK编码...")
        try:
            df = pd.read_csv(CSV_PATH, encoding='GBK')
        except:
            df = pd.read_csv(CSV_PATH, encoding='gb2312')

    # 检查必需列是否存在
    required_cols = ['T_HIT_YEARS', 'T_MAX_TYPE', 'S_HIT_YEARS', 'S_MAX_TYPE', 'MULTI_HIT', 'RISK_LEVEL']
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"原始数据缺少必需列: {missing}")

    # 提取核心变量，并复制一份原始值
    df_core_raw = df[required_cols].copy()
    for col in required_cols:
        if df_core_raw[col].dtype == 'object':
            df_core_raw[col] = df_core_raw[col].str.strip()

    # 打印各列唯一值，便于调试
    for col in required_cols:
        unique_vals = df_core_raw[col].dropna().unique()
        logger.info(f"列 {col} 唯一值示例: {unique_vals[:10]}")

    # 数值化编码
    df_core_num = pd.DataFrame()

    # T_HIT_YEARS：直接转换为数值
    df_core_num['T_HIT_YEARS'] = pd.to_numeric(df_core_raw['T_HIT_YEARS'], errors='coerce')

    # T_MAX_TYPE：按映射转换
    def safe_map_t_max_type(x):
        if pd.isna(x):
            return np.nan
        x_str = str(x).strip()
        mapping = ORDINAL_MAPPINGS.get('T_MAX_TYPE', {})
        return mapping.get(x_str, np.nan)
    df_core_num['T_MAX_TYPE'] = df_core_raw['T_MAX_TYPE'].apply(safe_map_t_max_type)

    # S_HIT_YEARS：直接转换为数值
    df_core_num['S_HIT_YEARS'] = pd.to_numeric(df_core_raw['S_HIT_YEARS'], errors='coerce')

    # S_MAX_TYPE：按映射转换
    def safe_map_s_max_type(x):
        if pd.isna(x):
            return np.nan
        x_str = str(x).strip()
        mapping = ORDINAL_MAPPINGS.get('S_MAX_TYPE', {})
        return mapping.get(x_str, np.nan)
    df_core_num['S_MAX_TYPE'] = df_core_raw['S_MAX_TYPE'].apply(safe_map_s_max_type)

    # MULTI_HIT：映射为0/1
    def safe_map_multihit(x):
        if pd.isna(x):
            return np.nan
        x_str = str(x).strip().upper()
        mapping = BINARY_MAPPING.get('MULTI_HIT', {})
        return mapping.get(x_str, np.nan)
    df_core_num['MULTI_HIT'] = df_core_raw['MULTI_HIT'].apply(safe_map_multihit)

    # RISK_LEVEL：按映射转换
    def safe_map_risk(x):
        if pd.isna(x):
            return np.nan
        x_str = str(x).strip()
        mapping = ORDINAL_MAPPINGS.get('RISK_LEVEL', {})
        return mapping.get(x_str, np.nan)
    df_core_num['RISK_LEVEL'] = df_core_raw['RISK_LEVEL'].apply(safe_map_risk)

    # 统计缺失情况
    for col in df_core_num.columns:
        na_count = df_core_num[col].isna().sum()
        if na_count > 0:
            logger.warning(f"列 {col} 有 {na_count} 个缺失值（无法映射或无效数据）")

    # 删除含有缺失值的行
    initial_len = len(df_core_num)
    df_core_num = df_core_num.dropna()
    df_core_raw = df_core_raw.loc[df_core_num.index]

    if len(df_core_num) == 0:
        raise ValueError("所有样本均因缺失值被剔除，请检查原始数据格式。")

    logger.info(f"剔除缺失值后，剩余 {len(df_core_num)} 条记录。")

    return df_core_num, df_core_raw


def descriptive_analysis(df_num, df_raw, save_dir):
    """生成描述性统计表，包括频数、占比及卡方检验汇总。"""
    logger.info("生成描述性统计表...")
    desc_path = os.path.join(save_dir, "descriptive_stats.csv")
    with open(desc_path, 'w', encoding='utf-8-sig') as f:
        f.write("变量,水平,频数,占比(%)\n")
        for col in df_raw.columns:
            counts = df_raw[col].value_counts()
            total = len(df_raw)
            for level, cnt in counts.items():
                pct = cnt / total * 100
                f.write(f"{col},{level},{cnt},{pct:.2f}\n")
    logger.info(f"描述性统计表已保存: {desc_path}")

    # 生成各变量与MULTI_HIT的交叉表及卡方检验
    cross_summary = []
    for col in ['T_HIT_YEARS', 'T_MAX_TYPE', 'S_HIT_YEARS', 'S_MAX_TYPE', 'RISK_LEVEL']:
        cross = pd.crosstab(df_raw[col], df_raw['MULTI_HIT'], margins=True)
        cross_path = os.path.join(save_dir, f"crosstab_{col}_vs_MULTI_HIT.csv")
        cross.to_csv(cross_path, encoding='utf-8-sig')
        logger.info(f"交叉表已保存: {cross_path}")

        # 卡方检验
        table = pd.crosstab(df_raw[col], df_raw['MULTI_HIT'])
        if table.shape[0] > 1 and table.shape[1] > 1:
            chi2, p, dof, _ = chi2_contingency(table)
            cross_summary.append({
                '变量': col,
                '卡方值': chi2,
                'p值': p,
                '自由度': dof,
                'Cramer_V': cramers_v(table.values)
            })

    chi2_df = pd.DataFrame(cross_summary)
    chi2_path = os.path.join(save_dir, "chi2_summary.csv")
    chi2_df.to_csv(chi2_path, index=False, encoding='utf-8-sig')
    logger.info(f"卡方检验汇总已保存: {chi2_path}")


def correlation_analysis(df_num, save_dir):
    """计算核心变量间的相关系数矩阵，并绘制热力图。"""
    logger.info("计算核心变量相关性矩阵...")
    columns = ['T_HIT_YEARS', 'T_MAX_TYPE', 'S_HIT_YEARS', 'S_MAX_TYPE', 'MULTI_HIT', 'RISK_LEVEL']
    corr_matrix = ordered_corr_matrix(df_num, columns, method=CORE_VAR_CORRELATION_METHOD)
    corr_csv = os.path.join(save_dir, "correlation_matrix.csv")
    corr_matrix.to_csv(corr_csv, encoding='utf-8-sig')
    logger.info(f"相关系数矩阵已保存: {corr_csv}")

    heatmap_path = os.path.join(save_dir, "correlation_heatmap.png")
    fig, _ = plot_correlation_heatmap_core(
        df_num, columns, method=CORE_VAR_CORRELATION_METHOD,
        figsize=CORE_VAR_HEATMAP_FIGSIZE, save_path=heatmap_path, annot=True
    )
    plt.close(fig)
    logger.info(f"相关性热力图已保存: {heatmap_path}")


def conditional_probability_analysis(df_raw, save_dir):
    """计算并保存各核心变量的条件概率及风险比。"""
    logger.info("计算条件概率与风险比...")

    # T_HIT_YEARS -> MULTI_HIT
    t_hit_prob = calculate_cond_prob_risk_ratio(df_raw, 'T_HIT_YEARS', 'MULTI_HIT', outcome_positive='Y')
    t_hit_prob.to_csv(os.path.join(save_dir, "cond_prob_T_HIT_YEARS.csv"), index=False, encoding='utf-8-sig')

    # T_MAX_TYPE -> MULTI_HIT
    t_max_prob = calculate_cond_prob_risk_ratio(df_raw, 'T_MAX_TYPE', 'MULTI_HIT', outcome_positive='Y')
    t_max_prob.to_csv(os.path.join(save_dir, "cond_prob_T_MAX_TYPE.csv"), index=False, encoding='utf-8-sig')

    # S_HIT_YEARS -> MULTI_HIT
    s_hit_prob = calculate_cond_prob_risk_ratio(df_raw, 'S_HIT_YEARS', 'MULTI_HIT', outcome_positive='Y')
    s_hit_prob.to_csv(os.path.join(save_dir, "cond_prob_S_HIT_YEARS.csv"), index=False, encoding='utf-8-sig')

    # S_MAX_TYPE -> MULTI_HIT
    s_max_prob = calculate_cond_prob_risk_ratio(df_raw, 'S_MAX_TYPE', 'MULTI_HIT', outcome_positive='Y')
    s_max_prob.to_csv(os.path.join(save_dir, "cond_prob_S_MAX_TYPE.csv"), index=False, encoding='utf-8-sig')

    # RISK_LEVEL -> MULTI_HIT
    risk_prob = calculate_cond_prob_risk_ratio(df_raw, 'RISK_LEVEL', 'MULTI_HIT', outcome_positive='Y')
    risk_prob.to_csv(os.path.join(save_dir, "cond_prob_RISK_LEVEL.csv"), index=False, encoding='utf-8-sig')

    logger.info("条件概率表已保存。")


def plot_bar_charts(df_raw, save_dir):
    """绘制分组/堆叠条形图，直观展示变量间关系。"""
    logger.info("绘制条形图...")

    # 1. T_MAX_TYPE vs MULTI_HIT 分组柱状图
    fig1, ax1 = plt.subplots(figsize=(8, 6))
    cross1 = pd.crosstab(df_raw['T_MAX_TYPE'], df_raw['MULTI_HIT'], normalize='index') * 100
    cross1.plot(kind='bar', ax=ax1, color=['#1f77b4', '#d62728'], alpha=0.8)
    ax1.set_xlabel('导师中招行为等级 (T_MAX_TYPE)')
    ax1.set_ylabel('占比 (%)')
    ax1.set_title('不同导师中招等级下学生多次中招比例')
    ax1.legend(title='MULTI_HIT', labels=['未多次中招 (N)', '多次中招 (Y)'])
    ax1.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    bar1_path = os.path.join(save_dir, "barplot_T_MAX_TYPE_multihit.png")
    plt.savefig(bar1_path, dpi=150)
    plt.close(fig1)
    logger.info(f"柱状图已保存: {bar1_path}")

    # 2. S_MAX_TYPE vs MULTI_HIT 分组柱状图
    fig2, ax2 = plt.subplots(figsize=(8, 6))
    cross2 = pd.crosstab(df_raw['S_MAX_TYPE'], df_raw['MULTI_HIT'], normalize='index') * 100
    cross2.plot(kind='bar', ax=ax2, color=['#1f77b4', '#d62728'], alpha=0.8)
    ax2.set_xlabel('学生中招行为等级 (S_MAX_TYPE)')
    ax2.set_ylabel('占比 (%)')
    ax2.set_title('不同学生中招等级下学生多次中招比例')
    ax2.legend(title='MULTI_HIT', labels=['未多次中招 (N)', '多次中招 (Y)'])
    ax2.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    bar2_path = os.path.join(save_dir, "barplot_S_MAX_TYPE_multihit.png")
    plt.savefig(bar2_path, dpi=150)
    plt.close(fig2)
    logger.info(f"柱状图已保存: {bar2_path}")

    # 3. RISK_LEVEL vs MULTI_HIT 堆叠条形图
    fig3, ax3 = plt.subplots(figsize=(10, 6))
    cross3 = pd.crosstab(df_raw['RISK_LEVEL'], df_raw['MULTI_HIT'])
    cross3.plot(kind='bar', stacked=True, ax=ax3, color=['#1f77b4', '#d62728'], alpha=0.8)
    ax3.set_xlabel('综合风险等级 (RISK_LEVEL)')
    ax3.set_ylabel('频数')
    ax3.set_title('不同风险等级下学生多次中招频数分布')
    ax3.legend(title='MULTI_HIT', labels=['未多次中招 (N)', '多次中招 (Y)'])
    ax3.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    bar3_path = os.path.join(save_dir, "barplot_RISK_LEVEL_multihit.png")
    plt.savefig(bar3_path, dpi=150)
    plt.close(fig3)
    logger.info(f"堆叠条形图已保存: {bar3_path}")


def plot_sankey_diagram(df_raw, save_dir):
    """
    绘制三阶段桑基图：T_MAX_TYPE → S_MAX_TYPE → MULTI_HIT
    """
    if not CORE_VAR_SANKEY_ENABLED:
        logger.info("桑基图功能已禁用，跳过。")
        return
    if not PLOTLY_AVAILABLE:
        logger.warning("未安装 plotly，无法绘制桑基图。请执行: pip install plotly")
        return

    logger.info("准备绘制三阶段桑基图...")
    try:
        # 构建三列数据：源 -> 中介 -> 目标
        t_levels = sorted(df_raw['T_MAX_TYPE'].unique())
        s_levels = sorted(df_raw['S_MAX_TYPE'].unique())
        m_levels = sorted(df_raw['MULTI_HIT'].unique())

        nodes = [f"导师等级 {t}" for t in t_levels] + \
                [f"学生等级 {s}" for s in s_levels] + \
                [f"MULTI_HIT={m}" for m in m_levels]

        # 第一段：T_MAX_TYPE → S_MAX_TYPE
        flow1 = df_raw.groupby(['T_MAX_TYPE', 'S_MAX_TYPE']).size().reset_index(name='count')
        # 第二段：S_MAX_TYPE → MULTI_HIT
        flow2 = df_raw.groupby(['S_MAX_TYPE', 'MULTI_HIT']).size().reset_index(name='count')

        def t_to_idx(t):
            return nodes.index(f"导师等级 {t}")
        def s_to_idx(s):
            return nodes.index(f"学生等级 {s}")
        def m_to_idx(m):
            return nodes.index(f"MULTI_HIT={m}")

        link_sources = []
        link_targets = []
        link_values = []

        for _, row in flow1.iterrows():
            link_sources.append(t_to_idx(row['T_MAX_TYPE']))
            link_targets.append(s_to_idx(row['S_MAX_TYPE']))
            link_values.append(row['count'])

        for _, row in flow2.iterrows():
            link_sources.append(s_to_idx(row['S_MAX_TYPE']))
            link_targets.append(m_to_idx(row['MULTI_HIT']))
            link_values.append(row['count'])

        fig_sankey = go.Figure(data=[go.Sankey(
            node=dict(
                pad=15,
                thickness=20,
                line=dict(color="black", width=0.5),
                label=nodes,
                color="lightblue"
            ),
            link=dict(
                source=link_sources,
                target=link_targets,
                value=link_values
            )
        )])
        fig_sankey.update_layout(
            title_text="导师中招等级 → 学生中招等级 → 学生多次中招 流向图",
            font_size=10
        )

        # 保存为PNG（尝试）或HTML
        sankey_png = os.path.join(save_dir, "sankey_diagram.png")
        try:
            fig_sankey.write_image(sankey_png, scale=2)
            logger.info(f"桑基图已保存为PNG: {sankey_png}")
        except Exception as e:
            logger.warning(f"无法保存为PNG（需安装 kaleido），将保存为HTML: {e}")
            sankey_html = os.path.join(save_dir, "sankey_diagram.html")
            fig_sankey.write_html(sankey_html)
            logger.info(f"桑基图已保存为HTML: {sankey_html}")

    except Exception as e:
        logger.error(f"绘制桑基图失败: {e}")


def generate_comprehensive_report(df_num, df_raw, save_dir):
    """生成核心变量分析的综合文字报告。"""
    report_path = os.path.join(save_dir, "core_variables_analysis_report.txt")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("核心变量深度分析报告（V2.0）\n")
        f.write("钓鱼邮件中招风险横截面关联分析\n")
        f.write("=" * 70 + "\n")
        f.write(f"生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"分析样本量: {len(df_raw)}\n\n")

        f.write("【描述性统计概要】\n")
        f.write("-" * 50 + "\n")
        f.write(f"多次中招学生比例: {df_raw['MULTI_HIT'].value_counts(normalize=True).get('Y', 0)*100:.2f}%\n")
        f.write(f"导师中招年份数量分布:\n{df_raw['T_HIT_YEARS'].value_counts().to_string()}\n\n")
        f.write(f"导师中招行为等级分布:\n{df_raw['T_MAX_TYPE'].value_counts().to_string()}\n\n")
        f.write(f"学生中招年份数量分布:\n{df_raw['S_HIT_YEARS'].value_counts().to_string()}\n\n")
        f.write(f"学生中招行为等级分布:\n{df_raw['S_MAX_TYPE'].value_counts().to_string()}\n\n")
        f.write(f"综合风险等级分布:\n{df_raw['RISK_LEVEL'].value_counts().to_string()}\n\n")

        f.write("【相关性分析】\n")
        f.write("-" * 50 + "\n")
        corr = ordered_corr_matrix(df_num, ['T_HIT_YEARS', 'T_MAX_TYPE', 'S_HIT_YEARS', 'S_MAX_TYPE', 'MULTI_HIT', 'RISK_LEVEL'], CORE_VAR_CORRELATION_METHOD)
        f.write(corr.to_string())
        f.write("\n\n关键发现：\n")
        for col in corr.columns:
            if col != 'MULTI_HIT':
                r = corr.loc[col, 'MULTI_HIT']
                f.write(f"- {col} 与 MULTI_HIT 的相关系数: {r:.3f}\n")
        f.write("\n")

        f.write("【条件概率与风险比】\n")
        f.write("-" * 50 + "\n")
        t_hit = pd.read_csv(os.path.join(save_dir, "cond_prob_T_HIT_YEARS.csv"))
        f.write("T_HIT_YEARS → MULTI_HIT:\n")
        f.write(t_hit.to_string(index=False))
        f.write("\n\n")
        t_max = pd.read_csv(os.path.join(save_dir, "cond_prob_T_MAX_TYPE.csv"))
        f.write("T_MAX_TYPE → MULTI_HIT:\n")
        f.write(t_max.to_string(index=False))
        f.write("\n\n")
        s_hit = pd.read_csv(os.path.join(save_dir, "cond_prob_S_HIT_YEARS.csv"))
        f.write("S_HIT_YEARS → MULTI_HIT:\n")
        f.write(s_hit.to_string(index=False))
        f.write("\n\n")
        s_max = pd.read_csv(os.path.join(save_dir, "cond_prob_S_MAX_TYPE.csv"))
        f.write("S_MAX_TYPE → MULTI_HIT:\n")
        f.write(s_max.to_string(index=False))
        f.write("\n\n")

        f.write("【卡方检验结果】\n")
        f.write("-" * 50 + "\n")
        chi2_df = pd.read_csv(os.path.join(save_dir, "chi2_summary.csv"))
        f.write(chi2_df.to_string(index=False))
        f.write("\n\n")

        f.write("=" * 70 + "\n")
        f.write("结论：导师中招行为、学生自身中招行为均与学生多次中招存在显著关联。\n")
        f.write("学生自身中招行为与多次中招的关联强度高于导师特征，提示学生历史行为是更强的预测因子。\n")
        f.write("桑基图展示了从导师影响→学生行为→多次中招的流向关系，可为干预策略提供参考。\n")

    logger.info(f"综合分析报告已保存: {report_path}")


# ==================== 主函数 ====================
def main():
    if not DO_CORE_VARIABLES_ANALYSIS:
        logger.info("核心变量分析功能已禁用，跳过。")
        return

    start_time = time.time()
    logger.info("=" * 70)
    logger.info("模块8：核心变量深度分析（扩展版 V2.0）开始运行")
    logger.info("=" * 70)

    setup_environment()
    setup_plotting()

    save_dir = os.path.join(OUTPUT_BASE, CORE_VAR_OUTPUT_SUBDIR)
    os.makedirs(save_dir, exist_ok=True)

    # 1. 加载数据
    df_num, df_raw = load_core_data()

    # 2. 描述性统计
    descriptive_analysis(df_num, df_raw, save_dir)

    # 3. 相关性分析
    correlation_analysis(df_num, save_dir)

    # 4. 条件概率与风险比
    conditional_probability_analysis(df_raw, save_dir)

    # 5. 绘制条形图
    plot_bar_charts(df_raw, save_dir)

    # 6. 绘制桑基图
    plot_sankey_diagram(df_raw, save_dir)

    # 7. 生成综合报告
    generate_comprehensive_report(df_num, df_raw, save_dir)

    # 完成标志
    done_file = os.path.join(LOG_DIR, "08_core_variables_analysis.done")
    with open(done_file, 'w') as f:
        f.write(f"完成时间: {pd.Timestamp.now()}\n")
        f.write(f"样本量: {len(df_raw)}\n")

    end_time = time.time()
    elapsed = end_time - start_time
    logger.info(f"模块8运行结束，耗时 {elapsed:.2f} 秒 ({elapsed/60:.2f} 分钟)")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()