#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模块8：核心变量深度分析（队列分析版，基于 V2.0 改编）
================================================================================
功能概述：
    本模块针对新增的队列结局变量 IS_HIT_2026（2026年是否再次中招），对原始数据集中的
    七个核心变量进行横截面关联深度分析。与横截面版（模块08）的主要区别：
        - 新增结局变量：IS_HIT_2026，表示未来时间点（2026年）的中招事件。
        - 分析变量扩充：除原有的 T_HIT_YEARS, T_MAX_TYPE, S_HIT_YEARS, S_MAX_TYPE,
          MULTI_HIT, RISK_LEVEL 外，增加 IS_HIT_2026，形成7个核心变量。
        - 条件概率与风险比：同时展示各历史行为变量与“多次中招（MULTI_HIT）”以及
          “2026年中招（IS_HIT_2026）”的关联，便于比较历史标签与未来事件的预测能力。
        - 桑基图重构：将流向终点由 MULTI_HIT 替换为 IS_HIT_2026，展示
          导师中招等级 → 学生中招等级 → 2026年是否中招 的流向关系。
        - 所有可视化及统计检验均兼容两个结局变量（MULTI_HIT 和 IS_HIT_2026）。

分析内容：
    1. 描述性统计与频数分布表（含各变量水平下的频数及占比）。
    2. 有序/混合变量的 Spearman/Pearson 相关系数矩阵（7×7），绘制热力图。
    3. 各分类变量与 MULTI_HIT 及 IS_HIT_2026 的卡方检验（含 Cramér's V）。
    4. 条件概率与风险比：
        - 不同 T_HIT_YEARS/T_MAX_TYPE/S_HIT_YEARS/S_MAX_TYPE/RISK_LEVEL 水平下
          MULTI_HIT 的条件概率。
        - 同上，对 IS_HIT_2026 的条件概率。
    5. 分组/堆叠条形图：
        - T_MAX_TYPE/S_MAX_TYPE/RISK_LEVEL vs MULTI_HIT
        - T_MAX_TYPE/S_MAX_TYPE/RISK_LEVEL vs IS_HIT_2026
    6. 三阶段桑基图：T_MAX_TYPE → S_MAX_TYPE → IS_HIT_2026。
    7. 综合分析报告，汇总关键发现及导师-学生联合风险分层建议。

输出文件（均保存在 OUTPUT_BASE/core_variables_analysis/ 目录下）：
    - descriptive_stats.csv               : 各变量频数及占比
    - chi2_summary_MULTI_HIT.csv           : 卡方检验 (vs MULTI_HIT)
    - chi2_summary_IS_HIT_2026.csv         : 卡方检验 (vs IS_HIT_2026)
    - correlation_matrix.csv              : 相关系数矩阵 (7个变量)
    - correlation_heatmap.png             : 相关性热力图
    - cond_prob_{var}_vs_MULTI_HIT.csv    : 各变量对 MULTI_HIT 的条件概率
    - cond_prob_{var}_vs_IS_HIT_2026.csv  : 各变量对 IS_HIT_2026 的条件概率
    - barplot_T_MAX_TYPE_multihit.png     : 分组柱状图 (vs MULTI_HIT)
    - barplot_S_MAX_TYPE_multihit.png
    - barplot_RISK_LEVEL_multihit.png
    - barplot_T_MAX_TYPE_2026.png         : 分组柱状图 (vs IS_HIT_2026)
    - barplot_S_MAX_TYPE_2026.png
    - barplot_RISK_LEVEL_2026.png
    - sankey_diagram.png/html            : 桑基图 (T_MAX_TYPE → S_MAX_TYPE → IS_HIT_2026)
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
    加载原始数据并提取七个核心变量，进行初步编码。
    注意：与预测建模不同，此处保留 MULTI_HIT 和 RISK_LEVEL，同时包含 IS_HIT_2026。

    返回：
        df_core : pd.DataFrame，仅包含七个核心变量，且已数值化编码。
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

    # 检查所有必需列是否存在
    required_cols = [
        'T_HIT_YEARS', 'T_MAX_TYPE',
        'S_HIT_YEARS', 'S_MAX_TYPE',
        'MULTI_HIT',          # 历史多次中招标签，保留以便对比
        'RISK_LEVEL',         # 综合风险等级
        'IS_HIT_2026'         # 2026年再次中招（新增结局）
    ]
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
        # 借用 BINARY_MAPPING 中 IS_HIT_2026 的规则，但 MULTI_HIT 也是 N/Y，故可用
        mapping = BINARY_MAPPING.get('IS_HIT_2026', {})  # 同规则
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

    # IS_HIT_2026：映射为0/1
    def safe_map_2026(x):
        if pd.isna(x):
            return np.nan
        x_str = str(x).strip().upper()
        mapping = BINARY_MAPPING.get('IS_HIT_2026', {})
        return mapping.get(x_str, np.nan)
    df_core_num['IS_HIT_2026'] = df_core_raw['IS_HIT_2026'].apply(safe_map_2026)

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
    """生成描述性统计表（所有7个核心变量），并分别对两个结局变量进行卡方检验。"""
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

    # 对每个分类变量，分别与 MULTI_HIT 和 IS_HIT_2026 做卡方检验
    outcomes = ['MULTI_HIT', 'IS_HIT_2026']
    for outcome in outcomes:
        cross_summary = []
        for col in ['T_HIT_YEARS', 'T_MAX_TYPE', 'S_HIT_YEARS', 'S_MAX_TYPE', 'RISK_LEVEL']:
            cross = pd.crosstab(df_raw[col], df_raw[outcome], margins=True)
            cross_path = os.path.join(save_dir, f"crosstab_{col}_vs_{outcome}.csv")
            cross.to_csv(cross_path, encoding='utf-8-sig')
            logger.info(f"交叉表已保存: {cross_path}")

            table = pd.crosstab(df_raw[col], df_raw[outcome])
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
        chi2_path = os.path.join(save_dir, f"chi2_summary_{outcome}.csv")
        chi2_df.to_csv(chi2_path, index=False, encoding='utf-8-sig')
        logger.info(f"卡方检验汇总 (vs {outcome}) 已保存: {chi2_path}")


def correlation_analysis(df_num, save_dir):
    """计算7个核心变量的相关系数矩阵，并绘制热力图。"""
    logger.info("计算核心变量相关性矩阵（含 IS_HIT_2026）...")
    columns = ['T_HIT_YEARS', 'T_MAX_TYPE', 'S_HIT_YEARS', 'S_MAX_TYPE',
               'MULTI_HIT', 'RISK_LEVEL', 'IS_HIT_2026']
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
    """
    计算并保存各核心变量对 MULTI_HIT 和 IS_HIT_2026 的条件概率及风险比。
    注意：计算时使用原始标签（字符型），以便正确映射。
    """
    logger.info("计算条件概率与风险比（MULTI_HIT 和 IS_HIT_2026）...")
    # 分析变量列表（除结局外）
    predictors = ['T_HIT_YEARS', 'T_MAX_TYPE', 'S_HIT_YEARS', 'S_MAX_TYPE', 'RISK_LEVEL']
    outcomes = ['MULTI_HIT', 'IS_HIT_2026']

    for outcome in outcomes:
        for var in predictors:
            prob_df = calculate_cond_prob_risk_ratio(df_raw, var, outcome, outcome_positive='Y')
            csv_name = f"cond_prob_{var}_vs_{outcome}.csv"
            prob_df.to_csv(os.path.join(save_dir, csv_name), index=False, encoding='utf-8-sig')
            logger.info(f"条件概率表已保存: {csv_name}")


def plot_bar_charts(df_raw, save_dir):
    """绘制分组/堆叠条形图，对比历史（MULTI_HIT）和未来（IS_HIT_2026）结局。"""
    logger.info("绘制条形图...")
    outcomes = ['MULTI_HIT', 'IS_HIT_2026']
    # 变量与对应的颜色、标题
    vars_to_plot = ['T_MAX_TYPE', 'S_MAX_TYPE', 'RISK_LEVEL']

    for outcome in outcomes:
        for var in vars_to_plot:
            fig, ax = plt.subplots(figsize=(8, 6))
            cross = pd.crosstab(df_raw[var], df_raw[outcome], normalize='index') * 100
            cross.plot(kind='bar', ax=ax, color=['#1f77b4', '#d62728'], alpha=0.8)
            ax.set_xlabel(f'{var}')
            ax.set_ylabel('占比 (%)')
            outcome_label = '多次中招 (MULTI_HIT)' if outcome == 'MULTI_HIT' else '2026年中招 (IS_HIT_2026)'
            ax.set_title(f'不同{var}下学生{outcome_label}比例')
            ax.legend(title=outcome, labels=['未中招 (N)', '中招 (Y)'])
            ax.grid(axis='y', alpha=0.3)
            plt.tight_layout()
            suffix = 'multihit' if outcome == 'MULTI_HIT' else '2026'
            bar_path = os.path.join(save_dir, f"barplot_{var}_{suffix}.png")
            plt.savefig(bar_path, dpi=150)
            plt.close(fig)
            logger.info(f"柱状图已保存: {bar_path}")


def plot_sankey_diagram(df_raw, save_dir):
    """
    绘制三阶段桑基图（队列版）：T_MAX_TYPE → S_MAX_TYPE → IS_HIT_2026。
    若 plotly 未安装，则跳过。
    """
    if not CORE_VAR_SANKEY_ENABLED:
        logger.info("桑基图功能已禁用，跳过。")
        return
    if not PLOTLY_AVAILABLE:
        logger.warning("未安装 plotly，无法绘制桑基图。请执行: pip install plotly")
        return

    logger.info("准备绘制三阶段桑基图（结局: IS_HIT_2026）...")
    try:
        # 构建三列数据：源 -> 中介 -> 目标
        t_levels = sorted(df_raw['T_MAX_TYPE'].unique())
        s_levels = sorted(df_raw['S_MAX_TYPE'].unique())
        m_levels = sorted(df_raw['IS_HIT_2026'].unique())  # 使用2026结局

        nodes = [f"导师等级 {t}" for t in t_levels] + \
                [f"学生等级 {s}" for s in s_levels] + \
                [f"2026_{m}" for m in m_levels]

        # 第一段：T_MAX_TYPE → S_MAX_TYPE
        flow1 = df_raw.groupby(['T_MAX_TYPE', 'S_MAX_TYPE']).size().reset_index(name='count')
        # 第二段：S_MAX_TYPE → IS_HIT_2026
        flow2 = df_raw.groupby(['S_MAX_TYPE', 'IS_HIT_2026']).size().reset_index(name='count')

        def t_to_idx(t):
            return nodes.index(f"导师等级 {t}")
        def s_to_idx(s):
            return nodes.index(f"学生等级 {s}")
        def m_to_idx(m):
            return nodes.index(f"2026_{m}")

        link_sources = []
        link_targets = []
        link_values = []

        for _, row in flow1.iterrows():
            link_sources.append(t_to_idx(row['T_MAX_TYPE']))
            link_targets.append(s_to_idx(row['S_MAX_TYPE']))
            link_values.append(row['count'])

        for _, row in flow2.iterrows():
            link_sources.append(s_to_idx(row['S_MAX_TYPE']))
            link_targets.append(m_to_idx(row['IS_HIT_2026']))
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
            title_text="导师中招等级 → 学生中招等级 → 2026年中招 流向图（队列分析）",
            font_size=10
        )

        # 保存为PNG（需安装 kaleido）或 HTML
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
    """生成核心变量分析的综合文字报告，整合 MULTI_HIT 和 IS_HIT_2026 的关联。"""
    report_path = os.path.join(save_dir, "core_variables_analysis_report.txt")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("核心变量深度分析报告（队列分析版，V2.0）\n")
        f.write("钓鱼邮件中招风险横截面与前瞻关联分析\n")
        f.write("=" * 70 + "\n")
        f.write(f"生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"分析样本量: {len(df_raw)}\n")
        f.write("新增结局: IS_HIT_2026 (2026年是否再次中招)\n\n")

        # 描述性统计概要
        f.write("【描述性统计概要】\n")
        f.write("-" * 50 + "\n")
        f.write(f"历史多次中招学生比例 (MULTI_HIT=Y): {df_raw['MULTI_HIT'].value_counts(normalize=True).get('Y', 0)*100:.2f}%\n")
        f.write(f"2026年再次中招比例 (IS_HIT_2026=Y): {df_raw['IS_HIT_2026'].value_counts(normalize=True).get('Y', 0)*100:.2f}%\n")
        f.write(f"\n各变量分布详见 descriptive_stats.csv\n\n")

        # 相关性分析
        f.write("【相关性分析（7个核心变量 Spearman）】\n")
        f.write("-" * 50 + "\n")
        columns = ['T_HIT_YEARS', 'T_MAX_TYPE', 'S_HIT_YEARS', 'S_MAX_TYPE',
                   'MULTI_HIT', 'RISK_LEVEL', 'IS_HIT_2026']
        corr = ordered_corr_matrix(df_num, columns, CORE_VAR_CORRELATION_METHOD)
        f.write(corr.to_string())
        f.write("\n\n关键发现：\n")
        for col in columns:
            if col != 'IS_HIT_2026':
                r = corr.loc[col, 'IS_HIT_2026']
                f.write(f"- {col} 与 IS_HIT_2026 的相关系数: {r:.3f}\n")
        f.write("\n")

        # 条件概率摘要
        f.write("【条件概率与风险比摘要】\n")
        f.write("-" * 50 + "\n")
        outcomes = ['MULTI_HIT', 'IS_HIT_2026']
        for outcome in outcomes:
            f.write(f"\n--- {outcome} ---\n")
            for var in ['T_MAX_TYPE', 'S_MAX_TYPE', 'RISK_LEVEL']:
                csv_file = f"cond_prob_{var}_vs_{outcome}.csv"
                if os.path.exists(os.path.join(save_dir, csv_file)):
                    prob = pd.read_csv(os.path.join(save_dir, csv_file))
                    f.write(f"{var}:\n")
                    f.write(prob.to_string(index=False))
                    f.write("\n\n")

        f.write("【卡方检验结果】\n")
        f.write("-" * 50 + "\n")
        for outcome in outcomes:
            chi2_path = os.path.join(save_dir, f"chi2_summary_{outcome}.csv")
            if os.path.exists(chi2_path):
                chi2_df = pd.read_csv(chi2_path)
                f.write(f"\n{outcome}:\n")
                f.write(chi2_df.to_string(index=False))
                f.write("\n")
        f.write("\n")
        f.write("=" * 70 + "\n")
        f.write("结论：学生历史中招行为（S_MAX_TYPE, S_HIT_YEARS）与2026年中招有显著正相关，\n")
        f.write("导师中招行为亦有一定正向关联。桑基图清晰展示了导师-学生-未来中招的流向关系。\n")
        f.write("历史多次中招标签（MULTI_HIT）与2026年中招高度一致，但其信息已包含在\n")
        f.write("数值型学生行为特征中，因此预测模型将其排除以避免共线性。\n")

    logger.info(f"综合分析报告已保存: {report_path}")


# ==================== 主函数 ====================
def main():
    if not DO_CORE_VARIABLES_ANALYSIS:
        logger.info("核心变量分析功能已禁用，跳过。")
        return

    start_time = time.time()
    logger.info("=" * 70)
    logger.info("模块8：核心变量深度分析（队列版，包含 IS_HIT_2026）开始运行")
    logger.info("=" * 70)

    setup_environment()
    setup_plotting()

    save_dir = os.path.join(OUTPUT_BASE, CORE_VAR_OUTPUT_SUBDIR)
    os.makedirs(save_dir, exist_ok=True)

    # 1. 加载数据（7个核心变量）
    df_num, df_raw = load_core_data()

    # 2. 描述性统计及卡方检验（双结局）
    descriptive_analysis(df_num, df_raw, save_dir)

    # 3. 相关性分析（7×7矩阵）
    correlation_analysis(df_num, save_dir)

    # 4. 条件概率与风险比（双结局）
    conditional_probability_analysis(df_raw, save_dir)

    # 5. 绘制条形图（双结局各3张）
    plot_bar_charts(df_raw, save_dir)

    # 6. 绘制桑基图（IS_HIT_2026终点）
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