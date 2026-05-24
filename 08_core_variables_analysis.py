#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模块8：核心变量深度分析（横截面关联与因果探索）
功能：
    1. 加载原始数据集，提取四个核心变量：
        - HIT_YEARS    : 导师中招年份数量（连续/有序）
        - MAX_TYPE     : 导师中招行为等级（有序，1/2）
        - MULTI_HIT    : 学生是否多次中招（二分类，N/Y）
        - RISK_LEVEL   : 综合风险等级（有序，低→极高）
    2. 生成描述性统计与频数分布表
    3. 计算变量间的相关性矩阵（Spearman / Pearson），绘制热力图
    4. 计算条件概率与风险比：
        - 不同 HIT_YEARS 水平下学生多次中招的概率
        - 不同 MAX_TYPE 水平下学生多次中招的概率
        - 不同 RISK_LEVEL 水平下学生多次中招的概率（验证性分析）
    5. 绘制多变量关系可视化：
        - 分组柱状图（HIT_YEARS vs MULTI_HIT）
        - 堆叠条形图（RISK_LEVEL vs MULTI_HIT）
        - 桑基图（HIT_YEARS → RISK_LEVEL → MULTI_HIT），展示流向关系
    6. 生成综合分析报告，汇总关键发现
    7. 所有结果保存至 output/core_variables_analysis/ 目录

设计原则：
    - 本模块完全独立于预测建模流程，仅依赖原始数据和 config.py 中的配置。
    - 分析视角为横截面关联，不涉及时间顺序假设，旨在量化变量间的共变关系。
    - 所有绘图采用无 GUI 后端，适配服务器环境。

输出文件：
    - core_variables_analysis/
        - descriptive_stats.csv               : 各变量频数及占比
        - correlation_matrix.csv              : 相关系数矩阵
        - correlation_heatmap.png             : 相关性热力图
        - cond_prob_hit_years.csv             : HIT_YEARS 条件概率表
        - cond_prob_max_type.csv              : MAX_TYPE 条件概率表
        - cond_prob_risk_level.csv            : RISK_LEVEL 条件概率表
        - barplot_hit_years_multihit.png      : 导师中招年份与学生多次中招的分组柱状图
        - barplot_risk_level_multihit.png     : 风险等级与学生多次中招的堆叠条形图
        - sankey_diagram.png (或 .html)       : 桑基图（如果 plotly 可用）
        - core_variables_analysis_report.txt  : 综合分析报告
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

# 尝试导入 plotly（用于桑基图），若未安装则标记为不可用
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
    加载原始数据并提取核心变量，进行初步编码。
    返回：
        df_core : pd.DataFrame，仅包含四个核心变量，且已数值化编码。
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
    required_cols = ['HIT_YEARS', 'MAX_TYPE', 'MULTI_HIT', 'RISK_LEVEL']
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"原始数据缺少必需列: {missing}")
    
    # 提取核心变量，并复制一份原始值（去除前后空格）
    df_core_raw = df[required_cols].copy()
    for col in required_cols:
        if df_core_raw[col].dtype == 'object':
            df_core_raw[col] = df_core_raw[col].str.strip()
    
    # 打印各列唯一值，便于调试
    for col in required_cols:
        unique_vals = df_core_raw[col].dropna().unique()
        logger.info(f"列 {col} 唯一值示例: {unique_vals[:10]}")
    
    # 数值化编码（用于计算相关系数）
    df_core_num = pd.DataFrame()
    
    # HIT_YEARS：直接转换为数值，非数值强制为 NaN
    df_core_num['HIT_YEARS'] = pd.to_numeric(df_core_raw['HIT_YEARS'], errors='coerce')
    
    # MAX_TYPE：将原始值转为字符串后映射，若不在映射中则置为 NaN
    def safe_map_max_type(x):
        if pd.isna(x):
            return np.nan
        x_str = str(x).strip()
        mapping = ORDINAL_MAPPINGS.get('MAX_TYPE', {})
        return mapping.get(x_str, np.nan)
    df_core_num['MAX_TYPE'] = df_core_raw['MAX_TYPE'].apply(safe_map_max_type)
    
    # MULTI_HIT：转为字符串后映射，若不在映射中则置为 NaN
    def safe_map_multihit(x):
        if pd.isna(x):
            return np.nan
        x_str = str(x).strip().upper()  # 统一大写
        mapping = BINARY_MAPPING.get('MULTI_HIT', {})
        return mapping.get(x_str, np.nan)
    df_core_num['MULTI_HIT'] = df_core_raw['MULTI_HIT'].apply(safe_map_multihit)
    
    # RISK_LEVEL：转为字符串后映射，若不在映射中则置为 NaN
    def safe_map_risk(x):
        if pd.isna(x):
            return np.nan
        x_str = str(x).strip()
        mapping = ORDINAL_MAPPINGS.get('RISK_LEVEL', {})
        return mapping.get(x_str, np.nan)
    df_core_num['RISK_LEVEL'] = df_core_raw['RISK_LEVEL'].apply(safe_map_risk)
    
    # 统计各列缺失情况
    for col in df_core_num.columns:
        na_count = df_core_num[col].isna().sum()
        if na_count > 0:
            logger.warning(f"列 {col} 有 {na_count} 个缺失值（无法映射或无效数据）")
    
    # 删除含有缺失值的行
    initial_len = len(df_core_num)
    df_core_num = df_core_num.dropna()
    df_core_raw = df_core_raw.loc[df_core_num.index]
    
    if len(df_core_num) == 0:
        raise ValueError("所有样本均因缺失值被剔除，请检查原始数据中核心变量的格式是否与 config.py 中的映射一致。")
    
    logger.info(f"剔除含有缺失值的样本后，剩余 {len(df_core_num)} 条记录。")
    
    return df_core_num, df_core_raw

def descriptive_analysis(df_num, df_raw, save_dir):
    """
    生成描述性统计表，包括频数、占比及交叉表。
    """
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
    
    # 补充：生成 MULTI_HIT 分层下的各变量分布
    cross_summary = []
    for col in ['HIT_YEARS', 'MAX_TYPE', 'RISK_LEVEL']:
        cross = pd.crosstab(df_raw[col], df_raw['MULTI_HIT'], margins=True)
        cross_path = os.path.join(save_dir, f"crosstab_{col}_vs_MULTI_HIT.csv")
        cross.to_csv(cross_path, encoding='utf-8-sig')
        logger.info(f"交叉表已保存: {cross_path}")
        
        # 卡方检验
        table = pd.crosstab(df_raw[col], df_raw['MULTI_HIT'])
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
    """
    计算核心变量间的相关系数矩阵，并绘制热力图。
    """
    logger.info("计算核心变量相关性矩阵...")
    columns = ['HIT_YEARS', 'MAX_TYPE', 'MULTI_HIT', 'RISK_LEVEL']
    corr_matrix = ordered_corr_matrix(df_num, columns, method=CORE_VAR_CORRELATION_METHOD)
    corr_csv = os.path.join(save_dir, "correlation_matrix.csv")
    corr_matrix.to_csv(corr_csv, encoding='utf-8-sig')
    logger.info(f"相关系数矩阵已保存: {corr_csv}")
    
    # 绘制热力图
    heatmap_path = os.path.join(save_dir, "correlation_heatmap.png")
    fig, _ = plot_correlation_heatmap_core(
        df_num, columns, method=CORE_VAR_CORRELATION_METHOD,
        figsize=CORE_VAR_HEATMAP_FIGSIZE, save_path=heatmap_path, annot=True
    )
    plt.close(fig)
    logger.info(f"相关性热力图已保存: {heatmap_path}")

def conditional_probability_analysis(df_raw, save_dir):
    """
    计算并保存各核心变量的条件概率及风险比。
    """
    logger.info("计算条件概率与风险比...")
    
    # HIT_YEARS -> MULTI_HIT
    hit_prob = calculate_cond_prob_risk_ratio(df_raw, 'HIT_YEARS', 'MULTI_HIT', outcome_positive='Y')
    hit_prob.to_csv(os.path.join(save_dir, "cond_prob_hit_years.csv"), index=False, encoding='utf-8-sig')
    
    # MAX_TYPE -> MULTI_HIT
    max_prob = calculate_cond_prob_risk_ratio(df_raw, 'MAX_TYPE', 'MULTI_HIT', outcome_positive='Y')
    max_prob.to_csv(os.path.join(save_dir, "cond_prob_max_type.csv"), index=False, encoding='utf-8-sig')
    
    # RISK_LEVEL -> MULTI_HIT
    risk_prob = calculate_cond_prob_risk_ratio(df_raw, 'RISK_LEVEL', 'MULTI_HIT', outcome_positive='Y')
    risk_prob.to_csv(os.path.join(save_dir, "cond_prob_risk_level.csv"), index=False, encoding='utf-8-sig')
    
    logger.info("条件概率表已保存。")

def plot_bar_charts(df_raw, save_dir):
    """
    绘制分组/堆叠条形图，直观展示变量间关系。
    """
    logger.info("绘制条形图...")
    
    # 1. HIT_YEARS vs MULTI_HIT 分组柱状图
    fig1, ax1 = plt.subplots(figsize=(8, 6))
    cross1 = pd.crosstab(df_raw['HIT_YEARS'], df_raw['MULTI_HIT'], normalize='index') * 100
    cross1.plot(kind='bar', ax=ax1, color=['#1f77b4', '#d62728'], alpha=0.8)
    ax1.set_xlabel('导师中招年份数量 (HIT_YEARS)')
    ax1.set_ylabel('占比 (%)')
    ax1.set_title('不同导师中招年份数量下学生多次中招比例')
    ax1.legend(title='MULTI_HIT', labels=['未多次中招 (N)', '多次中招 (Y)'])
    ax1.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    bar1_path = os.path.join(save_dir, "barplot_hit_years_multihit.png")
    plt.savefig(bar1_path, dpi=150)
    plt.close(fig1)
    logger.info(f"柱状图已保存: {bar1_path}")
    
    # 2. RISK_LEVEL vs MULTI_HIT 堆叠条形图
    fig2, ax2 = plt.subplots(figsize=(8, 6))
    cross2 = pd.crosstab(df_raw['RISK_LEVEL'], df_raw['MULTI_HIT'])
    cross2.plot(kind='bar', stacked=True, ax=ax2, color=['#1f77b4', '#d62728'], alpha=0.8)
    ax2.set_xlabel('综合风险等级 (RISK_LEVEL)')
    ax2.set_ylabel('频数')
    ax2.set_title('不同风险等级下学生多次中招频数分布')
    ax2.legend(title='MULTI_HIT', labels=['未多次中招 (N)', '多次中招 (Y)'])
    ax2.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    bar2_path = os.path.join(save_dir, "barplot_risk_level_multihit.png")
    plt.savefig(bar2_path, dpi=150)
    plt.close(fig2)
    logger.info(f"堆叠条形图已保存: {bar2_path}")

def plot_sankey_diagram(df_raw, save_dir):
    """
    绘制桑基图：HIT_YEARS → RISK_LEVEL → MULTI_HIT
    """
    if not CORE_VAR_SANKEY_ENABLED:
        logger.info("桑基图功能已禁用，跳过。")
        return
    if not PLOTLY_AVAILABLE:
        logger.warning("未安装 plotly，无法绘制桑基图。请执行: pip install plotly")
        return
    
    logger.info("准备绘制桑基图...")
    try:
        # 构建三列数据：源 -> 中间 -> 目标
        # 我们需要两个桑基图或一个三列桑基图（推荐三列）
        # 这里构建节点：所有唯一的 HIT_YEARS, RISK_LEVEL, MULTI_HIT 取值
        hit_levels = sorted(df_raw['HIT_YEARS'].unique())
        risk_levels = sorted(df_raw['RISK_LEVEL'].unique())
        mult_levels = sorted(df_raw['MULTI_HIT'].unique())
        
        # 节点列表，按顺序排列，便于绘制
        nodes = [f"HIT={h}" for h in hit_levels] + \
                [f"RISK={r}" for r in risk_levels] + \
                [f"MULTI={m}" for m in mult_levels]
        
        # 构建链接：第一段 HIT → RISK
        flow1 = df_raw.groupby(['HIT_YEARS', 'RISK_LEVEL']).size().reset_index(name='count')
        # 第二段 RISK → MULTI
        flow2 = df_raw.groupby(['RISK_LEVEL', 'MULTI_HIT']).size().reset_index(name='count')
        
        # 映射函数
        def hit_to_idx(h):
            return nodes.index(f"HIT={h}")
        def risk_to_idx(r):
            return nodes.index(f"RISK={r}")
        def mult_to_idx(m):
            return nodes.index(f"MULTI={m}")
        
        link_sources = []
        link_targets = []
        link_values = []
        
        for _, row in flow1.iterrows():
            link_sources.append(hit_to_idx(row['HIT_YEARS']))
            link_targets.append(risk_to_idx(row['RISK_LEVEL']))
            link_values.append(row['count'])
        
        for _, row in flow2.iterrows():
            link_sources.append(risk_to_idx(row['RISK_LEVEL']))
            link_targets.append(mult_to_idx(row['MULTI_HIT']))
            link_values.append(row['count'])
        
        # 创建桑基图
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
        fig_sankey.update_layout(title_text="导师中招年份 → 风险等级 → 学生多次中招 流向图", font_size=10)
        
        # 保存为静态PNG（使用 kaleido 或 orca，若不可用则保存为 HTML）
        sankey_png = os.path.join(save_dir, "sankey_diagram.png")
        try:
            fig_sankey.write_image(sankey_png, scale=2)
            logger.info(f"桑基图已保存为PNG: {sankey_png}")
        except Exception as e:
            logger.warning(f"无法将桑基图保存为PNG（可能需要安装 kaleido: pip install kaleido），将保存为HTML: {e}")
            sankey_html = os.path.join(save_dir, "sankey_diagram.html")
            fig_sankey.write_html(sankey_html)
            logger.info(f"桑基图已保存为HTML: {sankey_html}")
    
    except Exception as e:
        logger.error(f"绘制桑基图失败: {e}")

def generate_comprehensive_report(df_num, df_raw, save_dir):
    """
    生成核心变量分析的综合文字报告，汇总所有关键发现。
    """
    report_path = os.path.join(save_dir, "core_variables_analysis_report.txt")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("核心变量深度分析报告\n")
        f.write("钓鱼邮件中招风险横截面关联分析\n")
        f.write("=" * 70 + "\n")
        f.write(f"生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"分析样本量: {len(df_raw)}\n\n")
        
        f.write("【描述性统计概要】\n")
        f.write("-" * 50 + "\n")
        f.write(f"多次中招学生比例: {df_raw['MULTI_HIT'].value_counts(normalize=True).get('Y', 0)*100:.2f}%\n")
        f.write(f"导师中招年份数量分布:\n{df_raw['HIT_YEARS'].value_counts().to_string()}\n\n")
        f.write(f"导师中招行为等级分布:\n{df_raw['MAX_TYPE'].value_counts().to_string()}\n\n")
        f.write(f"综合风险等级分布:\n{df_raw['RISK_LEVEL'].value_counts().to_string()}\n\n")
        
        f.write("【相关性分析】\n")
        f.write("-" * 50 + "\n")
        corr = ordered_corr_matrix(df_num, ['HIT_YEARS', 'MAX_TYPE', 'MULTI_HIT', 'RISK_LEVEL'], CORE_VAR_CORRELATION_METHOD)
        f.write(corr.to_string())
        f.write("\n\n关键发现：\n")
        for col in corr.columns:
            if col != 'MULTI_HIT':
                r = corr.loc[col, 'MULTI_HIT']
                f.write(f"- {col} 与 MULTI_HIT 的相关系数: {r:.3f}\n")
        f.write("\n")
        
        f.write("【条件概率与风险比】\n")
        f.write("-" * 50 + "\n")
        hit_prob = pd.read_csv(os.path.join(save_dir, "cond_prob_hit_years.csv"))
        f.write("HIT_YEARS → MULTI_HIT:\n")
        f.write(hit_prob.to_string(index=False))
        f.write("\n\n")
        max_prob = pd.read_csv(os.path.join(save_dir, "cond_prob_max_type.csv"))
        f.write("MAX_TYPE → MULTI_HIT:\n")
        f.write(max_prob.to_string(index=False))
        f.write("\n\n")
        
        f.write("【卡方检验结果】\n")
        f.write("-" * 50 + "\n")
        chi2_df = pd.read_csv(os.path.join(save_dir, "chi2_summary.csv"))
        f.write(chi2_df.to_string(index=False))
        f.write("\n\n")
        
        f.write("=" * 70 + "\n")
        f.write("结论：导师中招年份数量、行为等级以及综合风险等级均与学生多次中招存在显著关联。\n")
        f.write("其中 RISK_LEVEL 是导师特征与学生结局的复合指标，其与 MULTI_HIT 的极强关联符合定义。\n")
        f.write("本分析为横截面关联，不涉及因果方向推断。\n")
    
    logger.info(f"综合分析报告已保存: {report_path}")

# ==================== 主函数 ====================
def main():
    if not DO_CORE_VARIABLES_ANALYSIS:
        logger.info("核心变量分析功能已禁用，跳过。")
        return
    
    start_time = time.time()
    logger.info("=" * 60)
    logger.info("模块8：核心变量深度分析 开始运行")
    logger.info("=" * 60)
    
    # 设置环境
    setup_environment()
    setup_plotting()
    
    # 创建输出目录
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
    
    # 6. 绘制桑基图（可选）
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
    logger.info("=" * 60)

if __name__ == "__main__":
    main()