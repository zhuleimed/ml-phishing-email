#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模块6：高级关联分析与专项假设检验（修复版 V2.2）
================================================================================
修复内容：
    1. 解决热力图仅显示左上角一个方块的问题：
       - 强制将相关系数矩阵的行列索引转换为字符串。
       - 显式设置 xticklabels 和 yticklabels。
       - 增加矩阵维度检查，防止空矩阵。
    2. 优化小提琴图注释：当组内变异为零时，图形退化为横线属正常现象，
       在图表标题中增加说明信息，避免误解。
    3. 保留显著性标注 (ns, *, **, ***)，符合统计规范。
    4. 修正 Cramér's V 和点双列相关图中 ns 的显示位置，确保清晰可见。

================================================================================
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # 强制无图形界面后端
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr, pointbiserialr, chi2_contingency
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

try:
    from config_eda import (
        OUTPUT_BASE, FIGURE_DPI, SIGNIFICANCE_LEVEL, CSV_PATH,
        VAR_TYPES, ORDINAL_MAPPINGS, BINARY_MAPPING,
        TARGET_VARIABLE, RISK_VARIABLE, MAX_CATEGORIES_IN_HEATMAP
    )
    from utils_eda import (
        setup_logging, setup_plotting_environment,
        create_output_subdirs, save_figure,
        load_and_validate_data, encode_dataframe_for_analysis,
        cramers_v
    )
except ImportError as e:
    print(f"错误：无法导入配置或工具模块。详细错误: {e}")
    sys.exit(1)

logger = setup_logging('06_advanced_correlations')


def load_data():
    """
    加载原始数据并进行编码，同时返回原始数据和编码数据。
    """
    logger.info(f"正在加载原始数据: {CSV_PATH}")
    df_original, var_types = load_and_validate_data(CSV_PATH)
    logger.info(f"原始数据形状: {df_original.shape}")

    logger.info("对数据进行编码...")
    df_encoded, feature_names = encode_dataframe_for_analysis(df_original, var_types, ORDINAL_MAPPINGS)
    logger.info(f"编码后数据形状: {df_encoded.shape}")

    # 将关键列加入编码数据（若缺失）
    target = TARGET_VARIABLE
    if target in df_original.columns and target not in df_encoded.columns:
        if target in BINARY_MAPPING:
            df_encoded[target] = df_original[target].map(BINARY_MAPPING[target])
        else:
            df_encoded[target] = pd.to_numeric(df_original[target], errors='coerce')

    risk = RISK_VARIABLE
    if risk in df_original.columns and risk not in df_encoded.columns:
        if risk in ORDINAL_MAPPINGS:
            df_encoded[risk] = df_original[risk].map(ORDINAL_MAPPINGS[risk])
        else:
            df_encoded[risk] = pd.to_numeric(df_original[risk], errors='coerce')

    # 确保行为特征列存在
    behavior_cols = ['S_HIT_YEARS', 'S_MAX_TYPE', 'T_HIT_YEARS', 'T_MAX_TYPE']
    for col in behavior_cols:
        if col in df_original.columns and col not in df_encoded.columns:
            df_encoded[col] = pd.to_numeric(df_original[col], errors='coerce')

    return df_original, df_encoded


def analyze_multihit_associations(df_original, df_encoded, output_dir):
    """
    分析 MULTI_HIT 的关联因素。
    数值特征使用编码后数据，分类特征使用原始数据。
    """
    logger.info("=" * 60)
    logger.info("开始分析问题1: 多次中招(MULTI_HIT)的关联因素")
    logger.info("=" * 60)

    target = TARGET_VARIABLE
    y = df_encoded[target]
    if y.dtype == 'object':
        y = y.map(BINARY_MAPPING[target])

    # ----- 数值特征点双列相关（使用编码后数据）-----
    numeric_features = [col for col in df_encoded.columns if col not in df_original.columns 
                        or VAR_TYPES.get(col) == 'numeric']
    numeric_features = [col for col in numeric_features 
                        if df_encoded[col].dtype in ['float64', 'int64'] 
                        and col not in [target, RISK_VARIABLE]]
    
    pb_results = []
    for col in numeric_features:
        x = pd.to_numeric(df_encoded[col], errors='coerce')
        mask = x.notna() & y.notna()
        if mask.sum() < 2:
            continue
        corr, p = pointbiserialr(y[mask], x[mask])
        pb_results.append({'特征': col, '相关系数': corr, 'p值': p})

    pb_df = pd.DataFrame(pb_results).dropna().sort_values('相关系数', key=abs, ascending=False)

    if not pb_df.empty:
        pb_csv = os.path.join(output_dir, 'multihit_association_pointbiserial.csv')
        pb_df.to_csv(pb_csv, index=False, encoding='utf-8-sig')
        logger.info(f"点双列相关结果已保存: {pb_csv}")

        plt.figure(figsize=(10, max(6, len(pb_df) * 0.4)))
        colors = ['#d62728' if c > 0 else '#1f77b4' for c in pb_df['相关系数']]
        plt.barh(pb_df['特征'], pb_df['相关系数'], color=colors, alpha=0.8)
        plt.axvline(x=0, color='black', linewidth=0.8)
        plt.xlabel('点双列相关系数')
        plt.title('数值特征与 MULTI_HIT 的点双列相关 (按强度排序)')
        for i, (_, row) in enumerate(pb_df.iterrows()):
            p = row['p值']
            sig = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else 'ns'))
            plt.text(row['相关系数'] + (0.02 if row['相关系数'] >= 0 else -0.05),
                     i, sig, va='center', fontsize=10)
        plt.tight_layout()
        save_path = os.path.join(output_dir, 'multihit_association_pointbiserial.png')
        save_figure(plt.gcf(), save_path, dpi=FIGURE_DPI)
        plt.close('all')

    # ----- 分类特征 Cramér's V（使用原始数据）-----
    categorical_features = [col for col in df_original.columns 
                            if VAR_TYPES.get(col) in ['nominal', 'ordinal', 'binary'] 
                            and col not in [target, RISK_VARIABLE]]
    cramer_results = []
    for col in categorical_features:
        if df_original[col].nunique() > MAX_CATEGORIES_IN_HEATMAP:
            top_cats = df_original[col].value_counts().head(MAX_CATEGORIES_IN_HEATMAP).index
            df_plot = df_original[df_original[col].isin(top_cats)]
        else:
            df_plot = df_original
        crosstab = pd.crosstab(df_plot[col], df_plot[target])
        if crosstab.shape[0] < 2 or crosstab.shape[1] < 2:
            continue
        v = cramers_v(crosstab.values)
        _, p, _, _ = chi2_contingency(crosstab)
        cramer_results.append({'特征': col, "Cramér's V": v, 'p值': p})

    cramer_df = pd.DataFrame(cramer_results).dropna().sort_values("Cramér's V", ascending=False)
    if not cramer_df.empty:
        cramer_csv = os.path.join(output_dir, 'multihit_association_cramersv.csv')
        cramer_df.to_csv(cramer_csv, index=False, encoding='utf-8-sig')
        logger.info(f"Cramér's V 结果已保存: {cramer_csv}")

        plt.figure(figsize=(10, max(6, len(cramer_df) * 0.4)))
        plt.barh(cramer_df['特征'], cramer_df["Cramér's V"], color='skyblue', alpha=0.8)
        plt.xlabel("Cramér's V")
        plt.title("分类特征与 MULTI_HIT 的 Cramér's V 效应量 (按强度排序)")
        for i, (_, row) in enumerate(cramer_df.iterrows()):
            p = row['p值']
            sig = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else 'ns'))
            plt.text(row["Cramér's V"] + 0.01, i, sig, va='center', fontsize=10)
        plt.tight_layout()
        save_path = os.path.join(output_dir, 'multihit_association_cramersv.png')
        save_figure(plt.gcf(), save_path, dpi=FIGURE_DPI)
        plt.close('all')

    # 合并结果表
    combined = []
    if not pb_df.empty:
        for _, row in pb_df.iterrows():
            combined.append({'特征': row['特征'], '指标类型': '点双列相关', '效应量': row['相关系数'], 'p值': row['p值']})
    if not cramer_df.empty:
        for _, row in cramer_df.iterrows():
            combined.append({'特征': row['特征'], '指标类型': "Cramér's V", '效应量': row["Cramér's V"], 'p值': row['p值']})
    if combined:
        combined_df = pd.DataFrame(combined).sort_values('效应量', key=abs, ascending=False)
        combined_csv = os.path.join(output_dir, 'multihit_association_table.csv')
        combined_df.to_csv(combined_csv, index=False, encoding='utf-8-sig')
        logger.info(f"关联强度汇总表已保存: {combined_csv}")

    return pb_df, cramer_df


def analyze_student_tutor_behavior_correlation(df_encoded, output_dir):
    """学生行为 vs 导师行为 Spearman 相关（热力图修复版）"""
    logger.info("=" * 60)
    logger.info("开始分析问题2: 学生行为与导师行为的关联")
    logger.info("=" * 60)

    student_cols = ['S_HIT_YEARS', 'S_MAX_TYPE']
    tutor_cols = ['T_HIT_YEARS', 'T_MAX_TYPE']
    available_stu = [c for c in student_cols if c in df_encoded.columns]
    available_tut = [c for c in tutor_cols if c in df_encoded.columns]
    if not available_stu or not available_tut:
        logger.warning("学生或导师行为特征列缺失，跳过分析。")
        return

    all_cols = available_stu + available_tut
    corr_matrix = pd.DataFrame(index=all_cols, columns=all_cols, dtype=float)
    p_matrix = pd.DataFrame(index=all_cols, columns=all_cols, dtype=float)

    for col1 in all_cols:
        for col2 in all_cols:
            if col1 == col2:
                corr_matrix.loc[col1, col2] = 1.0
                p_matrix.loc[col1, col2] = 0.0
            else:
                x = pd.to_numeric(df_encoded[col1], errors='coerce')
                y = pd.to_numeric(df_encoded[col2], errors='coerce')
                mask = x.notna() & y.notna()
                if mask.sum() > 2:
                    corr, p = spearmanr(x[mask], y[mask])
                    corr_matrix.loc[col1, col2] = corr
                    p_matrix.loc[col1, col2] = p
                else:
                    corr_matrix.loc[col1, col2] = np.nan
                    p_matrix.loc[col1, col2] = np.nan

    sub_corr = corr_matrix.loc[available_stu, available_tut]
    sub_p = p_matrix.loc[available_stu, available_tut]

    if sub_corr.empty:
        logger.warning("学生-导师相关矩阵为空。")
        return

    # 强制将索引和列名转为字符串，防止热力图显示异常
    sub_corr.index = sub_corr.index.astype(str)
    sub_corr.columns = sub_corr.columns.astype(str)

    plt.figure(figsize=(8, 6))
    annot = sub_corr.round(2).astype(str)
    for i, stu in enumerate(available_stu):
        for j, tut in enumerate(available_tut):
            p = sub_p.iloc[i, j]
            if pd.notna(p):
                if p < 0.001:
                    annot.iloc[i, j] += '\n***'
                elif p < 0.01:
                    annot.iloc[i, j] += '\n**'
                elif p < 0.05:
                    annot.iloc[i, j] += '\n*'
    
    sns.heatmap(sub_corr.astype(float), 
                annot=annot, 
                fmt='', 
                cmap='RdBu_r', 
                center=0,
                square=True, 
                linewidths=0.5, 
                cbar_kws={"shrink": 0.8},
                xticklabels=sub_corr.columns,
                yticklabels=sub_corr.index)
    plt.title('学生行为 vs 导师行为 Spearman 相关系数')
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'student_tutor_behavior_correlation_heatmap.png')
    save_figure(plt.gcf(), save_path, dpi=FIGURE_DPI)
    plt.close('all')
    logger.info(f"学生-导师行为相关热力图已保存: {save_path}")

    sub_corr.to_csv(os.path.join(output_dir, 'student_tutor_behavior_correlation.csv'), encoding='utf-8-sig')
    sub_p.to_csv(os.path.join(output_dir, 'student_tutor_behavior_pvalues.csv'), encoding='utf-8-sig')


def analyze_risk_level_vs_tutor_behavior(df_original, df_encoded, output_dir):
    """风险等级 vs 导师行为（热力图修复 + 小提琴图注释优化）"""
    logger.info("=" * 60)
    logger.info("开始分析问题3: 风险等级与导师行为的关联")
    logger.info("=" * 60)

    risk_col = RISK_VARIABLE
    tutor_cols = ['T_HIT_YEARS', 'T_MAX_TYPE']
    if risk_col not in df_original.columns:
        logger.warning(f"风险等级变量 {risk_col} 不存在。")
        return
    available_tut = [c for c in tutor_cols if c in df_encoded.columns]
    if not available_tut:
        logger.warning("导师行为特征列缺失。")
        return

    # Spearman 相关热力图（使用编码后数值）
    all_cols = [risk_col] + available_tut
    corr_matrix = pd.DataFrame(index=all_cols, columns=all_cols, dtype=float)
    p_matrix = pd.DataFrame(index=all_cols, columns=all_cols, dtype=float)

    risk_num = df_original[risk_col].map(ORDINAL_MAPPINGS[risk_col])
    for col1 in all_cols:
        for col2 in all_cols:
            if col1 == col2:
                corr_matrix.loc[col1, col2] = 1.0
                p_matrix.loc[col1, col2] = 0.0
            else:
                x = risk_num if col1 == risk_col else pd.to_numeric(df_encoded[col1], errors='coerce')
                y = risk_num if col2 == risk_col else pd.to_numeric(df_encoded[col2], errors='coerce')
                mask = x.notna() & y.notna()
                if mask.sum() > 2:
                    corr, p = spearmanr(x[mask], y[mask])
                    corr_matrix.loc[col1, col2] = corr
                    p_matrix.loc[col1, col2] = p
                else:
                    corr_matrix.loc[col1, col2] = np.nan
                    p_matrix.loc[col1, col2] = np.nan

    sub_corr = corr_matrix.loc[[risk_col], available_tut]
    sub_p = p_matrix.loc[[risk_col], available_tut]

    # 强制转换索引和列名为字符串
    sub_corr.index = sub_corr.index.astype(str)
    sub_corr.columns = sub_corr.columns.astype(str)

    plt.figure(figsize=(6, 4))
    annot = sub_corr.round(2).astype(str)
    for j, tut in enumerate(available_tut):
        p = sub_p.iloc[0, j]
        if pd.notna(p):
            if p < 0.001:
                annot.iloc[0, j] += '\n***'
            elif p < 0.01:
                annot.iloc[0, j] += '\n**'
            elif p < 0.05:
                annot.iloc[0, j] += '\n*'
    sns.heatmap(sub_corr.astype(float), 
                annot=annot, 
                fmt='', 
                cmap='RdBu_r', 
                center=0,
                square=True, 
                linewidths=0.5, 
                cbar_kws={"shrink": 0.8},
                xticklabels=sub_corr.columns,
                yticklabels=sub_corr.index)
    plt.title('RISK_LEVEL 与导师行为 Spearman 相关')
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'risk_level_vs_tutor_behavior_heatmap.png')
    save_figure(plt.gcf(), save_path, dpi=FIGURE_DPI)
    plt.close('all')
    logger.info(f"风险等级-导师行为热力图已保存: {save_path}")

    sub_corr.to_csv(os.path.join(output_dir, 'risk_level_vs_tutor_behavior_correlation.csv'), encoding='utf-8-sig')
    sub_p.to_csv(os.path.join(output_dir, 'risk_level_vs_tutor_behavior_pvalues.csv'), encoding='utf-8-sig')

    # 小提琴图（使用原始数据，增加注释说明单值横线现象）
    for tut in tutor_cols:
        if tut not in df_original.columns:
            continue
        plt.figure(figsize=(10, 6))
        order = sorted(df_original[risk_col].dropna().unique(), 
                       key=lambda x: ORDINAL_MAPPINGS[risk_col].get(x, 0))
        sns.violinplot(x=risk_col, y=tut, data=df_original, order=order, palette='Set2')
        plt.title(f'不同风险等级下的 {tut} 分布\n(注：单横线表示该组内数据无变异，即所有观测值相同)')
        plt.xlabel(risk_col)
        plt.ylabel(tut)
        plt.tight_layout()
        save_path = os.path.join(output_dir, f'risk_level_vs_{tut}_violin.png')
        save_figure(plt.gcf(), save_path, dpi=FIGURE_DPI)
        plt.close('all')
        logger.info(f"风险等级 vs {tut} 小提琴图已保存: {save_path}")


def generate_advanced_report(output_dir, pb_df, cramer_df):
    """生成文本报告"""
    report_path = os.path.join(output_dir, 'advanced_association_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("研究生钓鱼邮件中招数据集 - 高级关联分析与专项假设检验报告\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 80 + "\n\n")

        f.write("【问题1：MULTI_HIT 的关联因素】\n")
        if pb_df is not None and not pb_df.empty:
            f.write("数值特征点双列相关 Top5:\n")
            for _, row in pb_df.head(5).iterrows():
                p = row['p值']
                sig = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else ''))
                f.write(f"  {row['特征']}: r={row['相关系数']:.3f} {sig}\n")
        if cramer_df is not None and not cramer_df.empty:
            f.write("\n分类特征 Cramér's V Top5:\n")
            for _, row in cramer_df.head(5).iterrows():
                p = row['p值']
                sig = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else ''))
                v_val = row["Cramér's V"]
                f.write(f"  {row['特征']}: V={v_val:.3f} {sig}\n")
        f.write("\n详细数据请查看同目录下 CSV 文件。\n\n")

        f.write("【问题2：学生行为与导师行为关联】\n")
        f.write("  请查看热力图 'student_tutor_behavior_correlation_heatmap.png'。\n\n")

        f.write("【问题3：风险等级与导师行为关联】\n")
        f.write("  请查看热力图 'risk_level_vs_tutor_behavior_heatmap.png' 及小提琴图。\n")
        f.write("  注：小提琴图中的单横线表示该风险等级下所有样本的该变量取值完全相同，无分布变异。\n\n")

        f.write("=" * 80 + "\n")
        f.write("注：显著性标注 * p<0.05, ** p<0.01, *** p<0.001\n")
    logger.info(f"专项分析报告已保存: {report_path}")


def main():
    start_time = time.time()
    logger.info("=" * 80)
    logger.info("模块6：高级关联分析与专项假设检验 - 开始运行（修复版 V2.2）")
    logger.info("=" * 80)

    setup_plotting_environment()
    subdirs = create_output_subdirs()
    output_dir = os.path.join(OUTPUT_BASE, '06_advanced_correlations')
    os.makedirs(output_dir, exist_ok=True)
    logger.info(f"输出目录: {output_dir}")

    # 加载数据
    df_original, df_encoded = load_data()

    # 问题1
    pb_df, cramer_df = analyze_multihit_associations(df_original, df_encoded, output_dir)

    # 问题2
    analyze_student_tutor_behavior_correlation(df_encoded, output_dir)

    # 问题3
    analyze_risk_level_vs_tutor_behavior(df_original, df_encoded, output_dir)

    # 生成报告
    generate_advanced_report(output_dir, pb_df, cramer_df)

    end_time = time.time()
    elapsed = end_time - start_time
    logger.info(f"模块6运行完成，总耗时: {elapsed:.2f} 秒 ({elapsed/60:.2f} 分钟)")
    logger.info("=" * 80)

    done_file = os.path.join(subdirs['log'], "06_advanced_correlations.done")
    with open(done_file, 'w', encoding='utf-8') as f:
        f.write(f"完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    logger.info(f"完成标志文件已创建: {done_file}")

    return 0


if __name__ == "__main__":
    sys.exit(main())