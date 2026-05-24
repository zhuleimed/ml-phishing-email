#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模块1：数据初探与清洗
================================================================================
功能概述：
    本模块是研究生钓鱼邮件中招数据集 EDA + CDA 项目的第一个分析步骤，负责：
        1. 加载原始数据并校验列名与数据类型
        2. 生成数据字典报告（包含每个字段的详细描述）
        3. 统计并可视化缺失值情况（条形图、热力图）
        4. 对数值型特征进行异常值检测（基于 IQR 方法）
        5. 输出数据质量初步评估报告，为后续分析提供依据

    本模块不修改原始数据，所有输出均为统计报告和可视化图表。

输入文件：
    - ./input/risk_data_example_01.csv （实际路径由 config_eda.py 中的 CSV_PATH 指定）

输出文件（均保存在 OUTPUT_BASE/01_data_summary/ 目录下）：
    - data_dictionary.csv                       : 数据字典（列名、类型、示例值、缺失数等）
    - data_overview.txt                         : 数据总体概览文本报告
    - missing_values_summary.csv                : 各特征缺失值统计表
    - missing_values_bar.png                    : 缺失值条形图（仅当存在缺失值时生成）
    - missing_values_heatmap.png                : 缺失值热力图（样本数 ≤ 1000 时生成）
    - outliers_detection_iqr.csv                : 数值特征的异常值检测结果（基于 IQR）
    - data_inspection_report.txt                : 数据初探综合报告（汇总以上信息）

依赖模块：
    - config_eda : 全局配置（路径、变量类型定义等）
    - utils_eda  : 公共工具函数（日志、绘图、缺失值分析、异常值检测等）

运行方式：
    python 01_data_inspection.py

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
from datetime import datetime

# 导入配置和工具函数
try:
    from config_eda import (
        CSV_PATH, OUTPUT_BASE, RANDOM_STATE, FIGURE_DPI,
        VAR_TYPES, ORDINAL_MAPPINGS, BINARY_MAPPING,
        IQR_MULTIPLIER, REPORT_OUTLIERS,
        get_numeric_variables, get_categorical_variables
    )
    from utils_eda import (
        setup_logging, setup_plotting_environment,
        load_and_validate_data, analyze_missing_values,
        detect_outliers_iqr, save_dataframe_with_description,
        create_output_subdirs, logger as utils_logger
    )
except ImportError as e:
    print(f"错误：无法导入配置或工具模块。请确保 config_eda.py 和 utils_eda.py 在同一目录。详细错误: {e}")
    sys.exit(1)

# ==================== 模块日志配置 ====================
# 使用模块名创建独立的日志文件
logger = setup_logging('01_data_inspection')

# ==================== 数据字典生成 ====================
def generate_data_dictionary(df, var_types, ordinal_mappings, binary_mapping, output_dir):
    """
    生成详细的数据字典，包含每个字段的元信息。

    参数：
        df : pd.DataFrame, 数据框
        var_types : dict, 变量类型字典
        ordinal_mappings : dict, 有序变量映射字典
        binary_mapping : dict, 二值变量映射字典
        output_dir : str, 输出目录

    返回：
        dict_df : pd.DataFrame, 数据字典表格
    """
    logger.info("生成数据字典...")

    dict_data = []
    for col in df.columns:
        vt = var_types.get(col, 'unknown')
        # 计算缺失值
        missing_count = df[col].isnull().sum()
        missing_pct = (missing_count / len(df)) * 100

        # 获取唯一值示例（取前5个非重复值）
        unique_vals = df[col].dropna().unique()
        unique_example = ', '.join(str(v) for v in unique_vals[:5])
        if len(unique_vals) > 5:
            unique_example += ', ...'

        # 获取类型说明
        type_desc = {
            'numeric': '连续数值型',
            'binary': '二值型（0/1 或 N/Y）',
            'ordinal': '有序分类变量',
            'nominal': '无序分类变量'
        }.get(vt, vt)

        # 获取编码映射信息
        mapping_info = ''
        if vt == 'ordinal' and col in ordinal_mappings:
            mapping_info = str(ordinal_mappings[col])
        elif vt == 'binary' and col in binary_mapping:
            mapping_info = str(binary_mapping[col])

        dict_data.append({
            '序号': len(dict_data) + 1,
            '字段名': col,
            '变量类型': vt,
            '类型说明': type_desc,
            '非空值数量': len(df) - missing_count,
            '缺失数量': missing_count,
            '缺失百分比(%)': round(missing_pct, 2),
            '唯一值个数': len(unique_vals),
            '唯一值示例': unique_example,
            '编码映射': mapping_info
        })

    dict_df = pd.DataFrame(dict_data)

    # 保存数据字典
    dict_csv_path = os.path.join(output_dir, 'data_dictionary.csv')
    dict_df.to_csv(dict_csv_path, index=False, encoding='utf-8-sig')
    logger.info(f"数据字典已保存至: {dict_csv_path}")

    # 同时生成一份更易读的文本版本
    dict_txt_path = os.path.join(output_dir, 'data_dictionary.txt')
    with open(dict_txt_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("研究生钓鱼邮件中招数据集 - 数据字典\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"总样本数: {len(df)}\n")
        f.write(f"总特征数: {len(df.columns)}\n")
        f.write("=" * 80 + "\n\n")

        for _, row in dict_df.iterrows():
            f.write(f"字段名: {row['字段名']}\n")
            f.write(f"  类型: {row['变量类型']} ({row['类型说明']})\n")
            f.write(f"  非空值: {row['非空值数量']} / 缺失: {row['缺失数量']} ({row['缺失百分比(%)']}%)\n")
            f.write(f"  唯一值个数: {row['唯一值个数']}\n")
            f.write(f"  示例值: {row['唯一值示例']}\n")
            if row['编码映射']:
                f.write(f"  有序/二值映射: {row['编码映射']}\n")
            f.write("\n")

    logger.info(f"数据字典文本版已保存至: {dict_txt_path}")

    return dict_df

# ==================== 数据总体概览报告 ====================
def generate_data_overview(df, var_types, output_dir):
    """
    生成数据总体概览报告，包含样本量、特征数、各类型特征数量、基础统计信息等。

    参数：
        df : pd.DataFrame, 数据框
        var_types : dict, 变量类型字典
        output_dir : str, 输出目录
    """
    logger.info("生成数据总体概览报告...")

    overview_path = os.path.join(output_dir, 'data_overview.txt')
    with open(overview_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("研究生钓鱼邮件中招数据集 - 数据总体概览\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 80 + "\n\n")

        f.write(f"【基本信息】\n")
        f.write(f"  数据文件: {CSV_PATH}\n")
        f.write(f"  样本总数: {len(df)}\n")
        f.write(f"  特征总数: {len(df.columns)}\n")
        f.write(f"  内存占用: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB\n\n")

        f.write(f"【特征类型统计】\n")
        type_counts = {}
        for vt in ['numeric', 'binary', 'ordinal', 'nominal']:
            cols = [c for c, t in var_types.items() if t == vt and c in df.columns]
            type_counts[vt] = len(cols)
            f.write(f"  {vt}: {len(cols)} 个\n")
            if cols:
                f.write(f"    特征: {', '.join(cols)}\n")

        f.write(f"\n【结局变量概况】\n")
        target_col = 'MULTI_HIT'
        if target_col in df.columns:
            target_counts = df[target_col].value_counts(dropna=False)
            f.write(f"  结局变量: {target_col}\n")
            for val, cnt in target_counts.items():
                pct = cnt / len(df) * 100
                f.write(f"    {val}: {cnt} ({pct:.2f}%)\n")

        f.write(f"\n【综合风险等级概况】\n")
        risk_col = 'RISK_LEVEL'
        if risk_col in df.columns:
            risk_counts = df[risk_col].value_counts(dropna=False)
            # 按映射顺序排列（如果有映射）
            if risk_col in ORDINAL_MAPPINGS:
                mapping = ORDINAL_MAPPINGS[risk_col]
                sorted_cats = sorted(risk_counts.index, key=lambda x: mapping.get(x, float('inf')))
            else:
                sorted_cats = risk_counts.index
            f.write(f"  风险等级变量: {risk_col}\n")
            for val in sorted_cats:
                cnt = risk_counts[val]
                pct = cnt / len(df) * 100
                f.write(f"    {val}: {cnt} ({pct:.2f}%)\n")

        f.write(f"\n【数据完整性】\n")
        complete_rows = df.dropna().shape[0]
        f.write(f"  完全无缺失的行数: {complete_rows} ({complete_rows/len(df)*100:.2f}%)\n")
        any_missing_rows = len(df) - complete_rows
        f.write(f"  至少有一处缺失的行数: {any_missing_rows} ({any_missing_rows/len(df)*100:.2f}%)\n")

    logger.info(f"数据总体概览报告已保存至: {overview_path}")

# ==================== 综合报告生成 ====================
def generate_comprehensive_report(df, missing_df, outliers_df, output_dir):
    """
    整合所有分析结果，生成一份综合的数据初探报告。

    参数：
        df : pd.DataFrame, 数据框
        missing_df : pd.DataFrame, 缺失值统计表（可能为空）
        outliers_df : pd.DataFrame, 异常值统计表（可能为空）
        output_dir : str, 输出目录
    """
    logger.info("生成综合数据初探报告...")

    report_path = os.path.join(output_dir, 'data_inspection_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("研究生钓鱼邮件中招数据集 - 数据初探综合报告\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 80 + "\n\n")

        f.write("【数据基本信息】\n")
        f.write(f"  样本总数: {len(df)}\n")
        f.write(f"  特征总数: {len(df.columns)}\n\n")

        f.write("【缺失值情况】\n")
        if missing_df is not None and not missing_df.empty:
            f.write(f"  存在缺失的特征数: {len(missing_df)}\n")
            f.write("  详情请查看 missing_values_summary.csv\n")
            f.write("  缺失值最多的前5个特征:\n")
            for i, (feat, row) in enumerate(missing_df.head(5).iterrows(), 1):
                f.write(f"    {i}. {feat}: {row['缺失数量']} ({row['缺失百分比(%)']}%)\n")
        else:
            f.write("  无缺失值。\n")
        f.write("\n")

        f.write("【异常值情况（基于 IQR 方法）】\n")
        if outliers_df is not None and not outliers_df.empty:
            f.write(f"  存在异常值的特征数: {len(outliers_df)}\n")
            f.write("  详情请查看 outliers_detection_iqr.csv\n")
            f.write("  异常值最多的前5个特征:\n")
            for i, (_, row) in enumerate(outliers_df.head(5).iterrows(), 1):
                f.write(f"    {i}. {row['特征']}: {row['异常值数量']} ({row['异常值占比(%)']}%)\n")
            if REPORT_OUTLIERS:
                f.write("\n  注：异常值检测阈值 = Q1 - 1.5*IQR 和 Q3 + 1.5*IQR。\n")
        else:
            f.write("  无异常值或无数值型特征。\n")
        f.write("\n")

        f.write("【建议】\n")
        if missing_df is not None and not missing_df.empty:
            f.write("  1. 存在缺失值，后续分析需考虑缺失值处理策略（如删除或填补）。\n")
        else:
            f.write("  1. 数据完整，无需进行缺失值处理。\n")
        if outliers_df is not None and not outliers_df.empty:
            f.write("  2. 部分数值特征存在异常值，建议结合业务背景判断是否为真实有效数据。\n")
        else:
            f.write("  2. 未检测到异常值，数据分布较为正常。\n")
        f.write("  3. 可继续进行探索性数据分析（模块2-4）。\n")

    logger.info(f"综合报告已保存至: {report_path}")

# ==================== 主函数 ====================
def main():
    """模块1主执行函数"""
    start_time = time.time()
    logger.info("=" * 80)
    logger.info("模块1：数据初探与清洗 - 开始运行")
    logger.info("=" * 80)

    # 1. 设置绘图环境（字体、后端等）
    setup_plotting_environment()

    # 2. 创建输出子目录
    subdirs = create_output_subdirs()
    output_dir = subdirs['data_summary']
    logger.info(f"输出目录: {output_dir}")

    # 3. 加载数据并校验
    try:
        df, var_types = load_and_validate_data(CSV_PATH)
    except Exception as e:
        logger.error(f"数据加载失败: {e}")
        sys.exit(1)

    logger.info(f"数据加载成功。形状: {df.shape}")

    # 4. 生成数据字典
    dict_df = generate_data_dictionary(
        df, var_types, ORDINAL_MAPPINGS, BINARY_MAPPING, output_dir
    )

    # 5. 生成数据总体概览
    generate_data_overview(df, var_types, output_dir)

    # 6. 缺失值分析
    missing_df = analyze_missing_values(df, output_dir)

    # 7. 异常值检测（仅对数值型特征）
    numeric_cols = get_numeric_variables()
    # 过滤出实际存在于数据框中的数值列
    numeric_cols = [c for c in numeric_cols if c in df.columns]
    if numeric_cols:
        outliers_df, outliers_dict = detect_outliers_iqr(df, numeric_cols)
        if not outliers_df.empty:
            outliers_csv = os.path.join(output_dir, 'outliers_detection_iqr.csv')
            outliers_df.to_csv(outliers_csv, index=False, encoding='utf-8-sig')
            logger.info(f"异常值检测结果已保存至: {outliers_csv}")
        else:
            outliers_df = pd.DataFrame()
            logger.info("未检测到异常值。")
    else:
        outliers_df = pd.DataFrame()
        logger.info("数据中无数值型特征，跳过异常值检测。")

    # 8. 生成综合报告
    generate_comprehensive_report(df, missing_df, outliers_df, output_dir)

    # 9. 输出运行完成信息
    end_time = time.time()
    elapsed = end_time - start_time
    logger.info(f"模块1运行完成，总耗时: {elapsed:.2f} 秒 ({elapsed/60:.2f} 分钟)")
    logger.info("=" * 80)

    # 10. 写入完成标志文件（供 run_eda.py 断点续跑使用）
    done_file = os.path.join(subdirs['log'], "01_data_inspection.done")
    with open(done_file, 'w', encoding='utf-8') as f:
        f.write(f"完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"样本数: {len(df)}\n")
        f.write(f"特征数: {len(df.columns)}\n")
        f.write(f"缺失特征数: {len(missing_df) if missing_df is not None else 0}\n")

    logger.info(f"完成标志文件已创建: {done_file}")

    return 0

# ==================== 脚本入口 ====================
if __name__ == "__main__":
    sys.exit(main())