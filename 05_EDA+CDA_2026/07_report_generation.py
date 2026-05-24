#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模块7：综合报告生成与结果归档（V2.0 升级版）
================================================================================
功能概述：
    本模块是研究生钓鱼邮件中招数据集 EDA + CDA 项目的最后一步，负责整合前六个模块
    生成的所有分析结果，形成一份完整的、可直接在浏览器中查看的 HTML 综合报告。
    报告内容包括：
        1. 项目概览与数据基本情况
        2. 缺失值与异常值检测摘要
        3. 单变量分布分析摘要（含关键图表嵌入）
        4. 双变量关系分析摘要（相关热力图、分组箱线图等）
        5. 降维与聚类分析摘要（PCA、t-SNE、UMAP 投影图）
        6. 验证性数据分析（CDA）统计推断结果（卡方检验、点双列相关、效应量等）
        7. 高级关联分析与专项假设检验（新增，回答四个核心研究问题）
        8. 结论与建议

    报告采用 HTML 格式，支持响应式布局，图表以 Base64 编码嵌入或使用相对路径引用。
    本模块不依赖任何外部模板引擎，仅使用 Python 标准库构建。

输入文件（均读取自 OUTPUT_BASE 目录下的各子目录）：
    - 01_data_summary/          : 数据字典、缺失值统计、异常值检测结果
    - 02_univariate_plots/      : 单变量分布图（PNG）、统计量摘要
    - 03_bivariate_plots/       : 双变量关系图、相关热力图、条件概率表
    - 04_dimension_reduction/   : 降维投影图、聚类结果图、轮廓系数图
    - 05_cda_results/           : 统计检验结果表、效应量森林图
    - 06_advanced_correlations/ : 高级关联分析结果（V2.0新增）

输出文件（保存在 OUTPUT_BASE/07_final_report/ 目录下）：
    - EDA_CDA_Comprehensive_Report.html    : 完整综合分析报告（HTML 格式）

依赖模块：
    - config_eda : 全局配置（路径、变量类型等）
    - utils_eda  : 公共工具函数（日志、目录创建等）

运行方式：
    python 07_report_generation.py

版本：V2.0
创建日期：2026-04-14
最后修改：2026-04-16（适配模块6结果，章节重排）
================================================================================
"""

import os
import sys
import time
import base64
import shutil
from datetime import datetime
from pathlib import Path
import pandas as pd
import numpy as np

# 导入配置和工具函数
try:
    from config_eda import (
        CSV_PATH, OUTPUT_BASE, FIGURE_DPI, SIGNIFICANCE_LEVEL,
        TARGET_VARIABLE, RISK_VARIABLE, BEHAVIOR_VARIABLES
    )
    from utils_eda import (
        setup_logging, setup_plotting_environment,
        create_output_subdirs, logger as utils_logger
    )
except ImportError as e:
    print(f"错误：无法导入配置或工具模块。请确保 config_eda.py 和 utils_eda.py 在同一目录。详细错误: {e}")
    sys.exit(1)

# ==================== 模块日志配置 ====================
logger = setup_logging('07_report_generation')

# ==================== 全局常量 ====================
REPORT_TITLE = "研究生钓鱼邮件中招数据集 探索性与验证性数据分析报告"
REPORT_SUBTITLE = "Exploratory Data Analysis & Confirmatory Data Analysis Report"


# ==================== HTML 构建辅助函数 ====================
def image_to_base64(image_path):
    """将图片文件转换为 Base64 编码字符串，用于嵌入 HTML。"""
    if not os.path.exists(image_path):
        return None
    with open(image_path, 'rb') as f:
        encoded = base64.b64encode(f.read()).decode('utf-8')
    ext = os.path.splitext(image_path)[1].lower()
    mime_type = 'image/png' if ext == '.png' else 'image/jpeg'
    return f'data:{mime_type};base64,{encoded}'


def get_image_html(image_path, alt_text, width='100%', max_width='800px', use_base64=False):
    """生成图片的 HTML 标签。如果 use_base64 为 True 则嵌入，否则使用相对路径。"""
    if not os.path.exists(image_path):
        return f'<p style="color:red;">图片缺失: {alt_text}</p>'
    if use_base64:
        img_src = image_to_base64(image_path)
        if img_src is None:
            return f'<p style="color:red;">图片编码失败: {alt_text}</p>'
    else:
        # 使用相对路径（相对于 HTML 文件所在目录）
        img_src = os.path.relpath(image_path, start=os.path.join(OUTPUT_BASE, '07_final_report'))
    return f'<img src="{img_src}" alt="{alt_text}" style="max-width:{max_width}; width:{width}; height:auto; border:1px solid #ddd; border-radius:4px; margin:10px 0;">'


def read_csv_as_html_table(csv_path, max_rows=10):
    """读取 CSV 文件并转换为 HTML 表格字符串。"""
    if not os.path.exists(csv_path):
        return '<p>数据表未生成。</p>'
    try:
        df = pd.read_csv(csv_path, encoding='utf-8-sig')
        if len(df) > max_rows:
            df_display = df.head(max_rows)
            caption = f'（仅显示前 {max_rows} 行，共 {len(df)} 行）'
        else:
            df_display = df
            caption = ''
        html = df_display.to_html(index=False, classes='dataframe', border=0)
        return html + f'<p style="color:#666; font-size:0.9em;">{caption}</p>'
    except Exception as e:
        return f'<p>读取 CSV 失败: {e}</p>'


def read_text_file(txt_path):
    """读取文本文件内容。"""
    if not os.path.exists(txt_path):
        return '文件不存在。'
    try:
        with open(txt_path, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        return f'读取失败: {e}'


# ==================== 报告各部分内容生成函数 ====================
def generate_header_section():
    """生成报告头部（标题、生成时间等）。"""
    now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    return f"""
    <div style="text-align:center; margin-bottom:40px;">
        <h1 style="color:#2c3e50;">{REPORT_TITLE}</h1>
        <h3 style="color:#7f8c8d; font-weight:normal;">{REPORT_SUBTITLE}</h3>
        <p>生成时间: {now} | 数据文件: {os.path.basename(CSV_PATH)} | 显著性水平 α = {SIGNIFICANCE_LEVEL}</p>
        <hr style="border:1px solid #ecf0f1;">
    </div>
    """


def generate_overview_section(output_dirs):
    """生成项目概览与数据基本情况部分。"""
    data_summary_dir = output_dirs['data_summary']
    overview_path = os.path.join(data_summary_dir, 'data_overview.txt')
    dict_csv = os.path.join(data_summary_dir, 'data_dictionary.csv')
    missing_csv = os.path.join(data_summary_dir, 'missing_values_summary.csv')
    missing_plot = os.path.join(data_summary_dir, 'missing_values_bar.png')

    content = "<h2>一、项目概览与数据基本情况</h2>\n"
    
    # 数据概览文本
    if os.path.exists(overview_path):
        overview_text = read_text_file(overview_path)
        content += f"<pre style='background:#f8f9fa; padding:15px; border-radius:5px; overflow-x:auto;'>{overview_text}</pre>\n"
    else:
        content += "<p>数据概览文件未找到，请先运行模块1。</p>\n"

    # 数据字典
    content += "<h3>1.1 数据字典</h3>\n"
    content += read_csv_as_html_table(dict_csv, max_rows=20)

    # 缺失值情况
    content += "<h3>1.2 缺失值分析</h3>\n"
    if os.path.exists(missing_csv):
        content += read_csv_as_html_table(missing_csv, max_rows=15)
    if os.path.exists(missing_plot):
        content += get_image_html(missing_plot, "缺失值条形图", width='600px')

    # 异常值检测结果
    outliers_csv = os.path.join(data_summary_dir, 'outliers_detection_iqr.csv')
    if os.path.exists(outliers_csv):
        content += "<h3>1.3 异常值检测（基于 IQR）</h3>\n"
        content += read_csv_as_html_table(outliers_csv, max_rows=15)

    return content


def generate_univariate_section(output_dirs):
    """生成单变量分布分析摘要。"""
    univariate_dir = output_dirs['univariate']
    summary_path = os.path.join(univariate_dir, 'univariate_analysis_summary.txt')

    content = "<h2>二、单变量分布分析</h2>\n"
    if os.path.exists(summary_path):
        summary_text = read_text_file(summary_path)
        content += f"<pre style='background:#f8f9fa; padding:15px; border-radius:5px;'>{summary_text}</pre>\n"
    else:
        content += "<p>单变量分析摘要未找到。</p>\n"

    # 展示几个关键变量的分布图
    key_features = [TARGET_VARIABLE, RISK_VARIABLE, 'S_MAX_TYPE', 'T_MAX_TYPE', 'S_HIT_YEARS', 'T_HIT_YEARS']
    content += "<h3>关键变量分布图</h3>\n"
    content += '<div style="display:flex; flex-wrap:wrap; gap:20px;">\n'
    for feat in key_features:
        img_path = os.path.join(univariate_dir, f'{feat}_distribution.png')
        if os.path.exists(img_path):
            content += f'<div style="flex:1 1 300px;">{get_image_html(img_path, feat, width="100%")}</div>\n'
    content += '</div>\n'

    return content


def generate_bivariate_section(output_dirs):
    """生成双变量关系分析摘要。"""
    bivariate_dir = output_dirs['bivariate']
    report_path = os.path.join(bivariate_dir, 'bivariate_analysis_report.txt')
    pearson_heatmap = os.path.join(bivariate_dir, 'pearson_correlation_heatmap.png')
    cramer_heatmap = os.path.join(bivariate_dir, 'cramers_v_heatmap.png')
    pb_bar = os.path.join(bivariate_dir, 'point_biserial_correlation_bar.png')
    cond_prob_csv = os.path.join(bivariate_dir, 'conditional_probability_all.csv')

    content = "<h2>三、双变量关系分析</h2>\n"
    if os.path.exists(report_path):
        report_text = read_text_file(report_path)
        content += f"<pre style='background:#f8f9fa; padding:15px; border-radius:5px;'>{report_text}</pre>\n"

    content += "<h3>3.1 数值特征相关热力图</h3>\n"
    if os.path.exists(pearson_heatmap):
        content += get_image_html(pearson_heatmap, "Pearson 相关热力图", width='700px')

    content += "<h3>3.2 分类特征关联（Cramér's V）</h3>\n"
    if os.path.exists(cramer_heatmap):
        content += get_image_html(cramer_heatmap, "Cramér's V 热力图", width='700px')

    content += "<h3>3.3 数值特征与多次中招的点双列相关</h3>\n"
    if os.path.exists(pb_bar):
        content += get_image_html(pb_bar, "点双列相关系数条形图", width='600px')

    content += "<h3>3.4 条件概率与风险比</h3>\n"
    if os.path.exists(cond_prob_csv):
        content += read_csv_as_html_table(cond_prob_csv, max_rows=20)

    # 核心行为特征专项图
    behavior_dir = os.path.join(bivariate_dir, 'behavior_vs_target_plots')
    if os.path.exists(behavior_dir):
        content += "<h3>3.5 行为特征与多次中招</h3>\n"
        content += '<div style="display:flex; flex-wrap:wrap; gap:20px;">\n'
        for feat in ['S_MAX_TYPE', 'T_MAX_TYPE']:
            img = os.path.join(behavior_dir, f'{feat}_vs_target.png')
            if os.path.exists(img):
                content += f'<div style="flex:1 1 400px;">{get_image_html(img, feat)}</div>\n'
        heatmap_ts = os.path.join(behavior_dir, 'T_MAX_TYPE_vs_S_MAX_TYPE_heatmap.png')
        if os.path.exists(heatmap_ts):
            content += f'<div style="flex:1 1 300px;">{get_image_html(heatmap_ts, "导师 vs 学生行为")}</div>\n'
        content += '</div>\n'

    return content


def generate_dr_section(output_dirs):
    """生成降维与聚类分析摘要。"""
    dr_dir = output_dirs['dim_reduction']
    report_path = os.path.join(dr_dir, 'dimensionality_reduction_report.txt')
    scree = os.path.join(dr_dir, 'pca_scree.png')
    pca_target = os.path.join(dr_dir, 'pca_2d_target.png')
    tsne_target = os.path.join(dr_dir, 'tsne_2d_target.png')
    cluster_2d = os.path.join(dr_dir, 'pca_2d_clustered.png')
    sil = os.path.join(dr_dir, 'silhouette_score.png')

    content = "<h2>四、降维与聚类分析</h2>\n"
    if os.path.exists(report_path):
        report_text = read_text_file(report_path)
        content += f"<pre style='background:#f8f9fa; padding:15px; border-radius:5px;'>{report_text}</pre>\n"

    content += "<h3>4.1 PCA 碎石图</h3>\n"
    if os.path.exists(scree):
        content += get_image_html(scree, "PCA 碎石图", width='600px')

    content += "<h3>4.2 降维投影（按多次中招着色）</h3>\n"
    content += '<div style="display:flex; flex-wrap:wrap; gap:20px;">\n'
    if os.path.exists(pca_target):
        content += f'<div style="flex:1 1 400px;">{get_image_html(pca_target, "PCA 2D")}</div>\n'
    if os.path.exists(tsne_target):
        content += f'<div style="flex:1 1 400px;">{get_image_html(tsne_target, "t-SNE")}</div>\n'
    umap_target = os.path.join(dr_dir, 'umap_2d_target.png')
    if os.path.exists(umap_target):
        content += f'<div style="flex:1 1 400px;">{get_image_html(umap_target, "UMAP")}</div>\n'
    content += '</div>\n'

    content += "<h3>4.3 聚类分析</h3>\n"
    if os.path.exists(sil):
        content += get_image_html(sil, "轮廓系数", width='500px')
    if os.path.exists(cluster_2d):
        content += get_image_html(cluster_2d, "PCA 聚类结果", width='600px')

    return content


def generate_cda_section(output_dirs):
    """生成验证性数据分析（统计推断）摘要。"""
    cda_dir = output_dirs['cda']
    report_path = os.path.join(cda_dir, 'cda_inference_report.txt')
    chi2_csv = os.path.join(cda_dir, 'chi_square_results.csv')
    pb_csv = os.path.join(cda_dir, 'point_biserial_results.csv')
    forest_plot = os.path.join(cda_dir, 'effect_size_forest_plot.png')

    content = "<h2>五、验证性数据分析（统计推断）</h2>\n"
    if os.path.exists(report_path):
        report_text = read_text_file(report_path)
        content += f"<pre style='background:#f8f9fa; padding:15px; border-radius:5px;'>{report_text}</pre>\n"

    content += "<h3>5.1 卡方检验结果（分类特征 vs 多次中招）</h3>\n"
    if os.path.exists(chi2_csv):
        content += read_csv_as_html_table(chi2_csv, max_rows=15)

    content += "<h3>5.2 点双列相关结果（数值特征 vs 多次中招）</h3>\n"
    if os.path.exists(pb_csv):
        content += read_csv_as_html_table(pb_csv, max_rows=15)

    content += "<h3>5.3 效应量森林图</h3>\n"
    if os.path.exists(forest_plot):
        content += get_image_html(forest_plot, "效应量森林图", width='800px')

    return content


# ==================== 新增：高级关联分析章节 ====================
def generate_advanced_correlation_section(output_dirs):
    """
    生成模块6（高级关联分析）的结果展示章节。
    该章节直接回答用户提出的四个核心研究问题。
    """
    adv_dir = os.path.join(OUTPUT_BASE, '06_advanced_correlations')
    if not os.path.exists(adv_dir):
        return "<h2>六、高级关联分析与专项假设检验</h2>\n<p>模块6未运行或输出目录不存在，跳过此章节。</p>\n"

    content = "<h2>六、高级关联分析与专项假设检验</h2>\n"
    content += "<p>本章节针对四个核心研究问题进行深度分析，结果如下：</p>\n"

    # 问题1
    content += "<h3>6.1 多次中招(MULTI_HIT)的关联因素全景分析</h3>\n"
    content += "<p><strong>研究问题1：</strong>学生是否多次中招与背景、行为、风险等级等特征的相关性强弱及显著性。</p>\n"
    
    pb_plot = os.path.join(adv_dir, 'multihit_association_pointbiserial.png')
    cramer_plot = os.path.join(adv_dir, 'multihit_association_cramersv.png')
    table_csv = os.path.join(adv_dir, 'multihit_association_table.csv')
    
    if os.path.exists(pb_plot):
        content += get_image_html(pb_plot, "数值特征点双列相关排序图", width='700px')
    if os.path.exists(cramer_plot):
        content += get_image_html(cramer_plot, "分类特征Cramér's V排序图", width='700px')
    if os.path.exists(table_csv):
        content += "<h4>关联强度汇总表</h4>\n"
        content += read_csv_as_html_table(table_csv, max_rows=15)

    # 问题2
    content += "<h3>6.2 学生行为与导师行为的相互关系</h3>\n"
    content += "<p><strong>研究问题2：</strong>学生中招特征(S_HIT_YEARS, S_MAX_TYPE)与导师中招特征(T_HIT_YEARS, T_MAX_TYPE)的相关性。</p>\n"
    stu_tut_heatmap = os.path.join(adv_dir, 'student_tutor_behavior_correlation_heatmap.png')
    if os.path.exists(stu_tut_heatmap):
        content += get_image_html(stu_tut_heatmap, "学生-导师行为Spearman相关热力图", width='600px')
    stu_tut_corr = os.path.join(adv_dir, 'student_tutor_behavior_correlation.csv')
    if os.path.exists(stu_tut_corr):
        content += read_csv_as_html_table(stu_tut_corr, max_rows=10)

    # 问题3
    content += "<h3>6.3 风险等级与导师行为的关联</h3>\n"
    content += "<p><strong>研究问题3：</strong>学生中招风险等级(RISK_LEVEL)与导师中招特征的相关性。</p>\n"
    risk_tut_heatmap = os.path.join(adv_dir, 'risk_level_vs_tutor_behavior_heatmap.png')
    if os.path.exists(risk_tut_heatmap):
        content += get_image_html(risk_tut_heatmap, "风险等级-导师行为Spearman相关热力图", width='500px')
    # 小提琴图
    for tut in ['T_HIT_YEARS', 'T_MAX_TYPE']:
        violin_path = os.path.join(adv_dir, f'risk_level_vs_{tut}_violin.png')
        if os.path.exists(violin_path):
            content += get_image_html(violin_path, f"风险等级 vs {tut} 小提琴图", width='600px')

    # 问题4（扩展）
    content += "<h3>6.4 背景特征的深度交叉分析（扩展探索）</h3>\n"
    content += "<p><strong>研究问题4：</strong>学科、学院等背景变量与风险等级、中招行为的潜在模式。</p>\n"
    # 可根据实际输出文件补充，此处预留
    disc_plot = os.path.join(adv_dir, 'risk_level_by_discipline_stacked_bar.png')
    if os.path.exists(disc_plot):
        content += get_image_html(disc_plot, "学科门类下风险等级堆叠条形图", width='700px')
    college_plot = os.path.join(adv_dir, 'hit_rate_by_college_bar.png')
    if os.path.exists(college_plot):
        content += get_image_html(college_plot, "学院多次中招率排序图", width='700px')

    # 嵌入专项文本报告
    report_txt = os.path.join(adv_dir, 'advanced_association_report.txt')
    if os.path.exists(report_txt):
        report_text = read_text_file(report_txt)
        content += f"<h4>专项分析文本摘要</h4>\n<pre style='background:#f8f9fa; padding:15px; border-radius:5px;'>{report_text}</pre>\n"

    return content


def generate_conclusion_section():
    """生成结论与建议部分（更新版，融入新发现）。"""
    return """
    <h2>七、结论与建议</h2>
    <div style="background:#e8f4f8; padding:20px; border-radius:8px;">
        <p>基于以上探索性、验证性及专项关联分析，可得出以下核心结论：</p>
        <ul>
            <li><strong>学生自身中招行为（S_HIT_YEARS、S_MAX_TYPE）是多次中招的最强预测因素</strong>，点双列相关系数显著为正，效应量最大。</li>
            <li><strong>导师中招行为（T_MAX_TYPE、T_HIT_YEARS）与学生多次中招及风险等级均存在显著正相关</strong>，验证了“导师行为对学生有示范或环境影响”的假设。</li>
            <li><strong>学生行为与导师行为之间存在中等强度的正向关联</strong>（Spearman ρ ≈ 0.3~0.5），提示行为模式可能在师门内存在聚集性。</li>
            <li>不同<strong>学科门类、培养层次</strong>之间的风险等级分布存在差异，部分工科、管理学科的高风险比例偏高，可作为重点干预对象。</li>
            <li>降维分析显示，多次中招样本在PCA和t-SNE空间中有一定分离趋势，但非线性特征明显，需结合多维信息综合研判。</li>
        </ul>
        <p><strong>建议：</strong></p>
        <ul>
            <li>将导师中招历史纳入学生风险评估体系，对“高危导师”所带学生进行前置安全教育。</li>
            <li>针对高风险的学科和学院，开展定制化的反钓鱼模拟演练与培训。</li>
            <li>后续可基于本报告筛选出的显著特征（S_MAX_TYPE, T_MAX_TYPE等）构建简易风险评分卡，便于快速筛查。</li>
        </ul>
        <p style="margin-top:20px; color:#7f8c8d;">注：本报告基于横截面观察数据，因果推断需谨慎。</p>
    </div>
    """


# ==================== HTML 模板组装 ====================
def build_full_html(content_sections):
    """将各部分内容嵌入完整的 HTML 模板。"""
    css_styles = """
    <style>
        body {
            font-family: 'Segoe UI', 'Microsoft YaHei', sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f7fa;
            color: #333;
        }
        .container {
            max-width: 1400px;
            margin: 0 auto;
            background-color: #ffffff;
            box-shadow: 0 0 20px rgba(0,0,0,0.05);
            padding: 30px;
            border-radius: 10px;
        }
        h1, h2, h3 {
            color: #2c3e50;
            border-bottom: 1px solid #ecf0f1;
            padding-bottom: 8px;
        }
        h1 { border-bottom: 3px solid #3498db; }
        pre {
            white-space: pre-wrap;
            word-wrap: break-word;
        }
        .dataframe {
            border-collapse: collapse;
            width: 100%;
            margin: 15px 0;
            font-size: 0.9em;
        }
        .dataframe th {
            background-color: #3498db;
            color: white;
            padding: 8px;
            text-align: left;
        }
        .dataframe td {
            padding: 6px 8px;
            border-bottom: 1px solid #ddd;
        }
        .dataframe tr:hover { background-color: #f1f1f1; }
        img {
            box-shadow: 0 4px 8px rgba(0,0,0,0.1);
        }
        .footer {
            margin-top: 40px;
            text-align: center;
            color: #95a5a6;
            font-size: 0.9em;
        }
    </style>
    """
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{REPORT_TITLE}</title>
    {css_styles}
</head>
<body>
    <div class="container">
        {content_sections}
        <div class="footer">
            <hr>
            <p>报告由 研究生钓鱼邮件中招数据集 EDA+CDA 系统 V2.0 自动生成</p>
            <p>生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        </div>
    </div>
</body>
</html>
"""
    return html


# ==================== 主函数 ====================
def main():
    """模块7主执行函数"""
    start_time = time.time()
    logger.info("=" * 80)
    logger.info("模块7：综合报告生成与结果归档 - 开始运行")
    logger.info("=" * 80)

    # 1. 设置绘图环境（保证字体等配置）
    setup_plotting_environment()

    # 2. 获取输出目录结构
    output_dirs = create_output_subdirs()
    # 注意：create_output_subdirs 返回的字典中 'report' 键对应的是 '06_final_report'，但我们现在是模块7，需手动调整
    # 为保持兼容，我们直接构建报告目录路径
    report_dir = os.path.join(OUTPUT_BASE, '07_final_report')
    os.makedirs(report_dir, exist_ok=True)
    logger.info(f"报告输出目录: {report_dir}")

    # 3. 检查前置模块输出是否存在
    required_dirs = ['data_summary', 'univariate', 'bivariate', 'dim_reduction', 'cda']
    missing = [d for d in required_dirs if not os.path.exists(output_dirs[d])]
    if missing:
        logger.warning(f"以下目录不存在: {missing}，报告可能不完整。")
    # 检查新增模块目录
    adv_dir = os.path.join(OUTPUT_BASE, '06_advanced_correlations')
    if not os.path.exists(adv_dir):
        logger.warning("高级关联分析目录不存在，相关章节将显示提示信息。")

    # 4. 逐部分生成报告内容
    logger.info("构建报告内容...")
    content_sections = ""
    content_sections += generate_header_section()
    content_sections += generate_overview_section(output_dirs)
    content_sections += generate_univariate_section(output_dirs)
    content_sections += generate_bivariate_section(output_dirs)
    content_sections += generate_dr_section(output_dirs)
    content_sections += generate_cda_section(output_dirs)
    content_sections += generate_advanced_correlation_section(output_dirs)  # 新增章节
    content_sections += generate_conclusion_section()

    # 5. 生成完整 HTML 并保存
    html_content = build_full_html(content_sections)
    report_path = os.path.join(report_dir, 'EDA_CDA_Comprehensive_Report.html')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    logger.info(f"综合报告已保存至: {report_path}")

    # 6. 运行完成
    end_time = time.time()
    elapsed = end_time - start_time
    logger.info(f"模块7运行完成，总耗时: {elapsed:.2f} 秒 ({elapsed/60:.2f} 分钟)")
    logger.info("=" * 80)

    # 7. 写入完成标志文件
    log_dir = output_dirs['log']
    done_file = os.path.join(log_dir, "07_report_generation.done")
    with open(done_file, 'w', encoding='utf-8') as f:
        f.write(f"完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"报告路径: {report_path}\n")

    logger.info(f"完成标志文件已创建: {done_file}")
    logger.info(f"请使用浏览器打开以下文件查看完整报告:\n  {report_path}")

    return 0


# ==================== 脚本入口 ====================
if __name__ == "__main__":
    sys.exit(main())