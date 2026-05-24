#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模块5：SHAP模型可解释性分析（扩展版 V2.0）
================================================================================
功能概述：
    1. 读取训练集和测试集数据（X_train, X_test, feature_names）以及模块2训练完成的
       所有基础模型。
    2. 对每个基础模型进行SHAP（SHapley Additive exPlanations）可解释性分析：
        - 树模型（XGBoost、LightGBM、随机森林等）使用 TreeExplainer
        - 非树模型（SVM、逻辑回归、KNN等）使用 PermutationExplainer
    3. 生成全局解释可视化：
        - SHAP条形图（特征重要性排序）
        - SHAP点图/蜂群图（特征取值对SHAP值的影响方向）
        - SHAP依赖图（前两个最重要特征的依赖关系）
    4. 生成个体水平解释：
        - 随机选择5个样本，生成SHAP瀑布图（单样本特征贡献分解）
        - 生成SHAP力导向图（静态PNG，避免JS依赖）
    5. 对于树模型，计算SHAP交互值并生成特征交互作用热力图。
    6. 新增：重点关注新增变量（S_HIT_YEARS、S_MAX_TYPE、T_HIT_YEARS、T_MAX_TYPE）
       及其交互项，在描述文本中标注特征来源（学生自身/导师/背景）。
    7. 生成SHAP值汇总统计（各特征平均绝对SHAP值、正负影响比例）。
    8. 输出警告：若SHAP值几乎全为零，提示模型可能未有效学习或存在泄漏。

输出文件（均保存在 OUTPUT_BASE/shap_analysis/ 目录下）：
    - {model_name}/ : 每个模型的SHAP分析结果子目录
        - {model_name}_shap_bar.png/csv/txt      : 条形图及数据
        - {model_name}_shap_dot.png/csv/txt      : 点图（若样本数≤200）
        - {model_name}_dependence_{feat}.png/csv/txt : 依赖图
        - {model_name}_waterfall_sample{idx}.png : 个体瀑布图
        - {model_name}_force_sample{idx}.png     : 个体力导向图（PNG）
        - {model_name}_interaction_heatmap.png/csv/txt : 交互热力图（树模型）
        - {model_name}_shap_summary.csv          : SHAP值汇总统计
        - {model_name}_shap_descriptions.txt     : 全局描述文本
    - shap_analysis_summary.txt                  : 所有模型的SHAP分析汇总报告

依赖模块：
    - config : 全局配置（特征列表、排除特征、并行设置等）
    - utils  : 公共工具函数（绘图保存、文本生成）
================================================================================
"""

import os
import sys
import time
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import pickle
import shap
from concurrent.futures import ProcessPoolExecutor, as_completed
import traceback
from sklearn.ensemble import AdaBoostClassifier

import seaborn as sns
# 设置绘图风格
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette('husl')

# 设置中文字体（用于图形中的中文显示）
plt.rcParams['font.sans-serif'] = [
    'Noto Sans CJK SC',
    'Noto Sans CJK TC',
    'Noto Sans CJK JP',
    'Droid Sans Fallback',
    'DejaVu Sans',
]
plt.rcParams['axes.unicode_minus'] = False

# 导入配置和工具函数
try:
    from config import (
        OUTPUT_BASE, SHAP_ENABLED, PARALLEL_SHAP_WORKERS,
        get_models, setup_environment, FEATURES_TO_EXCLUDE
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
        logging.FileHandler(os.path.join(LOG_DIR, "05_shap_analysis.log"), encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


# ==================== SHAP分析核心函数 ====================
def generate_shap_summary(shap_values, X_sample, feature_names, model_name, save_dir):
    """
    生成SHAP汇总统计CSV：各特征的平均绝对SHAP值、正负影响比例。
    """
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    pos_ratio = np.mean(shap_values > 0, axis=0) * 100
    neg_ratio = np.mean(shap_values < 0, axis=0) * 100

    summary_df = pd.DataFrame({
        'Feature': feature_names,
        'Mean_Abs_SHAP': mean_abs_shap,
        'Positive_Impact_%': pos_ratio,
        'Negative_Impact_%': neg_ratio
    })
    summary_df = summary_df.sort_values('Mean_Abs_SHAP', ascending=False)
    summary_path = os.path.join(save_dir, f"{model_name}_shap_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    logger.info(f"  SHAP汇总统计已保存: {summary_path}")
    return summary_df


def generate_shap_descriptions(shap_values, X_sample, feature_names, model_name, save_dir, summary_df=None):
    """
    生成详细的SHAP描述文本文件，包含特征重要性排序、影响方向及泄漏警告。
    """
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    sorted_idx = np.argsort(mean_abs_shap)[::-1]
    top10_idx = sorted_idx[:10]
    top10_features = [feature_names[i] for i in top10_idx]
    top10_values = mean_abs_shap[top10_idx]

    lines = []
    lines.append(f"模型: {model_name} SHAP分析报告")
    lines.append("=" * 60)
    lines.append(f"已排除泄漏特征: {FEATURES_TO_EXCLUDE}")
    lines.append("")
    lines.append("【全局特征重要性（Top 10）】")
    for i, (feat, val) in enumerate(zip(top10_features, top10_values)):
        # 尝试标注特征来源（学生/导师/背景）
        source = ""
        if feat.startswith('S_'):
            source = "[学生行为]"
        elif feat.startswith('T_'):
            source = "[导师行为]"
        elif any(bg in feat for bg in ['SSXKMLMC', 'SSYJXKMC', 'PYCCMC', 'RXNF', 'XWLX', 'XSLX', 'XSLBMC', 'SZXYMC']):
            source = "[学生背景]"
        elif '_x_' in feat:
            source = "[交互特征]"
        lines.append(f"  {i+1}. {feat} {source}: {val:.4f}")
    lines.append("")
    lines.append("【Top 10特征影响方向简述】")
    for i, idx in enumerate(top10_idx):
        feat = feature_names[idx]
        shap_feat = shapiro_values[:, idx] if 'shapiro_values' in dir() else shap_values[:, idx]
        pos_ratio = np.mean(shap_feat > 0) * 100
        neg_ratio = np.mean(shap_feat < 0) * 100
        lines.append(f"  {feat}: 正向影响比例 {pos_ratio:.1f}%, 负向影响比例 {neg_ratio:.1f}%")
    lines.append("")

    # 检查SHAP值几乎为零的特征
    zero_shap_features = [feature_names[i] for i in range(len(feature_names)) if mean_abs_shap[i] < 1e-8]
    if zero_shap_features:
        lines.append("【警告】以下特征的SHAP值几乎为零，可能该特征对模型预测无贡献：")
        for feat in zero_shap_features[:10]:
            lines.append(f"  - {feat}")
        lines.append("  这可能表明模型没有从这些特征学到有效信息，或者特征与结局无关。")
    lines.append("")

    lines.append("=" * 60)

    desc_path = os.path.join(save_dir, f"{model_name}_shap_descriptions.txt")
    with open(desc_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))
    logger.info(f"  SHAP描述文件已保存至: {desc_path}")


def generate_interaction_heatmap(explainer, X_sample, feature_names, model_name, save_dir):
    """
    生成特征交互作用热力图（基于shap_interaction_values）。
    仅当explainer支持且计算成功时执行。
    """
    try:
        if hasattr(explainer, 'shap_interaction_values'):
            shap_interaction = explainer.shap_interaction_values(X_sample)
        else:
            logger.info(f"  模型 {model_name} 不支持交互值计算，跳过热力图生成。")
            return

        # 处理交互值的维度
        if isinstance(shap_interaction, list) and len(shap_interaction) == 2:
            interaction_vals = shap_interaction[1]
        elif isinstance(shap_interaction, np.ndarray):
            if shap_interaction.ndim == 4:
                interaction_vals = shap_interaction[..., 1]
            elif shap_interaction.ndim == 3:
                interaction_vals = shap_interaction
            else:
                logger.warning(f"  模型 {model_name} 交互值维度 {shap_interaction.ndim} 不支持，跳过。")
                return
        else:
            logger.warning(f"  模型 {model_name} 交互值类型 {type(shap_interaction)} 不支持，跳过。")
            return

        interaction_matrix = np.mean(interaction_vals, axis=0)
        n_features = len(feature_names)
        if interaction_matrix.shape != (n_features, n_features):
            logger.warning(f"  交互矩阵形状 {interaction_matrix.shape} 与特征数 {n_features} 不匹配，跳过。")
            return

        # 绘制热力图
        fig, ax = plt.subplots(figsize=(12, 10))
        im = ax.imshow(interaction_matrix, cmap='RdBu_r', vmin=-np.abs(interaction_matrix).max(),
                       vmax=np.abs(interaction_matrix).max())
        plt.colorbar(im, ax=ax, label='SHAP Interaction Value')
        ax.set_xticks(range(n_features))
        ax.set_yticks(range(n_features))
        ax.set_xticklabels(feature_names, rotation=90, fontsize=8)
        ax.set_yticklabels(feature_names, fontsize=8)
        ax.set_title(f'特征交互作用热力图 - {model_name}')
        plt.tight_layout()

        # 保存图形和数据
        interaction_data = {'feature_i': [], 'feature_j': [], 'interaction': []}
        for i in range(n_features):
            for j in range(n_features):
                interaction_data['feature_i'].append(feature_names[i])
                interaction_data['feature_j'].append(feature_names[j])
                interaction_data['interaction'].append(interaction_matrix[i, j])
        desc = f"模型 {model_name} 特征交互作用热力图数据。矩阵元素(i,j)表示特征i和特征j的SHAP交互值，正值表示协同作用，负值表示拮抗作用。"
        save_plot_data_text(fig, interaction_data, desc, save_dir, f"{model_name}_interaction_heatmap")
        logger.info(f"  {model_name} 交互作用热力图已生成。")
    except Exception as e:
        logger.warning(f"  生成交互作用热力图失败: {e}")
        traceback.print_exc()


def generate_individual_explanations(shap_values, X_sample, feature_names, model_name, save_dir,
                                     sample_indices=None, expected_value=None):
    """
    为选定的样本生成瀑布图和力导向图。
    """
    if X_sample.shape[0] == 0:
        logger.warning(f"  模型 {model_name} 无样本可用于个体解释。")
        return

    if sample_indices is None:
        n_samples = min(5, X_sample.shape[0])
        np.random.seed(42)
        sample_indices = np.random.choice(X_sample.shape[0], size=n_samples, replace=False)
        logger.info(f"  为 {model_name} 随机选择 {n_samples} 个样本用于个体解释: {sample_indices.tolist()}")
    else:
        sample_indices = [idx for idx in sample_indices if 0 <= idx < X_sample.shape[0]]
        if not sample_indices:
            logger.warning(f"  模型 {model_name} 指定的样本索引无效。")
            return

    if expected_value is None:
        base_value = np.mean(shap_values)
    else:
        base_value = expected_value

    for idx in sample_indices:
        shap_single = shap_values[idx, :]
        explanation = shap.Explanation(values=shap_single,
                                       base_values=base_value,
                                       data=X_sample.iloc[idx, :].values,
                                       feature_names=feature_names)

        # 瀑布图
        try:
            fig_waterfall, ax = plt.subplots()
            shap.plots.waterfall(explanation, show=False, max_display=10)
            plt.title(f'瀑布图 - 样本 {idx}')
            plt.tight_layout()
            waterfall_path = os.path.join(save_dir, f"{model_name}_waterfall_sample{idx}.png")
            plt.savefig(waterfall_path, dpi=150, bbox_inches='tight')
            plt.close()
            logger.info(f"    瀑布图已保存: {waterfall_path}")
        except Exception as e:
            logger.warning(f"    生成瀑布图失败: {e}")

        # 力导向图（静态PNG）
        try:
            force_fig = shap.plots.force(explanation, matplotlib=True, show=False)
            force_png_path = os.path.join(save_dir, f"{model_name}_force_sample{idx}.png")
            force_fig.savefig(force_png_path, dpi=150, bbox_inches='tight')
            plt.close(force_fig)
            logger.info(f"    力导向图（PNG）已保存: {force_png_path}")
        except Exception as e1:
            logger.warning(f"    力导向图PNG保存失败，将回退到HTML: {e1}")
            try:
                force_html = shap.plots.force(explanation, matplotlib=False, show=False)
                force_html_path = os.path.join(save_dir, f"{model_name}_force_sample{idx}.html")
                shap.save_html(force_html_path, force_html)
                logger.info(f"    力导向图（HTML）已保存: {force_html_path}")
            except Exception as e2:
                logger.warning(f"    生成力导向图失败: {e2}")


def analyze_shap(model, X_train, X_test, feature_names, model_name, save_dir):
    """对单个模型进行全面的SHAP分析"""
    if not SHAP_ENABLED:
        return

    model_shap_dir = os.path.join(save_dir, model_name)
    os.makedirs(model_shap_dir, exist_ok=True)
    os.environ["OMP_NUM_THREADS"] = "1"

    try:
        # 选择解释器
        if hasattr(model, 'feature_importances_') and not isinstance(model, AdaBoostClassifier):
            explainer = shap.TreeExplainer(model)
            logger.info(f"  使用 TreeExplainer 分析 {model_name}")
            expected_val = explainer.expected_value
            if isinstance(expected_val, (list, np.ndarray)) and len(expected_val) > 1:
                expected_val = expected_val[1]
        else:
            background = shap.sample(X_train, 100) if X_train.shape[0] > 100 else X_train
            explainer = shap.PermutationExplainer(model.predict_proba, background, n_jobs=1)
            logger.info(f"  使用 PermutationExplainer 分析 {model_name}")
            try:
                base_val = np.mean(model.predict_proba(background)[:, 1])
                expected_val = base_val
            except Exception:
                expected_val = None

        X_test_sample = X_test if X_test.shape[0] <= 200 else X_test[:200]
        logger.info(f"  计算 {model_name} 的 SHAP 值（样本数 {X_test_sample.shape[0]}）...")
        start_time = time.time()
        shap_values = explainer.shap_values(X_test_sample)
        elapsed = time.time() - start_time
        logger.info(f"  {model_name} SHAP 值计算完成，耗时 {elapsed:.1f} 秒。")

        # 处理SHAP值形状
        if isinstance(shap_values, list) and len(shap_values) == 2:
            shap_values_class = shap_values[1]
        elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
            shap_values_class = shap_values[:, :, 1]
        elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 2:
            shap_values_class = shap_values
        else:
            logger.warning(f"  无法处理的SHAP值形状，跳过{model_name}")
            return

        # 形状校正
        if shap_values_class.shape[0] != X_test_sample.shape[0] or shap_values_class.shape[1] != X_test_sample.shape[1]:
            if shap_values_class.shape[0] == X_test_sample.shape[1] and shap_values_class.shape[1] == X_test_sample.shape[0]:
                shap_values_class = shap_values_class.T
            else:
                logger.warning(f"  形状不匹配，跳过{model_name}")
                return

        if np.max(np.abs(shap_values_class)) < 1e-10:
            logger.warning(f"  警告：{model_name} 的SHAP值几乎全为零，可能计算失败。")

        # 1. 条形图
        fig_bar, ax_bar = plt.subplots()
        shap.summary_plot(shap_values_class, X_test_sample, feature_names=feature_names, show=False, plot_type='bar')
        plt.title(f'SHAP特征重要性条形图 - {model_name}')
        plt.tight_layout()
        mean_abs_shap = np.mean(np.abs(shap_values_class), axis=0)
        sorted_idx = np.argsort(mean_abs_shap)[::-1]
        bar_data = {f'rank_{i+1}_feature': [feature_names[idx]] for i, idx in enumerate(sorted_idx[:20])}
        for i, idx in enumerate(sorted_idx[:20]):
            bar_data[f'rank_{i+1}_mean_abs_shap'] = [mean_abs_shap[idx]]
        desc_bar = f"模型 {model_name} SHAP条形图 - 特征重要性排序\n"
        for i in range(min(20, len(sorted_idx))):
            desc_bar += f"{i+1}. {feature_names[sorted_idx[i]]}: {mean_abs_shap[sorted_idx[i]]:.4f}\n"
        save_plot_data_text(fig_bar, bar_data, desc_bar, model_shap_dir, f"{model_name}_shap_bar")

        # 2. 点图（样本≤200时）
        if X_test_sample.shape[0] <= 200:
            fig_dot, ax_dot = plt.subplots()
            shap.summary_plot(shap_values_class, X_test_sample, feature_names=feature_names, show=False)
            plt.title(f'SHAP特征影响点图 - {model_name}')
            plt.tight_layout()
            dot_data = {}
            for j, feat in enumerate(feature_names):
                dot_data[f'shap_{feat}'] = shap_values_class[:, j]
                dot_data[f'value_{feat}'] = X_test_sample.iloc[:, j].values
            desc_dot = f"模型 {model_name} SHAP点图数据"
            save_plot_data_text(fig_dot, dot_data, desc_dot, model_shap_dir, f"{model_name}_shap_dot")

        # 3. 依赖图（前两个最重要特征）
        top_indices = sorted_idx[:2]
        for idx in top_indices:
            fig_dep, ax_dep = plt.subplots(figsize=(8, 6))
            if np.max(np.abs(shap_values_class[:, idx])) < 1e-10:
                ax_dep.text(0.5, 0.5, 'SHAP values are all near zero', ha='center', va='center')
                ax_dep.set_title(f'SHAP依赖图 - {feature_names[idx]} (无显著影响)')
            else:
                shap.dependence_plot(idx, shap_values_class, X_test_sample, feature_names=feature_names, ax=ax_dep, show=False)
                ax_dep.set_title(f'SHAP依赖图 - {feature_names[idx]}')
            plt.tight_layout()
            dep_data = {'feature_value': X_test_sample.iloc[:, idx].values, 'shap_value': shap_values_class[:, idx]}
            desc_dep = f"模型 {model_name} 特征 '{feature_names[idx]}' 的SHAP依赖图。"
            save_plot_data_text(fig_dep, dep_data, desc_dep, model_shap_dir, f"{model_name}_dependence_{feature_names[idx]}")

        # 4. 汇总统计
        summary_df = generate_shap_summary(shap_values_class, X_test_sample, feature_names, model_name, model_shap_dir)

        # 5. 个体解释
        n_individual = min(5, X_test_sample.shape[0])
        if n_individual > 0:
            np.random.seed(42)
            sample_idx_list = np.random.choice(X_test_sample.shape[0], size=n_individual, replace=False)
            generate_individual_explanations(shap_values_class, X_test_sample, feature_names, model_name,
                                             model_shap_dir, sample_idx_list, expected_val)

        # 6. 交互热力图（仅树模型）
        if hasattr(explainer, 'shap_interaction_values'):
            logger.info(f"  开始计算 {model_name} 的交互作用值...")
            generate_interaction_heatmap(explainer, X_test_sample, feature_names, model_name, model_shap_dir)

        # 7. 描述文本
        generate_shap_descriptions(shap_values_class, X_test_sample, feature_names, model_name, model_shap_dir, summary_df)
        logger.info(f"  {model_name} SHAP 分析完成")

    except Exception as e:
        logger.error(f"  {model_name} SHAP 分析失败：{e}")
        traceback.print_exc()


# ==================== 主函数 ====================
def main():
    start_time = time.time()
    logger.info("=" * 70)
    logger.info("模块5：SHAP可解释性分析（扩展版 V2.0）开始运行")
    logger.info("=" * 70)

    if not SHAP_ENABLED:
        logger.info("SHAP分析已禁用，跳过。")
        return

    setup_environment()
    setup_plotting()

    shap_dir = os.path.join(OUTPUT_BASE, "shap_analysis")
    os.makedirs(shap_dir, exist_ok=True)

    # 加载数据
    logger.info("加载训练和测试数据...")
    X_train = joblib.load(os.path.join(OUTPUT_BASE, "X_train.joblib"))
    X_test = joblib.load(os.path.join(OUTPUT_BASE, "X_test.joblib"))
    feature_names = pickle.load(open(os.path.join(OUTPUT_BASE, "feature_names.pkl"), "rb"))
    logger.info(f"训练集: {X_train.shape[0]} 样本, {X_train.shape[1]} 特征")
    logger.info(f"测试集: {X_test.shape[0]} 样本")
    logger.info(f"已排除泄漏特征: {FEATURES_TO_EXCLUDE}")

    # 加载所有基础模型
    model_dir = os.path.join(OUTPUT_BASE, "models")
    models = get_models()
    model_list = []
    for name in models.keys():
        model_path = os.path.join(model_dir, f"{name}.joblib")
        if os.path.exists(model_path):
            model = joblib.load(model_path)
            model_list.append((name, model))
        else:
            logger.warning(f"模型文件不存在: {model_path}，跳过 {name}")

    if not model_list:
        logger.error("没有找到任何已训练的模型，退出。")
        sys.exit(1)

    logger.info(f"共加载 {len(model_list)} 个模型进行SHAP分析。")

    # 分类模型
    knn_models = [(name, model) for name, model in model_list if name == 'KNN']
    other_models = [(name, model) for name, model in model_list if name != 'KNN']
    tree_models = [(name, model) for name, model in other_models
                   if hasattr(model, 'feature_importances_') and not isinstance(model, AdaBoostClassifier)]
    non_tree_models = [(name, model) for name, model in other_models
                       if not hasattr(model, 'feature_importances_') or isinstance(model, AdaBoostClassifier)]

    # 串行处理 KNN
    if knn_models:
        logger.info("开始串行处理 KNN 的 SHAP 分析...")
        for name, model in knn_models:
            try:
                analyze_shap(model, X_train, X_test, feature_names, name, shap_dir)
            except Exception as e:
                logger.error(f"  {name} SHAP 分析失败：{e}")

    # 并行处理非树模型
    if non_tree_models:
        logger.info(f"开始处理非树模型（共 {len(non_tree_models)} 个），使用 {PARALLEL_SHAP_WORKERS} 个进程...")
        with ProcessPoolExecutor(max_workers=PARALLEL_SHAP_WORKERS) as executor:
            futures = {executor.submit(analyze_shap, model, X_train, X_test, feature_names, name, shap_dir): name
                       for name, model in non_tree_models}
            for future in as_completed(futures):
                name = futures[future]
                try:
                    future.result()
                    logger.info(f"  {name} SHAP 分析完成。")
                except Exception as e:
                    logger.error(f"  {name} SHAP 分析失败：{e}")

    # 处理树模型（LightGBM单独串行）
    lgbm_models = [(name, model) for name, model in tree_models if name == 'LightGBM']
    other_tree_models = [(name, model) for name, model in tree_models if name != 'LightGBM']

    if other_tree_models:
        logger.info(f"开始处理其他树模型（共 {len(other_tree_models)} 个）...")
        with ProcessPoolExecutor(max_workers=PARALLEL_SHAP_WORKERS) as executor:
            futures = {executor.submit(analyze_shap, model, X_train, X_test, feature_names, name, shap_dir): name
                       for name, model in other_tree_models}
            for future in as_completed(futures):
                name = futures[future]
                try:
                    future.result()
                    logger.info(f"  {name} SHAP 分析完成。")
                except Exception as e:
                    logger.error(f"  {name} SHAP 分析失败：{e}")

    if lgbm_models:
        logger.info("开始单独处理 LightGBM（串行）...")
        for name, model in lgbm_models:
            try:
                os.environ["LGB_NUM_THREADS"] = "1"
                os.environ["OMP_NUM_THREADS"] = "1"
                analyze_shap(model, X_train, X_test, feature_names, name, shap_dir)
            except Exception as e:
                logger.error(f"  {name} SHAP 分析失败：{e}")

    # 生成汇总报告
    generate_shap_summary_report(shap_dir, feature_names)

    end_time = time.time()
    elapsed = end_time - start_time
    logger.info(f"模块5运行结束，耗时 {elapsed:.2f} 秒 ({elapsed/60:.2f} 分钟)")
    logger.info("=" * 70)


def generate_shap_summary_report(shap_dir, feature_names):
    """生成所有模型的SHAP分析汇总报告"""
    report_path = os.path.join(shap_dir, "shap_analysis_summary.txt")
    model_dirs = [d for d in os.listdir(shap_dir) if os.path.isdir(os.path.join(shap_dir, d))]

    if not model_dirs:
        logger.warning("未找到任何模型的SHAP分析结果，跳过汇总报告。")
        return

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("钓鱼邮件中招风险预测 - SHAP可解释性分析汇总报告（V2.0）\n")
        f.write("=" * 70 + "\n")
        f.write(f"生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"分析模型数量: {len(model_dirs)}\n")
        f.write(f"特征总数: {len(feature_names)}\n")
        f.write(f"已排除泄漏特征: {FEATURES_TO_EXCLUDE}\n\n")

        f.write("各模型SHAP分析结果汇总（Top3重要特征）:\n")
        f.write("-" * 70 + "\n")
        for model_name in sorted(model_dirs):
            desc_file = os.path.join(shap_dir, model_name, f"{model_name}_shap_descriptions.txt")
            if os.path.exists(desc_file):
                with open(desc_file, 'r', encoding='utf-8') as desc_f:
                    lines = desc_f.readlines()
                    top_features = []
                    for line in lines:
                        if line.strip().startswith("1.") or line.strip().startswith("2.") or line.strip().startswith("3."):
                            top_features.append(line.strip())
                            if len(top_features) == 3:
                                break
                    f.write(f"\n{model_name}:\n")
                    for feat in top_features:
                        f.write(f"  {feat}\n")

        f.write("\n" + "=" * 70 + "\n")
        f.write("解读指南：\n")
        f.write("- SHAP值>0：增加多次中招风险；<0：降低风险\n")
        f.write("- 平均绝对SHAP值越高，特征对模型影响越大\n")
        f.write("- 交互热力图展示特征间的协同/拮抗作用\n")
        f.write("- 若某模型SHAP值几乎全为零，可能该模型未有效学习\n")

    logger.info(f"SHAP分析汇总报告已保存至: {report_path}")


if __name__ == "__main__":
    main()