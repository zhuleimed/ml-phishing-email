#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模块4：降维与聚类分析
================================================================================
功能概述：
    本模块对编码后的数据进行降维可视化，并辅以聚类分析，以观察样本在高维空间中的
    分布模式、队列差异以及与结局变量（MULTI_HIT）的可分性。主要包括：
        1. 数据编码：将混合类型数据转换为纯数值矩阵（One-Hot、有序整数映射）
        2. 数据标准化：使用 Z-score 标准化，消除量纲影响
        3. 主成分分析（PCA）：
            - PCA 碎石图（解释方差比例）
            - PCA 二维投影图（无着色 / 按结局着色 / 按风险等级着色）
            - PCA 三维投影图（按结局着色）
        4. t-SNE 降维可视化：
            - t-SNE 二维投影（按结局着色 / 按风险等级着色）
        5. UMAP 降维可视化（若已安装 umap-learn）：
            - UMAP 二维投影（按结局着色 / 按风险等级着色）
        6. KMeans 聚类分析：
            - 轮廓系数图（选择最佳聚类数 K）
            - 聚类结果在 PCA 二维/三维空间的可视化
            - 聚类结果与真实标签（结局、风险等级）的交叉表

输入文件：
    - ./input/risk_data_example_01.csv （实际路径由 config_eda.CSV_PATH 指定）

输出文件（均保存在 OUTPUT_BASE/04_dimension_reduction/ 目录下）：
    - pca_scree.png                              : PCA 碎石图
    - pca_2d_plain.png                           : PCA 二维无着色
    - pca_2d_target.png                          : PCA 二维按 MULTI_HIT 着色
    - pca_2d_risk.png                            : PCA 二维按 RISK_LEVEL 着色
    - pca_3d_target.png                          : PCA 三维按 MULTI_HIT 着色
    - tsne_2d_target.png                         : t-SNE 二维按 MULTI_HIT 着色
    - tsne_2d_risk.png                           : t-SNE 二维按 RISK_LEVEL 着色
    - umap_2d_target.png                         : UMAP 二维按 MULTI_HIT 着色（若可用）
    - umap_2d_risk.png                           : UMAP 二维按 RISK_LEVEL 着色（若可用）
    - silhouette_score.png                       : 不同 K 值的轮廓系数
    - pca_2d_clustered.png                       : PCA 二维按最佳聚类着色
    - pca_3d_clustered.png                       : PCA 三维按最佳聚类着色
    - cluster_vs_target_crosstab.csv             : 聚类结果与 MULTI_HIT 交叉表
    - cluster_vs_risk_crosstab.csv               : 聚类结果与 RISK_LEVEL 交叉表
    - dimensionality_reduction_report.txt        : 降维与聚类分析摘要报告

依赖模块：
    - config_eda : 全局配置（路径、变量类型、有序映射等）
    - utils_eda  : 公共工具函数（日志、绘图、数据编码等）

运行方式：
    python 04_dimension_reduction.py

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
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from datetime import datetime



# 导入配置和工具函数
try:
    from config_eda import (
        CSV_PATH, OUTPUT_BASE, RANDOM_STATE, FIGURE_DPI,
        TSNE_PERPLEXITY, TSNE_MAX_ITER, ENABLE_UMAP,
        UMAP_N_NEIGHBORS, UMAP_MIN_DIST, CLUSTER_K_RANGE,
        TARGET_VARIABLE, RISK_VARIABLE, VAR_TYPES, ORDINAL_MAPPINGS,
        BINARY_MAPPING
    )
    from utils_eda import (
        setup_logging, setup_plotting_environment,
        load_and_validate_data, create_output_subdirs,
        save_figure, encode_dataframe_for_analysis,
        logger as utils_logger
    )
except ImportError as e:
    print(f"错误：无法导入配置或工具模块。请确保 config_eda.py 和 utils_eda.py 在同一目录。详细错误: {e}")
    sys.exit(1)

# 尝试导入 UMAP
if ENABLE_UMAP:
    try:
        import umap
        UMAP_AVAILABLE = True
    except ImportError:
        UMAP_AVAILABLE = False
        print("警告：umap-learn 未安装，UMAP 降维图将跳过。可通过 pip install umap-learn 安装。")
else:
    UMAP_AVAILABLE = False

# ==================== 模块日志配置 ====================
logger = setup_logging('04_dimension_reduction')


# ==================== PCA 分析 ====================
def perform_pca_analysis(X_scaled, df_original, output_dir):
    """
    执行主成分分析（PCA），生成碎石图、二维和三维投影图。

    参数：
        X_scaled : np.ndarray, 标准化后的数据矩阵
        df_original : pd.DataFrame, 原始数据框（用于获取着色标签）
        output_dir : str, 输出目录
    """
    logger.info("执行 PCA 分析...")

    # 1. 拟合 PCA
    pca = PCA(random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)

    # 2. 碎石图
    explained_var = pca.explained_variance_ratio_
    cum_var = np.cumsum(explained_var)

    fig, ax = plt.subplots(figsize=(10, 6))
    x = range(1, len(explained_var) + 1)
    ax.bar(x, explained_var, alpha=0.7, label='个体解释方差', color='steelblue')
    ax.step(x, cum_var, where='mid', label='累积解释方差', color='red', linewidth=2)
    ax.set_xlabel('主成分')
    ax.set_ylabel('解释方差比例')
    ax.set_title('PCA 碎石图')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    # 标注前几个主成分的累积方差
    for i in range(min(5, len(cum_var))):
        ax.text(x[i], cum_var[i] + 0.02, f'{cum_var[i]:.2%}', ha='center', fontsize=9)
    plt.tight_layout()
    scree_path = os.path.join(output_dir, 'pca_scree.png')
    save_figure(fig, scree_path, dpi=FIGURE_DPI)
    logger.info(f"  PCA 碎石图已保存: {scree_path}")

    # 3. 二维投影图（无着色）
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(X_pca[:, 0], X_pca[:, 1], c='gray', alpha=0.6, edgecolor='k', s=50)
    ax.set_xlabel(f'PC1 ({explained_var[0]:.2%})')
    ax.set_ylabel(f'PC2 ({explained_var[1]:.2%})')
    ax.set_title('PCA 二维投影 (无着色)')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    pca2d_plain = os.path.join(output_dir, 'pca_2d_plain.png')
    save_figure(fig, pca2d_plain, dpi=FIGURE_DPI)

    # 4. 二维投影图（按结局变量着色）
    target = TARGET_VARIABLE
    if target in df_original.columns:
        fig, ax = plt.subplots(figsize=(10, 8))
        # 获取标签值（确保为数值或字符串）
        labels = df_original[target].astype(str)
        unique_labels = labels.unique()
        colors = plt.cm.Set1(np.linspace(0, 1, len(unique_labels)))
        for i, lab in enumerate(unique_labels):
            mask = labels == lab
            ax.scatter(X_pca[mask, 0], X_pca[mask, 1], c=[colors[i]], label=lab,
                       alpha=0.6, edgecolor='k', s=50)
        ax.set_xlabel(f'PC1 ({explained_var[0]:.2%})')
        ax.set_ylabel(f'PC2 ({explained_var[1]:.2%})')
        ax.set_title(f'PCA 二维投影 (按 {target} 着色)')
        ax.legend(title=target)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        pca2d_target = os.path.join(output_dir, 'pca_2d_target.png')
        save_figure(fig, pca2d_target, dpi=FIGURE_DPI)
        logger.info(f"  PCA 二维投影 (按 {target}) 已保存: {pca2d_target}")

    # 5. 二维投影图（按风险等级着色）
    risk = RISK_VARIABLE
    if risk in df_original.columns:
        fig, ax = plt.subplots(figsize=(10, 8))
        labels = df_original[risk].astype(str)
        # 按有序映射排序图例
        if risk in ORDINAL_MAPPINGS:
            mapping = ORDINAL_MAPPINGS[risk]
            sorted_cats = sorted(labels.unique(), key=lambda x: mapping.get(x, float('inf')))
        else:
            sorted_cats = sorted(labels.unique())
        cmap = plt.cm.RdYlGn_r
        norm = plt.Normalize(0, len(sorted_cats) - 1)
        for lab in sorted_cats:
            mask = labels == lab
            color_val = sorted_cats.index(lab)
            ax.scatter(X_pca[mask, 0], X_pca[mask, 1], c=[cmap(norm(color_val))],
                       label=lab, alpha=0.6, edgecolor='k', s=50)
        ax.set_xlabel(f'PC1 ({explained_var[0]:.2%})')
        ax.set_ylabel(f'PC2 ({explained_var[1]:.2%})')
        ax.set_title(f'PCA 二维投影 (按 {risk} 着色)')
        ax.legend(title=risk)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        pca2d_risk = os.path.join(output_dir, 'pca_2d_risk.png')
        save_figure(fig, pca2d_risk, dpi=FIGURE_DPI)
        logger.info(f"  PCA 二维投影 (按 {risk}) 已保存: {pca2d_risk}")

    # 6. 三维投影图（按结局变量着色）
    if target in df_original.columns and X_pca.shape[1] >= 3:
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')
        labels = df_original[target].astype(str)
        unique_labels = labels.unique()
        colors = plt.cm.Set1(np.linspace(0, 1, len(unique_labels)))
        for i, lab in enumerate(unique_labels):
            mask = labels == lab
            ax.scatter(X_pca[mask, 0], X_pca[mask, 1], X_pca[mask, 2],
                       c=[colors[i]], label=lab, alpha=0.6, edgecolor='k', s=30)
        ax.set_xlabel(f'PC1 ({explained_var[0]:.2%})')
        ax.set_ylabel(f'PC2 ({explained_var[1]:.2%})')
        ax.set_zlabel(f'PC3 ({explained_var[2]:.2%})')
        ax.set_title(f'PCA 三维投影 (按 {target} 着色)')
        ax.legend(title=target)
        plt.tight_layout()
        pca3d_target = os.path.join(output_dir, 'pca_3d_target.png')
        save_figure(fig, pca3d_target, dpi=FIGURE_DPI)
        logger.info(f"  PCA 三维投影已保存: {pca3d_target}")

    return X_pca, explained_var


# ==================== t-SNE 分析 ====================
def perform_tsne_analysis(X_scaled, df_original, output_dir):
    """
    执行 t-SNE 降维，生成二维投影图。

    参数：
        X_scaled : np.ndarray, 标准化后的数据矩阵
        df_original : pd.DataFrame, 原始数据框（用于获取着色标签）
        output_dir : str, 输出目录
    """
    logger.info("执行 t-SNE 分析...")

    n_samples = X_scaled.shape[0]
    # 动态设置 perplexity，确保小于样本数
    if n_samples <= TSNE_PERPLEXITY:
        logger.warning(f"样本数 ({n_samples}) 小于或等于默认困惑度 ({TSNE_PERPLEXITY})，跳过 t-SNE 分析。")
        return None

    # 使用较小的困惑度，例如 min(30, n_samples-1)
    perplexity = min(TSNE_PERPLEXITY, n_samples - 1)
    logger.info(f"t-SNE 参数: perplexity={perplexity}")

    tsne = TSNE(n_components=2, random_state=RANDOM_STATE,
                perplexity=perplexity, max_iter=TSNE_MAX_ITER, n_jobs=1)
    X_tsne = tsne.fit_transform(X_scaled)

    # 按结局变量着色
    target = TARGET_VARIABLE
    if target in df_original.columns:
        fig, ax = plt.subplots(figsize=(10, 8))
        labels = df_original[target].astype(str)
        unique_labels = labels.unique()
        colors = plt.cm.Set1(np.linspace(0, 1, len(unique_labels)))
        for i, lab in enumerate(unique_labels):
            mask = labels == lab
            ax.scatter(X_tsne[mask, 0], X_tsne[mask, 1], c=[colors[i]], label=lab,
                       alpha=0.6, edgecolor='k', s=50)
        ax.set_xlabel('t-SNE 1')
        ax.set_ylabel('t-SNE 2')
        ax.set_title(f't-SNE 二维投影 (按 {target} 着色)')
        ax.legend(title=target)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        tsne_target = os.path.join(output_dir, 'tsne_2d_target.png')
        save_figure(fig, tsne_target, dpi=FIGURE_DPI)
        logger.info(f"  t-SNE (按 {target}) 已保存: {tsne_target}")

    # 按风险等级着色
    risk = RISK_VARIABLE
    if risk in df_original.columns:
        fig, ax = plt.subplots(figsize=(10, 8))
        labels = df_original[risk].astype(str)
        if risk in ORDINAL_MAPPINGS:
            mapping = ORDINAL_MAPPINGS[risk]
            sorted_cats = sorted(labels.unique(), key=lambda x: mapping.get(x, float('inf')))
        else:
            sorted_cats = sorted(labels.unique())
        cmap = plt.cm.RdYlGn_r
        norm = plt.Normalize(0, len(sorted_cats) - 1)
        for lab in sorted_cats:
            mask = labels == lab
            color_val = sorted_cats.index(lab)
            ax.scatter(X_tsne[mask, 0], X_tsne[mask, 1], c=[cmap(norm(color_val))],
                       label=lab, alpha=0.6, edgecolor='k', s=50)
        ax.set_xlabel('t-SNE 1')
        ax.set_ylabel('t-SNE 2')
        ax.set_title(f't-SNE 二维投影 (按 {risk} 着色)')
        ax.legend(title=risk)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        tsne_risk = os.path.join(output_dir, 'tsne_2d_risk.png')
        save_figure(fig, tsne_risk, dpi=FIGURE_DPI)
        logger.info(f"  t-SNE (按 {risk}) 已保存: {tsne_risk}")

    return X_tsne


# ==================== UMAP 分析 ====================
def perform_umap_analysis(X_scaled, df_original, output_dir):
    """
    执行 UMAP 降维，生成二维投影图。

    参数：
        X_scaled : np.ndarray, 标准化后的数据矩阵
        df_original : pd.DataFrame, 原始数据框
        output_dir : str, 输出目录
    """
    if not UMAP_AVAILABLE:
        logger.info("UMAP 不可用，跳过 UMAP 分析。")
        return None

    logger.info("执行 UMAP 分析...")

    reducer = umap.UMAP(n_neighbors=UMAP_N_NEIGHBORS, min_dist=UMAP_MIN_DIST,
                        random_state=RANDOM_STATE)
    X_umap = reducer.fit_transform(X_scaled)

    target = TARGET_VARIABLE
    if target in df_original.columns:
        fig, ax = plt.subplots(figsize=(10, 8))
        labels = df_original[target].astype(str)
        unique_labels = labels.unique()
        colors = plt.cm.Set1(np.linspace(0, 1, len(unique_labels)))
        for i, lab in enumerate(unique_labels):
            mask = labels == lab
            ax.scatter(X_umap[mask, 0], X_umap[mask, 1], c=[colors[i]], label=lab,
                       alpha=0.6, edgecolor='k', s=50)
        ax.set_xlabel('UMAP 1')
        ax.set_ylabel('UMAP 2')
        ax.set_title(f'UMAP 二维投影 (按 {target} 着色)')
        ax.legend(title=target)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        umap_target = os.path.join(output_dir, 'umap_2d_target.png')
        save_figure(fig, umap_target, dpi=FIGURE_DPI)
        logger.info(f"  UMAP (按 {target}) 已保存: {umap_target}")

    risk = RISK_VARIABLE
    if risk in df_original.columns:
        fig, ax = plt.subplots(figsize=(10, 8))
        labels = df_original[risk].astype(str)
        if risk in ORDINAL_MAPPINGS:
            mapping = ORDINAL_MAPPINGS[risk]
            sorted_cats = sorted(labels.unique(), key=lambda x: mapping.get(x, float('inf')))
        else:
            sorted_cats = sorted(labels.unique())
        cmap = plt.cm.RdYlGn_r
        norm = plt.Normalize(0, len(sorted_cats) - 1)
        for lab in sorted_cats:
            mask = labels == lab
            color_val = sorted_cats.index(lab)
            ax.scatter(X_umap[mask, 0], X_umap[mask, 1], c=[cmap(norm(color_val))],
                       label=lab, alpha=0.6, edgecolor='k', s=50)
        ax.set_xlabel('UMAP 1')
        ax.set_ylabel('UMAP 2')
        ax.set_title(f'UMAP 二维投影 (按 {risk} 着色)')
        ax.legend(title=risk)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        umap_risk = os.path.join(output_dir, 'umap_2d_risk.png')
        save_figure(fig, umap_risk, dpi=FIGURE_DPI)
        logger.info(f"  UMAP (按 {risk}) 已保存: {umap_risk}")

    return X_umap


# ==================== KMeans 聚类分析 ====================
def perform_clustering_analysis(X_scaled, df_original, X_pca, output_dir):
    """
    执行 KMeans 聚类，计算轮廓系数，可视化聚类结果。
    修改：限制并行线程数，避免进程无法退出。
    """
    logger.info("执行 KMeans 聚类分析...")

    # 临时设置环境变量为单线程
    old_omp = os.environ.get('OMP_NUM_THREADS')
    os.environ['OMP_NUM_THREADS'] = '1'

    k_min, k_max = CLUSTER_K_RANGE
    sil_scores = []
    inertias = []
    K_range = range(k_min, k_max + 1)

    for k in K_range:
        # 明确 n_jobs=1 强制单线程
        kmeans = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels)
        sil_scores.append(sil)
        inertias.append(kmeans.inertia_)
        logger.info(f"  K={k}, 轮廓系数={sil:.4f}, 惯性={kmeans.inertia_:.2f}")

    # 恢复环境变量
    if old_omp is not None:
        os.environ['OMP_NUM_THREADS'] = old_omp
    else:
        del os.environ['OMP_NUM_THREADS']

    # 轮廓系数图
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(K_range, sil_scores, marker='o', linewidth=2, markersize=8)
    ax.set_xlabel('聚类数 K')
    ax.set_ylabel('轮廓系数')
    ax.set_title('KMeans 聚类轮廓系数')
    ax.grid(True, alpha=0.3)
    best_k = K_range[np.argmax(sil_scores)]
    ax.axvline(x=best_k, color='red', linestyle='--', alpha=0.7,
               label=f'最佳 K = {best_k}')
    ax.legend()
    plt.tight_layout()
    sil_path = os.path.join(output_dir, 'silhouette_score.png')
    save_figure(fig, sil_path, dpi=FIGURE_DPI)
    logger.info(f"  轮廓系数图已保存: {sil_path}，最佳 K = {best_k}")

    # 使用最佳 K 进行聚类（单线程）
    kmeans_best = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=10)
    cluster_labels = kmeans_best.fit_predict(X_scaled)

    # 可视化聚类结果（PCA 二维空间）
    fig, ax = plt.subplots(figsize=(10, 8))
    scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=cluster_labels, cmap='viridis',
                         alpha=0.7, edgecolor='k', s=50)
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    ax.set_title(f'PCA 二维投影 (KMeans 聚类, K={best_k})')
    plt.colorbar(scatter, ax=ax, label='聚类标签')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    cluster_2d_path = os.path.join(output_dir, 'pca_2d_clustered.png')
    save_figure(fig, cluster_2d_path, dpi=FIGURE_DPI)
    logger.info(f"  PCA 二维聚类图已保存: {cluster_2d_path}")

    # 三维聚类图
    pca_3d = PCA(n_components=3, random_state=RANDOM_STATE)
    X_pca_3d = pca_3d.fit_transform(X_scaled)
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    scatter = ax.scatter(X_pca_3d[:, 0], X_pca_3d[:, 1], X_pca_3d[:, 2],
                         c=cluster_labels, cmap='viridis', alpha=0.7, edgecolor='k', s=30)
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    ax.set_zlabel('PC3')
    ax.set_title(f'PCA 三维投影 (KMeans 聚类, K={best_k})')
    plt.colorbar(scatter, ax=ax, label='聚类标签', shrink=0.5)
    plt.tight_layout()
    cluster_3d_path = os.path.join(output_dir, 'pca_3d_clustered.png')
    save_figure(fig, cluster_3d_path, dpi=FIGURE_DPI)
    logger.info(f"  PCA 三维聚类图已保存: {cluster_3d_path}")

    # 交叉表：聚类 vs 结局变量
    target = TARGET_VARIABLE
    if target in df_original.columns:
        crosstab_target = pd.crosstab(cluster_labels, df_original[target],
                                      rownames=['聚类'], colnames=[target])
        crosstab_target_norm = pd.crosstab(cluster_labels, df_original[target],
                                           normalize='index', rownames=['聚类'], colnames=[target])
        target_csv = os.path.join(output_dir, 'cluster_vs_target_crosstab.csv')
        crosstab_target.to_csv(target_csv, encoding='utf-8-sig')
        target_norm_csv = os.path.join(output_dir, 'cluster_vs_target_proportions.csv')
        crosstab_target_norm.to_csv(target_norm_csv, encoding='utf-8-sig')
        logger.info(f"  聚类 vs {target} 交叉表已保存: {target_csv}")

    # 交叉表：聚类 vs 风险等级
    risk = RISK_VARIABLE
    if risk in df_original.columns:
        crosstab_risk = pd.crosstab(cluster_labels, df_original[risk],
                                    rownames=['聚类'], colnames=[risk])
        risk_csv = os.path.join(output_dir, 'cluster_vs_risk_crosstab.csv')
        crosstab_risk.to_csv(risk_csv, encoding='utf-8-sig')
        logger.info(f"  聚类 vs {risk} 交叉表已保存: {risk_csv}")

    return cluster_labels, best_k


# ==================== 生成降维与聚类摘要报告 ====================
def generate_dr_report(output_dir, explained_var, best_k, df_original):
    """
    生成降维与聚类分析的摘要报告。

    参数：
        output_dir : str, 输出目录
        explained_var : list, PCA 各主成分解释方差比例
        best_k : int, 最佳聚类数
        df_original : pd.DataFrame, 原始数据框
    """
    report_path = os.path.join(output_dir, 'dimensionality_reduction_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("研究生钓鱼邮件中招数据集 - 降维与聚类分析报告\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 80 + "\n\n")

        f.write("【主成分分析 (PCA)】\n")
        f.write(f"  前5个主成分解释方差比例:\n")
        for i, var in enumerate(explained_var[:5], 1):
            f.write(f"    PC{i}: {var:.4f} ({var*100:.2f}%)\n")
        cum_var = np.cumsum(explained_var)
        f.write(f"  前2个主成分累积解释方差: {cum_var[1]:.4f} ({cum_var[1]*100:.2f}%)\n")
        f.write(f"  前3个主成分累积解释方差: {cum_var[2]:.4f} ({cum_var[2]*100:.2f}%)\n\n")

        f.write("【t-SNE / UMAP】\n")
        f.write("  t-SNE 和 UMAP 是非线性降维方法，用于揭示数据的局部邻域结构。\n")
        f.write("  若投影图中不同结局的样本有分离趋势，表明特征空间包含一定的判别信息。\n\n")

        f.write("【KMeans 聚类】\n")
        f.write(f"  轮廓系数选择的最佳聚类数 K = {best_k}\n")
        f.write("  聚类结果与真实标签的交叉表已保存，可用于评估聚类与结局/风险等级的一致性。\n\n")

        f.write("=" * 80 + "\n")
        f.write("详细图表请查看 04_dimension_reduction 目录下的 PNG 文件。\n")

    logger.info(f"降维与聚类分析报告已保存至: {report_path}")


# ==================== 主函数 ====================
def main():
    """模块4主执行函数"""
    start_time = time.time()
    logger.info("=" * 80)
    logger.info("模块4：降维与聚类分析 - 开始运行")
    logger.info("=" * 80)

    # 1. 设置绘图环境
    setup_plotting_environment()

    # 2. 创建输出子目录
    subdirs = create_output_subdirs()
    output_dir = subdirs['dim_reduction']
    logger.info(f"输出目录: {output_dir}")

    # 3. 加载数据
    try:
        df, var_types = load_and_validate_data(CSV_PATH)
    except Exception as e:
        logger.error(f"数据加载失败: {e}")
        sys.exit(1)

    logger.info(f"数据加载成功。形状: {df.shape}")

    # 4. 数据编码与标准化
    logger.info("对数据进行编码与标准化...")
    df_encoded, feature_names = encode_dataframe_for_analysis(df, VAR_TYPES, ORDINAL_MAPPINGS)
    logger.info(f"编码后特征数: {df_encoded.shape[1]}")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_encoded)
    logger.info("数据标准化完成。")

    # 5. PCA 分析
    X_pca_2d_full, explained_var = perform_pca_analysis(X_scaled, df, output_dir)

    # 6. t-SNE 分析
    perform_tsne_analysis(X_scaled, df, output_dir)

    # 7. UMAP 分析
    perform_umap_analysis(X_scaled, df, output_dir)

    # 8. KMeans 聚类分析
    # 注意：传递的 X_pca 应为二维数据（用于可视化），这里取前两个主成分
    X_pca_2d = X_pca_2d_full[:, :2]
    cluster_labels, best_k = perform_clustering_analysis(X_scaled, df, X_pca_2d, output_dir)

    # 9. 生成摘要报告
    generate_dr_report(output_dir, explained_var, best_k, df)

    # 10. 运行完成
    end_time = time.time()
    elapsed = end_time - start_time
    logger.info(f"模块4运行完成，总耗时: {elapsed:.2f} 秒 ({elapsed/60:.2f} 分钟)")
    logger.info("=" * 80)

    # 11. 写入完成标志文件
    done_file = os.path.join(subdirs['log'], "04_dimension_reduction.done")
    with open(done_file, 'w', encoding='utf-8') as f:
        f.write(f"完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"编码后特征数: {df_encoded.shape[1]}\n")
        f.write(f"最佳聚类数 K: {best_k}\n")
        f.write(f"PCA 前2主成分累积方差: {np.cumsum(explained_var)[1]:.4f}\n")

    logger.info(f"完成标志文件已创建: {done_file}")

    plt.close('all')           # 关闭所有 matplotlib 图形
    import gc
    gc.collect()               # 强制垃圾回收

    return 0


# ==================== 脚本入口 ====================
if __name__ == "__main__":
    sys.exit(main())