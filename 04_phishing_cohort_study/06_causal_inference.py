#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模块6：双机器学习因果推断与中介效应分析（队列分析版，基于 V2.0 改编）
================================================================================
功能概述：
    本模块针对队列结局 IS_HIT_2026（2026年是否再次中招）进行因果推断，旨在量化
    历史行为特征（学生自身与导师）对2026年再次中招的因果效应，并检验学生自身中招
    行为在“导师行为 → 2026年中招”路径中的中介作用。
    与横截面版的主要区别：
        - 结局变量 : IS_HIT_2026，代表未来事件（2026年是否中招）。
        - 处理变量 : 保持不变，仍为背景特征、导师行为、学生行为等预测变量。
        - 因果 DAG : 通过 config.define_dag() 已更新为以 IS_HIT_2026 为终点的结构。
        - 中介分析 : 处理变量 → 学生行为（S_MAX_TYPE/S_HIT_YEARS）→ IS_HIT_2026。
        - 所有文本输出及图表标题均已适配新结局。

具体步骤：
    1. 加载训练/测试数据（X_train, X_test, y_train, y_test）和特征名。
    2. 加载最终指标表（metrics_final.csv），选择最佳预测模型（基于ABscore或AUC）。
       （模型训练时已使用 IS_HIT_2026 作为结局，此处选最佳模型无需修改。）
    3. 绘制因果有向无环图（DAG），展示变量间的因果假设（基于 config.define_dag()）。
    4. 对每个候选处理变量，使用**自定义双机器学习**（无需 econml）估计其
       对 IS_HIT_2026 的平均处理效应（ATE）及 95% 置信区间。
        - 自动跳过方差过小或与结局相关性过高的处理变量（防止泄漏）。
    5. 中介效应分析：
        - 以导师行为（T_MAX_TYPE, T_HIT_YEARS）为处理变量，
          学生行为（S_MAX_TYPE, S_HIT_YEARS）为中介变量，
          结局为 IS_HIT_2026。
        - 基于 Bootstrap 方法分解总效应为直接效应、间接效应，计算中介比例。
    6. 保存ATE估计结果（.csv）、中介效应结果（.csv）以及可视化条形图。
    7. 生成详细的因果推断分析报告（causal_inference_report.txt），
       内含中介效应解读和临床/政策建议。

输出文件（均保存在 OUTPUT_BASE/causal_inference/ 目录下）：
    - dag.png                                 : 因果有向无环图
    - causal_ate_estimates.csv                : 各处理变量的ATE估计值及95%置信区间
    - causal_ate_barplot.png/csv/txt          : ATE条形图及数据
    - mediation_results.csv                   : 中介效应分析结果（总效应、直接效应、间接效应、中介比例）
    - mediation_barplot.png/csv/txt           : 中介效应分解图
    - causal_inference_report.txt             : 详细因果推断报告

依赖模块：
    - config : 全局配置（功能开关、DAG定义、随机种子、排除特征等）
    - utils  : 公共工具函数（绘图保存、Bootstrap中介分析等）
    - 不再依赖 econml，使用自定义 DML 实现（基于 scikit-learn/numpy）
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
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_predict
from scipy.stats import pointbiserialr

import seaborn as sns
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette('husl')
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 导入配置和工具函数
try:
    from config import (
        OUTPUT_BASE, DO_CAUSAL_INFERENCE, RANDOM_STATE,
        setup_environment, define_dag, FEATURES_TO_EXCLUDE
    )
    from utils import (
        setup_plotting, save_plot_data_text, sobel_test, bootstrap_mediation
    )
except ImportError as e:
    print(f"导入模块失败: {e}")
    print("请确保 config.py 和 utils.py 文件存在且位于同一目录。")
    sys.exit(1)

# ---- 不再依赖 econml，使用自定义双机器学习实现 ----
ECONOML_AVAILABLE = True  # 兼容标志，所有功能均可用

try:
    import networkx as nx
    NETWORKX_AVAILABLE = True
except ImportError:
    NETWORKX_AVAILABLE = False

# ==================== 日志配置 ====================
LOG_DIR = os.path.join(OUTPUT_BASE, "LOG")
os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, "06_causal_inference.log"), encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


# ==================== DAG 绘制 ====================
def plot_dag(nodes, edges, save_dir):
    """
    绘制因果有向无环图（DAG）并保存为 PNG。

    参数：
        nodes : list of str, 图中所有节点名称
        edges : list of tuple, 有向边列表，例如 ('A', 'B') 表示 A → B
        save_dir : str, 保存目录
    """
    if not NETWORKX_AVAILABLE:
        logger.warning("未安装 networkx，无法绘制 DAG 图，将输出文本描述。")
        with open(os.path.join(save_dir, "dag_description.txt"), 'w', encoding='utf-8') as f:
            f.write(f"节点: {nodes}\n边: {edges}\n")
        return

    try:
        G = nx.DiGraph()
        G.add_nodes_from(nodes)
        G.add_edges_from(edges)

        plt.figure(figsize=(16, 12))
        pos = nx.spring_layout(G, k=3, seed=42)
        nx.draw_networkx_nodes(G, pos, node_size=2000, node_color='lightblue', alpha=0.9)
        nx.draw_networkx_labels(G, pos, font_size=9)
        nx.draw_networkx_edges(G, pos, edge_color='gray', arrows=True,
                               arrowsize=25, arrowstyle='->', width=2,
                               connectionstyle="arc3,rad=0.05")
        # 注意：标题中已标注为队列结局
        plt.title("因果有向无环图 (DAG) - 钓鱼邮件中招风险预测（队列分析版，结局: IS_HIT_2026）", fontsize=16)
        plt.axis('off')
        plt.tight_layout()

        dag_path = os.path.join(save_dir, "dag.png")
        plt.savefig(dag_path, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"因果 DAG 已保存至: {dag_path}")
    except Exception as e:
        logger.error(f"绘制 DAG 失败: {e}")


# ==================== 自定义双机器学习 ATE 估计 ====================
def _ols_coef_std(y, X):
    """
    最小二乘回归，返回系数向量及标准误向量（X 需包含常数项）。
    使用 X'X 的逆计算协方差矩阵，假设同方差。
    """
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    residuals = y - X @ beta
    n, p = X.shape
    sigma2 = np.sum(residuals**2) / (n - p)
    try:
        cov = sigma2 * np.linalg.inv(X.T @ X)
        se = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        # 若矩阵不可逆，使用伪逆
        cov = sigma2 * np.linalg.pinv(X.T @ X)
        se = np.sqrt(np.diag(cov))
    return beta, se


def dml_ate(y, T, X, model_y=None, model_t=None, cv=5, random_state=None):
    """
    使用双机器学习（Double Machine Learning）估计平均处理效应（ATE）。

    参数：
        y : np.ndarray, 结局变量 (0/1 或连续)
        T : np.ndarray, 处理变量（连续或二值）
        X : np.ndarray, 协变量矩阵
        model_y : 用于拟合 E[Y|X] 的回归模型（默认 RandomForestRegressor）
        model_t : 用于拟合 E[T|X] 的回归模型（默认 RandomForestRegressor）
        cv : int, 交叉验证折数
        random_state : int or None

    返回：
        ate : float, 平均处理效应
        ci_lower : float, 95% 置信区间下限
        ci_upper : float, 95% 置信区间上限
    """
    if model_y is None:
        model_y = RandomForestRegressor(n_estimators=100, random_state=random_state)
    if model_t is None:
        model_t = RandomForestRegressor(n_estimators=100, random_state=random_state)
    if random_state is not None:
        np.random.seed(random_state)

    # 交叉拟合获取残差
    y_pred = cross_val_predict(model_y, X, y, cv=cv, n_jobs=-1)
    t_pred = cross_val_predict(model_t, X, T, cv=cv, n_jobs=-1)
    y_res = y - y_pred
    t_res = T - t_pred

    # 最终回归：y_res ~ t_res （含截距项）
    X_final = np.column_stack([np.ones(len(y_res)), t_res])
    beta, se = _ols_coef_std(y_res, X_final)
    ate = beta[1]
    ate_se = se[1]
    ci_lower = ate - 1.96 * ate_se
    ci_upper = ate + 1.96 * ate_se
    return ate, ci_lower, ci_upper


# ==================== 辅助函数 ====================
def check_treatment_correlation(X, y, treatment):
    """
    计算处理变量与结局 IS_HIT_2026 的点双列相关系数，用于检查泄漏风险。

    参数：
        X : pd.DataFrame, 特征矩阵（训练集）
        y : np.ndarray, 结局标签（IS_HIT_2026，0/1）
        treatment : str, 处理变量列名

    返回：
        corr : float or None, 相关系数
        pval : float or None, p值
    """
    try:
        x_vals = X[treatment].values
        if not np.issubdtype(x_vals.dtype, np.number):
            le = LabelEncoder()
            x_vals = le.fit_transform(x_vals).astype(float)
        corr, pval = pointbiserialr(y, x_vals)
        return corr, pval
    except Exception as e:
        logger.warning(f"计算相关性失败: {e}")
        return None, None


def estimate_mediation_effect(X, T, M, Y, n_bootstrap=200):
    """
    使用 Bootstrap 方法估计中介效应：
        T (处理变量) → M (中介变量) → Y (结局 IS_HIT_2026)

    采用线性回归模型进行中介分析：
        M ~ a*T + X
        Y ~ c'*T + b*M + X
    间接效应 = a * b
    总效应 = c' + a*b
    中介比例 = 间接效应 / 总效应

    参数：
        X : np.ndarray or None, 协变量矩阵（不包含 T 和 M）
        T : np.ndarray, 处理变量值
        M : np.ndarray, 中介变量值
        Y : np.ndarray, 结局变量值（IS_HIT_2026，0/1）
        n_bootstrap : int, Bootstrap 重抽样次数，默认200

    返回：
        dict or None: 包含总效应、直接效应、间接效应及其置信区间的字典，
                      若失败则返回 None。
    """
    from sklearn.linear_model import LinearRegression
    from sklearn.utils import resample

    np.random.seed(RANDOM_STATE)
    n = len(Y)

    # ---------- 原始样本估计 ----------
    model_m = LinearRegression()
    X_m = np.column_stack([T, X]) if X is not None else T.reshape(-1, 1)
    model_m.fit(X_m, M)
    a = model_m.coef_[0]

    model_y = LinearRegression()
    X_y = np.column_stack([T, M, X]) if X is not None else np.column_stack([T, M])
    model_y.fit(X_y, Y)
    c_prime = model_y.coef_[0]   # 直接效应
    b = model_y.coef_[1]         # M 的效应
    indirect = a * b
    total = c_prime + indirect

    # ---------- Bootstrap ----------
    indirect_boot = []
    direct_boot = []
    total_boot = []
    for _ in range(n_bootstrap):
        idx = resample(range(n), n_samples=n, replace=True)
        T_b = T[idx]
        M_b = M[idx]
        Y_b = Y[idx]
        X_b = X[idx] if X is not None else None
        try:
            X_m_b = np.column_stack([T_b, X_b]) if X_b is not None else T_b.reshape(-1, 1)
            model_m_b = LinearRegression().fit(X_m_b, M_b)
            a_b = model_m_b.coef_[0]
            X_y_b = np.column_stack([T_b, M_b, X_b]) if X_b is not None else np.column_stack([T_b, M_b])
            model_y_b = LinearRegression().fit(X_y_b, Y_b)
            c_prime_b = model_y_b.coef_[0]
            b_b = model_y_b.coef_[1]
            indirect_boot.append(a_b * b_b)
            direct_boot.append(c_prime_b)
            total_boot.append(c_prime_b + a_b * b_b)
        except Exception:
            continue

    if len(indirect_boot) == 0:
        return None

    indirect_boot = np.array(indirect_boot)
    direct_boot = np.array(direct_boot)
    total_boot = np.array(total_boot)

    return {
        'total_effect': np.mean(total_boot),
        'total_ci_lower': np.percentile(total_boot, 2.5),
        'total_ci_upper': np.percentile(total_boot, 97.5),
        'direct_effect': np.mean(direct_boot),
        'direct_ci_lower': np.percentile(direct_boot, 2.5),
        'direct_ci_upper': np.percentile(direct_boot, 97.5),
        'indirect_effect': np.mean(indirect_boot),
        'indirect_ci_lower': np.percentile(indirect_boot, 2.5),
        'indirect_ci_upper': np.percentile(indirect_boot, 97.5),
        'proportion_mediated': np.mean(indirect_boot) / np.mean(total_boot) if np.mean(total_boot) != 0 else np.nan
    }


# ==================== 主函数 ====================
def main():
    start_time = time.time()
    logger.info("=" * 70)
    logger.info("模块6：因果推断与中介效应分析（队列结局: IS_HIT_2026）开始运行")
    logger.info("=" * 70)

    if not DO_CAUSAL_INFERENCE:
        logger.info("因果推断已禁用，跳过。")
        return

    # 原 econml 检查已移除，使用自定义 DML 替代
    # if not ECONOML_AVAILABLE: ...

    setup_environment()
    setup_plotting()

    save_dir = os.path.join(OUTPUT_BASE, "causal_inference")
    os.makedirs(save_dir, exist_ok=True)

    # ========== 1. 绘制因果 DAG ==========
    logger.info("生成因果有向无环图（DAG），结局变量为 IS_HIT_2026...")
    nodes, edges = define_dag()      # config 中已重构
    plot_dag(nodes, edges, save_dir)

    # ========== 2. 加载数据 ==========
    logger.info("加载训练/测试数据...")
    X_train = joblib.load(os.path.join(OUTPUT_BASE, "X_train.joblib"))
    X_test = joblib.load(os.path.join(OUTPUT_BASE, "X_test.joblib"))
    y_train = pickle.load(open(os.path.join(OUTPUT_BASE, "y_train.pkl"), "rb"))
    y_test = pickle.load(open(os.path.join(OUTPUT_BASE, "y_test.pkl"), "rb"))
    feature_names = pickle.load(open(os.path.join(OUTPUT_BASE, "feature_names.pkl"), "rb"))

    logger.info(f"训练集: {X_train.shape[0]} 样本, 测试集: {X_test.shape[0]} 样本")
    logger.info(f"特征数: {len(feature_names)}")
    logger.info(f"已排除泄漏/共线特征: {FEATURES_TO_EXCLUDE}")
    logger.info(f"训练集阳性率（IS_HIT_2026=1）: {y_train.mean():.3f}")

    # ========== 3. 选择最佳预测模型 ==========
    metrics_path = os.path.join(OUTPUT_BASE, "metrics_final.csv")
    if not os.path.exists(metrics_path):
        logger.error("未找到 metrics_final.csv，请先运行模块4。")
        sys.exit(1)
    metrics_df = pd.read_csv(metrics_path, index_col=0)
    if 'ABscore' in metrics_df.columns and not metrics_df['ABscore'].isna().all():
        best_model_name = metrics_df['ABscore'].idxmax()
        best_score = metrics_df.loc[best_model_name, 'ABscore']
        logger.info(f"基于 ABscore 选择最佳模型: {best_model_name} (ABscore={best_score:.4f})")
    else:
        best_model_name = metrics_df['AUC'].idxmax()
        best_score = metrics_df.loc[best_model_name, 'AUC']
        logger.info(f"基于 AUC 选择最佳模型: {best_model_name} (AUC={best_score:.4f})")

    # ========== 4. 定义候选处理变量 ==========
    # 包括有序/数值特征，以及部分独热编码产生的二值特征（如学科门类、一级学科）
    potential_treatments = [
        'PYCCMC', 'XWLX', 'XSLX',
        'T_HIT_YEARS', 'T_MAX_TYPE',
        'S_HIT_YEARS', 'S_MAX_TYPE',
    ]
    # 添加所有学科门类和一级学科的独热编码特征
    for feat in feature_names:
        if feat.startswith('SSXKMLMC_') or feat.startswith('SSYJXKMC_'):
            potential_treatments.append(feat)

    # 确保处理变量存在于训练集中
    available_treatments = [t for t in potential_treatments if t in X_train.columns and t not in FEATURES_TO_EXCLUDE]
    logger.info(f"可用的处理变量: {available_treatments}")

    # ========== 5. ATE估计（自定义 DML） ==========
    ate_results = {}
    VARIANCE_THRESHOLD = 0.01        # 方差过小跳过
    CORR_THRESHOLD = 0.8             # 与结局相关性过高跳过（防止泄漏）

    for treat in available_treatments:
        logger.info(f"\n处理变量: {treat}")
        T_train = X_train[treat].values

        var_T = np.var(T_train)
        if var_T < VARIANCE_THRESHOLD:
            logger.warning(f"  方差过小 ({var_T:.6f})，跳过")
            ate_results[treat] = {'ATE': np.nan, 'CI_lower': np.nan, 'CI_upper': np.nan, 'skip_reason': 'low_variance'}
            continue

        corr, pval = check_treatment_correlation(X_train, y_train, treat)
        if corr is not None and abs(corr) > CORR_THRESHOLD:
            logger.warning(f"  与 IS_HIT_2026 相关性过高 (corr={corr:.4f})，跳过")
            ate_results[treat] = {'ATE': np.nan, 'CI_lower': np.nan, 'CI_upper': np.nan,
                                  'skip_reason': f'high_correlation_{corr:.3f}'}
            continue

        # 协变量：除当前处理变量外的所有特征
        feature_cols = [f for f in feature_names if f != treat]
        X_train_c = X_train[feature_cols].values
        T_train_num = T_train.astype(float)

        try:
            # 使用自定义双机器学习估计 ATE
            model_y = RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE)
            model_t = RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE)
            ate, ci_lower, ci_upper = dml_ate(
                y=y_train,
                T=T_train_num,
                X=X_train_c,
                model_y=model_y,
                model_t=model_t,
                cv=5,
                random_state=RANDOM_STATE
            )
            ate_results[treat] = {
                'ATE': ate,
                'CI_lower': ci_lower,
                'CI_upper': ci_upper,
                'skip_reason': None
            }
            logger.info(f"  ATE = {ate:.4f}, 95% CI: ({ci_lower:.4f}, {ci_upper:.4f})")
        except Exception as e:
            logger.error(f"  估计失败: {e}")
            ate_results[treat] = {'ATE': np.nan, 'CI_lower': np.nan, 'CI_upper': np.nan, 'skip_reason': str(e)}

    # 保存ATE结果
    ate_df = pd.DataFrame([{
        'Treatment': k,
        'ATE': v['ATE'],
        'CI_lower': v['CI_lower'],
        'CI_upper': v['CI_upper'],
        'Skip_Reason': v.get('skip_reason', '')
    } for k, v in ate_results.items()])
    ate_csv = os.path.join(save_dir, 'causal_ate_estimates.csv')
    ate_df.to_csv(ate_csv, index=False)
    logger.info(f"ATE估计结果已保存: {ate_csv}")

    # 绘制ATE条形图
    valid_ate_df = ate_df.dropna(subset=['ATE'])
    if not valid_ate_df.empty:
        fig_ate, ax_ate = plt.subplots(figsize=(10, 6))
        treatments = valid_ate_df['Treatment']
        ate_vals = valid_ate_df['ATE']
        ci_low = valid_ate_df['CI_lower']
        ci_high = valid_ate_df['CI_upper']
        y_pos = np.arange(len(treatments))
        errors = [ate_vals - ci_low, ci_high - ate_vals]
        colors = ['#d62728' if a > 0 else '#1f77b4' for a in ate_vals]  # 红正蓝负
        ax_ate.barh(y_pos, ate_vals, xerr=errors, capsize=5, color=colors, alpha=0.7)
        ax_ate.set_yticks(y_pos)
        ax_ate.set_yticklabels(treatments)
        ax_ate.axvline(x=0, color='black', linestyle='--')
        ax_ate.set_xlabel('平均处理效应 (ATE)')
        ax_ate.set_title('各处理变量对 IS_HIT_2026 的平均处理效应（队列分析，基于自定义 DML）')
        plt.tight_layout()
        save_plot_data_text(fig_ate, {'Treatment': treatments, 'ATE': ate_vals},
                            "ATE估计值及95%置信区间。红色:风险因素（增加2026年中招概率）,蓝色:保护因素。",
                            save_dir, 'causal_ate_barplot')

    # ========== 6. 中介效应分析 ==========
    logger.info("\n开始中介效应分析（路径: 导师行为 → 学生行为 → IS_HIT_2026）...")
    mediation_pairs = [
        ('T_MAX_TYPE', 'S_MAX_TYPE'),
        ('T_HIT_YEARS', 'S_HIT_YEARS')
    ]
    mediation_results = []
    for T_name, M_name in mediation_pairs:
        if T_name not in X_train.columns or M_name not in X_train.columns:
            logger.warning(f"中介分析跳过: {T_name} 或 {M_name} 不在特征集中")
            continue
        logger.info(f"中介分析: {T_name} → {M_name} → IS_HIT_2026")
        T = X_train[T_name].values.astype(float)
        M = X_train[M_name].values.astype(float)
        # 协变量：排除 T, M 以及其他可能的中介/结局变量
        cov_cols = [f for f in feature_names if f not in [T_name, M_name, 'IS_HIT_2026']]
        X_cov = X_train[cov_cols].values

        res = estimate_mediation_effect(X_cov, T, M, y_train, n_bootstrap=200)
        if res:
            res['treatment'] = T_name
            res['mediator'] = M_name
            mediation_results.append(res)
            logger.info(f"  总效应: {res['total_effect']:.4f}, 直接效应: {res['direct_effect']:.4f}, "
                        f"间接效应: {res['indirect_effect']:.4f}, 中介比例: {res['proportion_mediated']:.2%}")

    if mediation_results:
        med_df = pd.DataFrame(mediation_results)
        med_csv = os.path.join(save_dir, 'mediation_results.csv')
        med_df.to_csv(med_csv, index=False)
        logger.info(f"中介效应结果已保存: {med_csv}")

        # 绘制中介效应分解图
        fig_med, ax_med = plt.subplots(figsize=(8, 6))
        x = np.arange(len(med_df))
        width = 0.35
        ax_med.bar(x - width/2, med_df['direct_effect'], width, label='直接效应', color='steelblue')
        ax_med.bar(x + width/2, med_df['indirect_effect'], width, label='间接效应', color='darkorange')
        ax_med.set_xticks(x)
        ax_med.set_xticklabels(med_df['treatment'] + ' → ' + med_df['mediator'] + ' → IS_HIT_2026')
        ax_med.axhline(0, color='black', linewidth=0.5)
        ax_med.set_ylabel('效应值（对 IS_HIT_2026 概率的影响）')
        ax_med.set_title('中介效应分解（队列分析）')
        ax_med.legend()
        plt.tight_layout()
        save_plot_data_text(fig_med,
                            {'treatment': med_df['treatment'], 'mediator': med_df['mediator'],
                             'direct': med_df['direct_effect'], 'indirect': med_df['indirect_effect']},
                            "中介效应分解图。直接效应 + 间接效应 = 总效应。",
                            save_dir, 'mediation_barplot')

    # ========== 7. 生成因果推断分析报告 ==========
    report_path = os.path.join(save_dir, "causal_inference_report.txt")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("钓鱼邮件中招风险预测 - 因果推断与中介效应分析报告（队列分析版）\n")
        f.write("=" * 70 + "\n")
        f.write(f"生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"结局变量: IS_HIT_2026（2026年是否再次中招）\n")
        f.write(f"使用预测模型: {best_model_name}\n")
        f.write(f"因果估计方法: 自定义双机器学习 (RandomForest + 交叉拟合)，无 econml 依赖\n")
        f.write(f"已排除泄漏/共线特征: {FEATURES_TO_EXCLUDE}\n\n")

        f.write("【平均处理效应 (ATE) 估计结果】\n")
        f.write("-" * 70 + "\n")
        for _, row in ate_df.dropna(subset=['ATE']).iterrows():
            sig = "显著" if not (row['CI_lower'] <= 0 <= row['CI_upper']) else "不显著"
            f.write(f"{row['Treatment']}: ATE={row['ATE']:.4f} "
                    f"(95% CI: {row['CI_lower']:.4f}~{row['CI_upper']:.4f}) [{sig}]\n")

        f.write("\n【中介效应分析结果】\n")
        f.write("-" * 70 + "\n")
        if mediation_results:
            for res in mediation_results:
                f.write(f"\n处理变量: {res['treatment']} → 中介变量: {res['mediator']} → IS_HIT_2026\n")
                f.write(f"  总效应: {res['total_effect']:.4f} "
                        f"(95% CI: {res['total_ci_lower']:.4f}~{res['total_ci_upper']:.4f})\n")
                f.write(f"  直接效应: {res['direct_effect']:.4f} "
                        f"(95% CI: {res['direct_ci_lower']:.4f}~{res['direct_ci_upper']:.4f})\n")
                f.write(f"  间接效应: {res['indirect_effect']:.4f} "
                        f"(95% CI: {res['indirect_ci_lower']:.4f}~{res['indirect_ci_upper']:.4f})\n")
                f.write(f"  中介比例: {res['proportion_mediated']:.2%}\n")
        else:
            f.write("未完成有效的中介效应分析。\n")

        f.write("\n【方法学说明】\n")
        f.write("- ATE估计基于自定义双机器学习（5折交叉拟合），控制所有观测协变量。\n")
        f.write("- 中介效应采用Bootstrap法(200次)估计置信区间。\n")
        f.write("- 结论基于观察性数据，因果关系需谨慎解读，尚需进一步研究验证。\n")

    logger.info(f"因果推断分析报告已保存: {report_path}")

    end_time = time.time()
    elapsed = end_time - start_time
    logger.info(f"模块6运行结束，耗时 {elapsed:.2f} 秒 ({elapsed/60:.2f} 分钟)")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()