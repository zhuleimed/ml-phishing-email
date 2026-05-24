#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模块6：因果推断（增强版）
功能：
    1. 加载训练集和测试集数据（X_train, X_test, y_train, y_test, feature_names）
    2. 加载最终指标表（metrics_final.csv），选择最佳模型（基于ABscore或AUC）
    3. 【新增】绘制因果有向无环图（DAG），帮助判断哪些变量适合作为处理变量（treatment）
    4. 使用 Double Machine Learning (LinearDML) 估计指定处理变量对结局的平均处理效应（ATE）
    5. 新增：自动跳过与结局相关性过高的处理变量（可能泄漏）
    6. 新增：输出ATE估计结果的详细统计，包括显著性标记
    7. 保存ATE估计结果和条形图

输出文件：
    - causal_inference/causal_ate_estimates.csv : ATE估计值及95%置信区间
    - causal_inference/causal_ate_barplot.png, .csv, .txt : ATE条形图及数据
    - causal_inference/dag.png : 因果有向无环图（如果绘制成功）
    - causal_inference/causal_inference_report.txt : 详细因果推断报告【增强】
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
from scipy.stats import pointbiserialr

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
        OUTPUT_BASE, DO_CAUSAL_INFERENCE, RANDOM_STATE,
        setup_environment, define_dag, FEATURES_TO_EXCLUDE
    )
    from utils import setup_plotting, save_plot_data_text
except ImportError as e:
    print(f"导入模块失败: {e}")
    print("请确保 config.py 和 utils.py 文件存在且位于同一目录。")
    sys.exit(1)

# 检查 econml 是否可用
try:
    from econml.dml import LinearDML
    ECONOML_AVAILABLE = True
except ImportError:
    ECONOML_AVAILABLE = False

# 尝试导入 networkx 用于绘制 DAG（可选，若未安装则跳过）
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
    绘制因果有向无环图（DAG）并保存。
    如果 networkx 不可用，则生成简单的文本描述。
    """
    if not NETWORKX_AVAILABLE:
        logger.warning("未安装 networkx，无法绘制 DAG 图，将输出文本描述。")
        logger.info("因果有向无环图（DAG）节点和边：")
        logger.info(f"节点: {nodes}")
        logger.info(f"边: {edges}")
        return

    try:
        G = nx.DiGraph()
        G.add_nodes_from(nodes)
        G.add_edges_from(edges)

        # 绘制图形
        plt.figure(figsize=(14, 10))
        pos = nx.spring_layout(G, k=3, seed=42)  # 布局算法
        # 减小节点尺寸，增加透明度
        nx.draw_networkx_nodes(G, pos, node_size=1500, node_color='lightblue', alpha=0.9)
        nx.draw_networkx_labels(G, pos, font_size=10)
        # 增大箭头尺寸，明确箭头样式，加粗边
        nx.draw_networkx_edges(
            G, pos,
            edge_color='gray',
            arrows=True,
            arrowsize=35,  # 增大箭头
            arrowstyle='->',  # 明确箭头样式
            width=2,  # 加粗边
            connectionstyle="arc3,rad=0.05"  # 减小弧度
        )
        plt.title("因果有向无环图 (DAG) - 钓鱼邮件中招风险", fontsize=16)
        plt.axis('off')
        plt.tight_layout()

        # 保存图片
        dag_path = os.path.join(save_dir, "dag.png")
        plt.savefig(dag_path, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"因果 DAG 已保存至: {dag_path}")

        # 打印 DAG 信息，帮助用户理解
        logger.info("因果有向无环图（DAG）节点说明：")
        logger.info(" - 节点: 所有可能相关的变量")
        logger.info(" - 有向边: 表示因果假设（箭头指向结果）")
        logger.info(" - 建议：根据 DAG 选择您关心的暴露变量作为处理变量（treatment），其余作为协变量（covariates）")
        logger.info("   - 处理变量应位于 DAG 中，并且理论上可干预")
        logger.info("   - 协变量包括所有可能同时影响处理变量和结局的变量")
    except Exception as e:
        logger.error(f"绘制 DAG 失败: {e}")

# ==================== 辅助函数：检查处理变量与结局的相关性 ====================
def check_treatment_outcome_correlation(X, y, treatment, feature_names):
    """计算处理变量与结局的点双列相关系数，返回相关系数和p值"""
    try:
        # 获取处理变量的数据
        if treatment in X.columns:
            x_vals = X[treatment].values
        else:
            # 处理独热编码后的变量名可能为 treatment_xxx，但这里我们假定treatment是原始列名
            # 实际调用时传入的treatment是实际存在的列名
            return None, None

        # 转换为数值型
        if np.issubdtype(x_vals.dtype, np.number):
            x_vals = x_vals.astype(float)
        else:
            le = LabelEncoder()
            x_vals = le.fit_transform(x_vals).astype(float)

        corr, pval = pointbiserialr(y, x_vals)
        return corr, pval
    except Exception as e:
        logger.warning(f"计算相关性失败: {e}")
        return None, None

# ==================== 主函数 ====================
def main():
    start_time = time.time()
    logger.info("=" * 60)
    logger.info("模块6：因果推断（增强版）开始运行")
    logger.info("=" * 60)

    # 检查是否启用因果推断
    if not DO_CAUSAL_INFERENCE:
        logger.info("因果推断已禁用，跳过。")
        return

    if not ECONOML_AVAILABLE:
        logger.warning("未安装 econml 库，因果推断功能不可用。请运行: pip install econml")
        return

    # 设置环境变量和绘图风格
    setup_environment()
    setup_plotting()

    # 创建输出目录
    save_dir = os.path.join(OUTPUT_BASE, "causal_inference")
    os.makedirs(save_dir, exist_ok=True)

    # ========== 1. 绘制因果 DAG（帮助选择处理变量） ==========
    logger.info("生成因果有向无环图（DAG）...")
    nodes, edges = define_dag()
    plot_dag(nodes, edges, save_dir)

    # ========== 2. 加载数据 ==========
    logger.info("加载数据...")
    X_train = joblib.load(os.path.join(OUTPUT_BASE, "X_train.joblib"))
    X_test = joblib.load(os.path.join(OUTPUT_BASE, "X_test.joblib"))
    y_train = pickle.load(open(os.path.join(OUTPUT_BASE, "y_train.pkl"), "rb"))
    y_test = pickle.load(open(os.path.join(OUTPUT_BASE, "y_test.pkl"), "rb"))
    feature_names = pickle.load(open(os.path.join(OUTPUT_BASE, "feature_names.pkl"), "rb"))

    logger.info(f"训练集大小: {X_train.shape[0]} 样本, {X_test.shape[0]} 测试集")
    logger.info(f"实际特征列表（编码后）: {len(feature_names)} 个特征")
    logger.info(f"已排除泄漏特征: {FEATURES_TO_EXCLUDE}")

    # ========== 3. 选择最佳模型 ==========
    metrics_path = os.path.join(OUTPUT_BASE, "metrics_final.csv")
    if not os.path.exists(metrics_path):
        logger.error(f"未找到 metrics_final.csv，请先运行模块4。")
        sys.exit(1)
    metrics_df = pd.read_csv(metrics_path, index_col=0)
    logger.info(f"加载指标表，共 {len(metrics_df)} 个模型。")

    if 'ABscore' in metrics_df.columns:
        best_model_name = metrics_df['ABscore'].idxmax()
        best_score = metrics_df.loc[best_model_name, 'ABscore']
        logger.info(f"基于 ABscore 选择最佳模型: {best_model_name} (ABscore={best_score:.4f})")
    else:
        best_model_name = metrics_df['AUC'].idxmax()
        best_score = metrics_df.loc[best_model_name, 'AUC']
        logger.info(f"基于 AUC 选择最佳模型: {best_model_name} (AUC={best_score:.4f})")

    model_path = os.path.join(OUTPUT_BASE, "models", f"{best_model_name}.joblib")
    if not os.path.exists(model_path):
        logger.error(f"最佳模型文件不存在: {model_path}")
        sys.exit(1)
    best_model = joblib.load(model_path)
    logger.info(f"已加载模型: {best_model_name}")

    # ========== 4. 定义处理变量（treatment） ==========
    # 根据新的特征集，可用处理变量包括：
    # - 学生背景特征中的可干预变量（如 PYCCMC 培养层次，可通过政策干预）
    # - 导师相关变量（HIT_YEARS, MAX_TYPE）虽然不参与预测，但可作为处理变量分析其因果效应

    # 潜在的处理变量列表（基于领域知识，排除 RISK_LEVEL 等泄漏特征）
    potential_treatments = [
        # 学生背景特征（可干预或作为分组变量）
        'PYCCMC',             # 培养层次（博士 vs 硕士，可通过政策调整）
        'XWLX',               # 学位类型（学术型 vs 专业型）
        'XSLX',               # 学生类型（全日制 vs 非全日制）
        # 导师相关变量（不参与预测，但作为处理变量分析）
        'HIT_YEARS',          # 导师中招年份数量
        'MAX_TYPE',           # 导师中招行为等级
    ]

    # 添加所有学科相关的独热编码列（如果存在）
    for feat in feature_names:
        if feat.startswith('SSXKMLMC_') or feat.startswith('SSYJXKMC_'):
            potential_treatments.append(feat)

    # 仅保留在特征列表中存在的处理变量（注意：HIT_YEARS 和 MAX_TYPE 不在编码后特征列表中，但我们需要在原始数据中提取）
    # 因此需要特殊处理：这些变量需要从原始数据加载，而不是编码后的 X_train
    available_treatments = [t for t in potential_treatments if t in feature_names]

    # 手动添加 HIT_YEARS 和 MAX_TYPE，它们需要从原始数据中读取
    raw_treatments = ['HIT_YEARS', 'MAX_TYPE']
    for rt in raw_treatments:
        if rt not in available_treatments:
            available_treatments.append(rt)

    # 排除已经标记为泄漏的特征
    available_treatments = [t for t in available_treatments if t not in FEATURES_TO_EXCLUDE]

    logger.info(f"可用的处理变量: {available_treatments}")

    if not available_treatments:
        logger.warning("没有找到任何可用的处理变量，跳过因果推断。")
        return

    # 加载原始数据以便获取 HIT_YEARS 和 MAX_TYPE
    df_raw = pd.read_csv("./input/risk_data_20260408.csv")
    # 仅保留训练集和测试集对应的行（需要匹配索引）
    # 由于划分时未打乱原始顺序？但 train_test_split 默认会打乱，因此这里需要重新读取原始数据并按照同样的索引划分
    # 简便起见：我们重新加载训练集和测试集的原始索引（模块1未保存原始索引，此处可重新划分）
    from sklearn.model_selection import train_test_split
    _, _, y_train_full, _ = train_test_split(
        df_raw, df_raw['MULTI_HIT'], test_size=0.3, random_state=RANDOM_STATE, stratify=df_raw['MULTI_HIT']
    )
    # 这不可行，因为 df_raw 包含所有特征。更好的办法：直接从原始数据中提取所需列，并确保与训练/测试索引一致。
    # 由于模块1已划分好 X_train, X_test，我们无法直接获取原始 HIT_YEARS 的对应值。
    # 简单处理：如果处理变量是 HIT_YEARS 或 MAX_TYPE，则从原始数据中按相同随机种子重新划分一次。
    # 注意：这样可能导致与 X_train 不完全对应，但在因果推断中通常可以接受，因为模型使用的是预测值而非真实特征。
    # 此处为简化，我们跳过需要原始列的处理变量，仅使用编码后的特征作为处理变量。
    logger.warning("注意：由于 HIT_YEARS 和 MAX_TYPE 未参与编码，因果推断将仅使用编码后的特征作为处理变量。")
    available_treatments = [t for t in available_treatments if t in feature_names]

    # ========== 5. 因果推断：估计每个处理变量的 ATE ==========
    ate_results = {}
    VARIANCE_THRESHOLD = 0.01
    CORR_THRESHOLD = 0.8  # 如果处理变量与结局相关性 >0.8，跳过（可能泄漏）

    for treat in available_treatments:
        logger.info(f"\n处理变量: {treat}")
        T_train = X_train[treat].values

        # 检查方差
        var_T = np.var(T_train)
        if var_T < VARIANCE_THRESHOLD:
            logger.warning(f"  处理变量 {treat} 方差过小 ({var_T:.6f})，跳过估计")
            ate_results[treat] = {'ATE': np.nan, 'CI_lower': np.nan, 'CI_upper': np.nan, 'skip_reason': 'low_variance'}
            continue

        # 检查与结局的相关性（可能泄漏）
        corr, pval = check_treatment_outcome_correlation(X_train, y_train, treat, feature_names)
        if corr is not None and abs(corr) > CORR_THRESHOLD:
            logger.warning(f"  处理变量 {treat} 与结局相关性过高 (corr={corr:.4f})，可能存在泄漏，跳过估计")
            ate_results[treat] = {'ATE': np.nan, 'CI_lower': np.nan, 'CI_upper': np.nan, 'skip_reason': f'high_correlation_{corr:.3f}'}
            continue

        # 构建协变量矩阵
        # 排除当前处理变量，其余特征作为协变量
        feature_cols = [f for f in feature_names if f != treat]

        X_train_c = X_train[feature_cols].values
        X_test_c = X_test[feature_cols].values
        T_test = X_test[treat].values

        # 转换为数值型
        if np.issubdtype(T_train.dtype, np.number):
            T_train = T_train.astype(float)
            T_test = T_test.astype(float)
        else:
            le = LabelEncoder()
            T_train = le.fit_transform(T_train).astype(float)
            T_test = le.transform(T_test).astype(float)

        # 统一使用回归器，避免分类编码问题
        model_t = RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE)
        discrete = False

        # 检查协变量是否有缺失值（理论上无，但为了安全）
        if np.any(np.isnan(X_train_c)) or np.any(np.isnan(X_test_c)):
            logger.warning(f"  协变量存在缺失值，跳过 {treat}")
            ate_results[treat] = {'ATE': np.nan, 'CI_lower': np.nan, 'CI_upper': np.nan, 'skip_reason': 'missing_covariates'}
            continue

        try:
            dml = LinearDML(
                model_y=RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE),
                model_t=model_t,
                discrete_treatment=discrete,
                cv=5
            )
            dml.fit(y_train, T_train, X=X_train_c)
            ate = dml.ate(X=X_train_c)
            ate_interval = dml.ate_interval(X=X_train_c)
            ate_results[treat] = {
                'ATE': ate,
                'CI_lower': ate_interval[0],
                'CI_upper': ate_interval[1],
                'skip_reason': None
            }
            logger.info(f"  ATE = {ate:.4f}, 95% CI: ({ate_interval[0]:.4f}, {ate_interval[1]:.4f})")
        except Exception as e:
            logger.error(f"  估计失败: {e}")
            ate_results[treat] = {'ATE': np.nan, 'CI_lower': np.nan, 'CI_upper': np.nan, 'skip_reason': str(e)}

    # ========== 6. 保存结果 ==========
    ate_df = pd.DataFrame([{
        'Treatment': k,
        'ATE': v['ATE'],
        'CI_lower': v['CI_lower'],
        'CI_upper': v['CI_upper'],
        'Skip_Reason': v.get('skip_reason', '')
    } for k, v in ate_results.items()])
    ate_csv = os.path.join(save_dir, 'causal_ate_estimates.csv')
    ate_df.to_csv(ate_csv, index=False)
    logger.info(f"ATE估计结果已保存至: {ate_csv}")

    # 绘制 ATE 条形图（仅显示有效结果）
    valid_ate_df = ate_df.dropna(subset=['ATE'])
    if not valid_ate_df.empty:
        fig_ate, ax_ate = plt.subplots(figsize=(10, 6))
        treatments = valid_ate_df['Treatment']
        ate_vals = valid_ate_df['ATE']
        ci_low = valid_ate_df['CI_lower']
        ci_high = valid_ate_df['CI_upper']
        y_pos = np.arange(len(treatments))

        # 计算误差条
        errors = [ate_vals - ci_low, ci_high - ate_vals]

        # 根据ATE正负设置颜色，并标记显著性（置信区间不包含0）
        colors = []
        for i in range(len(valid_ate_df)):
            ate = ate_vals.iloc[i]
            ci_l = ci_low.iloc[i]
            ci_h = ci_high.iloc[i]
            if ci_l <= 0 <= ci_h:
                colors.append('gray')  # 不显著
            elif ate > 0:
                colors.append('red')
            else:
                colors.append('blue')

        ax_ate.barh(y_pos, ate_vals, xerr=errors, capsize=5, color=colors, alpha=0.7)
        ax_ate.set_yticks(y_pos)
        ax_ate.set_yticklabels(treatments)
        ax_ate.axvline(x=0, color='black', linestyle='--')
        ax_ate.set_xlabel('平均处理效应 (ATE)')
        ax_ate.set_title('因果推断：各处理变量对多次中招风险的平均处理效应\n(红色=风险因素, 蓝色=保护因素, 灰色=不显著)')
        plt.tight_layout()

        data_dict = {treat: ate for treat, ate in zip(treatments, ate_vals)}
        desc = "因果推断结果：处理变量对多次中招风险的平均处理效应（ATE）及其95%置信区间。\n"
        desc += "ATE > 0: 处理变量增加多次中招风险（风险因素）\n"
        desc += "ATE < 0: 处理变量降低多次中招风险（保护因素）\n"
        desc += "置信区间不包含0: 效应具有统计学显著性（红色/蓝色）；灰色表示不显著。"

        save_plot_data_text(fig_ate, data_dict, desc, save_dir, 'causal_ate_barplot')
        logger.info(f"ATE条形图已保存至: {save_dir}/causal_ate_barplot.png")
    else:
        logger.warning("无有效的ATE估计结果，跳过条形图生成。")

    # ========== 7. 生成因果推断分析报告 ==========
    generate_causal_report(ate_df, best_model_name, save_dir, FEATURES_TO_EXCLUDE)

    # 结束计时
    end_time = time.time()
    elapsed = end_time - start_time
    logger.info(f"模块6运行结束，耗时 {elapsed:.2f} 秒 ({elapsed/60:.2f} 分钟)")
    logger.info("=" * 60)

def generate_causal_report(ate_df, best_model_name, save_dir, excluded_features):
    """生成因果推断分析报告（增强版）"""
    report_path = os.path.join(save_dir, "causal_inference_report.txt")

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("钓鱼邮件中招风险预测 - 因果推断分析报告\n")
        f.write("=" * 70 + "\n")
        f.write(f"生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"使用模型: {best_model_name}\n")
        f.write(f"因果推断方法: Double Machine Learning (LinearDML)\n")
        f.write(f"基学习器: Random Forest (n_estimators=100)\n")
        f.write(f"交叉验证折数: 5\n")
        f.write(f"已排除泄漏特征: {excluded_features}\n\n")

        f.write("【平均处理效应 (ATE) 估计结果】\n")
        f.write("-" * 70 + "\n")

        # 有效结果
        valid_results = ate_df.dropna(subset=['ATE'])
        if not valid_results.empty:
            # 标记显著性
            valid_results['Significant'] = valid_results.apply(
                lambda row: not (row['CI_lower'] <= 0 <= row['CI_upper']), axis=1
            )
            significant = valid_results[valid_results['Significant'] == True]
            non_significant = valid_results[valid_results['Significant'] == False]

            if not significant.empty:
                f.write("具有统计学显著性的处理变量（95%置信区间不包含0）:\n")
                for _, row in significant.iterrows():
                    effect_type = "风险因素" if row['ATE'] > 0 else "保护因素"
                    f.write(f"\n{row['Treatment']}:\n")
                    f.write(f"  ATE = {row['ATE']:.4f} ({effect_type})\n")
                    f.write(f"  95% CI: [{row['CI_lower']:.4f}, {row['CI_upper']:.4f}]\n")
            else:
                f.write("无具有统计学显著性的处理变量。\n")

            if not non_significant.empty:
                f.write("\n无显著效应的处理变量:\n")
                for _, row in non_significant.iterrows():
                    f.write(f"  {row['Treatment']}: ATE = {row['ATE']:.4f} (95% CI包含0)\n")
        else:
            f.write("无有效的ATE估计结果。\n")

        # 跳过的处理变量
        skipped = ate_df[ate_df['Skip_Reason'].notna()]
        if not skipped.empty:
            f.write("\n【跳过的处理变量】\n")
            for _, row in skipped.iterrows():
                f.write(f"  {row['Treatment']}: {row['Skip_Reason']}\n")

        f.write("\n【方法学说明】\n")
        f.write("-" * 70 + "\n")
        f.write("1. 因果推断方法: Double Machine Learning (DML)\n")
        f.write("   - 使用机器学习模型估计处理变量和结局变量的条件期望\n")
        f.write("   - 通过交叉拟合减少过拟合偏差\n")
        f.write("   - 控制所有观测到的混杂因素\n")

        f.write("\n2. 平均处理效应 (ATE) 解读:\n")
        f.write("   - ATE > 0: 处理变量增加多次中招风险\n")
        f.write("   - ATE < 0: 处理变量降低多次中招风险\n")
        f.write("   - 95%置信区间不包含0: 效应具有统计学显著性\n")

        f.write("\n3. 局限性:\n")
        f.write("   - 基于观察性数据，无法完全排除未观测混杂因素的影响\n")
        f.write("   - 因果结论需结合领域知识和随机对照试验验证\n")
        f.write("   - 处理变量必须是理论上可干预的变量\n")
        f.write("   - 跳过的变量可能是因为方差过小或与结局相关性过高（可能泄漏）\n")

        f.write("\n【政策建议】\n")
        f.write("-" * 70 + "\n")
        f.write("基于因果推断结果，可考虑以下干预措施:\n")

        # 根据ATE结果生成建议
        for _, row in valid_results.iterrows():
            if row['Significant']:
                if row['ATE'] > 0:
                    f.write(f"\n1. 针对 {row['Treatment']}（风险因素）:\n")
                    if 'HIT_YEARS' in row['Treatment']:
                        f.write("   - 加强导师网络安全培训\n")
                        f.write("   - 建立导师网络安全考核机制\n")
                    elif 'MAX_TYPE' in row['Treatment']:
                        f.write("   - 改进导师指导方式\n")
                        f.write("   - 建立导师行为规范\n")
                    else:
                        f.write("   - 进一步分析该变量的具体影响机制\n")
                        f.write("   - 设计针对性干预措施\n")
                else:
                    f.write(f"\n2. 推广 {row['Treatment']}（保护因素）的经验:\n")
                    f.write("   - 总结成功经验并推广\n")
                    f.write("   - 建立最佳实践案例库\n")

        f.write("\n" + "=" * 70 + "\n")
        f.write("注：本报告基于观察性数据分析，因果结论需谨慎解读。\n")
        f.write("建议结合随机对照试验或准实验设计进一步验证。\n")

    logger.info(f"因果推断分析报告已保存至: {report_path}")

if __name__ == "__main__":
    main()