#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配置模块：钓鱼邮件中招风险预测系统
集中管理所有可变参数、路径、开关、模型定义等。

重要修改历史：
    - 2026-04-09：移除 HIT_YEARS 和 MAX_TYPE 特征作为预测变量，保留 RISK_LEVEL 排除列表
    - 2026-04-12：新增核心变量分析模块配置（08_core_variables_analysis.py），支持对
                  HIT_YEARS、MAX_TYPE、MULTI_HIT、RISK_LEVEL 四变量的深度横截面研究
"""

import os
import numpy as np

# ==================== 路径配置 ====================
CSV_PATH = r"./input/risk_data_20260408.csv"  # 输入数据路径
OUTPUT_BASE = r"./output"                     # 输出根目录

# ==================== 功能开关 ====================
DO_HYPEROPT = True                     # 是否进行超参数搜索
SHAP_ENABLED = True                    # 是否进行SHAP分析
DO_CORRELATION_FILTER = False          # 是否进行相关性过滤（建议保持关闭）
DO_CAUSAL_INFERENCE = True             # 是否进行因果推断
DO_THRESHOLD_OPTIMIZATION = True       # 是否进行阈值优化
SAVE_INTERMEDIATE_RESULTS = True       # 是否保存中间数据

# ==================== 核心变量分析配置（新增模块08） ====================
# 说明：本配置块专门用于对原始数据中的四个核心变量进行横截面深度分析，
#      包括 HIT_YEARS（导师中招年份数量）、MAX_TYPE（导师中招行为等级）、
#      MULTI_HIT（学生是否多次中招）、RISK_LEVEL（综合风险等级）。
#      分析内容涵盖描述统计、相关性矩阵、条件概率、风险比、中介效应探索等。
#      分析结果保存在 output/core_variables_analysis/ 目录下。
DO_CORE_VARIABLES_ANALYSIS = True      # 是否启用核心变量深度分析模块（模块08）

# 核心变量分析专属参数
CORE_VAR_CORRELATION_METHOD = 'spearman'   # 相关性计算方法，可选 'pearson', 'spearman', 'kendall'
                                           # 推荐 'spearman' 以处理有序分类变量
CORE_VAR_HEATMAP_FIGSIZE = (10, 8)         # 相关性热力图尺寸（宽, 高）
CORE_VAR_COND_PROB_TOP_N = 5               # 条件概率分析时展示的Top N组合数（用于风险比计算）
CORE_VAR_SANKEY_ENABLED = True             # 是否绘制桑基图（需安装 plotly，若未安装则自动跳过）
CORE_VAR_MEDIATION_BOOTSTRAP = 500         # 中介效应分析的 Bootstrap 抽样次数（0表示不计算）

# 核心变量分析的输出子目录（相对于 OUTPUT_BASE）
CORE_VAR_OUTPUT_SUBDIR = "core_variables_analysis"

# ==================== 计算资源配置 ====================
MAX_CORES = 9                         # 限制使用的最大CPU核心数
N_JOBS = MAX_CORES                     # 超参数搜索使用的核数
PARALLEL_SHAP_WORKERS = 8              # SHAP并行进程数

# ==================== 随机种子 ====================
RANDOM_STATE = 2026                    # 固定随机种子

# ==================== 数据划分 ====================
TEST_SIZE = 0.3                        # 测试集比例

# ==================== 相关性过滤阈值 ====================
CORRELATION_THRESHOLD = 0.6            # 相关系数绝对值超过此值的特征视为冗余

# ==================== 阈值优化配置 ====================
THRESHOLD_GRID_STEP = 0.01             # 阈值网格搜索步长
SENSITIVITY_TARGET = 0.9               # 灵敏度目标值
SPECIFICITY_TARGET = 0.9               # 特异度目标值

# ==================== 需要排除的特征（防止数据泄漏） ====================
# 注意：以下特征在预测模型构建（模块01-04、09-10）中被排除，但在模块08核心变量分析中会重新纳入分析。
FEATURES_TO_EXCLUDE = ['RISK_LEVEL']

# ==================== 变量类型定义 ====================
# 注意：已移除 HIT_YEARS 和 MAX_TYPE 作为预测特征，仅保留学生背景特征（共8个）
VAR_TYPES = {
    # 特征变量（8个）
    'SSXKMLMC': 'nominal',      # 所属学科门类名称
    'SSYJXKMC': 'nominal',      # 所属一级学科名称
    'PYCCMC': 'ordinal',        # 培养层次名称
    'RXNF': 'nominal',          # 入学年份
    'XWLX': 'nominal',          # 学位类型
    'XSLX': 'nominal',          # 学生类型
    'XSLBMC': 'nominal',        # 学生类别名称
    'SZXYMC': 'nominal',        # 所在学院名称

    # 结局变量（1个）
    'MULTI_HIT': 'binary'       # 学生是否多次中招
}

# ==================== 有序分类变量映射 ====================
ORDINAL_MAPPINGS = {
    'PYCCMC': {'硕士': 0, '博士': 1},
    # 以下保留但不作为特征使用（因果推断或核心变量分析可能用到）
    'MAX_TYPE': {'0': 0,'1': 1, '2': 2},
    'RISK_LEVEL': {'低风险': 0, '中风险': 1, '较高风险': 2, '高风险': 3, '极高风险': 4}
}

# ==================== 二分类变量映射 ====================
BINARY_MAPPING = {
    'MULTI_HIT': {'N': 0, 'Y': 1}
}

# ==================== 模型定义 ====================
def get_models():
    """返回模型名称到初始模型实例的字典。"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, ExtraTreesClassifier, GradientBoostingClassifier
    from sklearn.svm import SVC
    from sklearn.neural_network import MLPClassifier
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier

    models = {
        "Logistic": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "DecisionTree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
        "SVM": SVC(probability=True, kernel='rbf', random_state=RANDOM_STATE),
        "NeuralNet": MLPClassifier(hidden_layer_sizes=(50,), max_iter=2000, random_state=RANDOM_STATE),
        "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=RANDOM_STATE),
        "LightGBM": LGBMClassifier(verbose=-1, random_state=RANDOM_STATE),
        "NaiveBayes": GaussianNB(),
        "KNN": KNeighborsClassifier(),
        "GBDT": GradientBoostingClassifier(random_state=RANDOM_STATE),
        "AdaBoost": AdaBoostClassifier(random_state=RANDOM_STATE),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=100, random_state=RANDOM_STATE),
    }
    return models

# ==================== 环境设置 ====================
def setup_environment():
    """设置CPU亲和性和线程环境变量。"""
    import multiprocessing
    os.environ["KMP_WARNINGS"] = "0"
    os.environ["OMP_DISPLAY_AFFINITY"] = "FALSE"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["XGBOOST_NUM_THREADS"] = "1"
    os.environ["LIGHTGBM_NUM_THREADS"] = "1"

    # 设置CPU亲和性（仅Linux有效）
    try:
        os.sched_setaffinity(0, list(range(MAX_CORES)))
        print(f"CPU affinity set to use {MAX_CORES} cores.")
    except AttributeError:
        pass

# ==================== Web部署配置 ====================
FLASK_HOST = "0.0.0.0"
FLASK_PORT = 5000
FLASK_DEBUG = False

# ==================== 因果推断DAG定义 ====================
def define_dag():
    """
    定义钓鱼邮件中招风险的因果有向无环图（DAG）。
    注意：HIT_YEARS 和 MAX_TYPE 不再作为预测特征，但在因果推断中可作为处理变量。
    返回：节点列表和边列表
    """
    nodes = [
        'MULTI_HIT',           # 结局变量：是否多次中招
        'SSXKMLMC',           # 学科门类
        'SSYJXKMC',           # 一级学科
        'PYCCMC',             # 培养层次
        'RXNF',               # 入学年份
        'XWLX',               # 学位类型
        'XSLX',               # 学生类型
        'XSLBMC',             # 学生类别
        'SZXYMC',             # 所在学院
        'HIT_YEARS',          # 导师中招年份数量（可作为处理变量）
        'MAX_TYPE',           # 导师中招行为等级（可作为处理变量）
        'RISK_LEVEL'          # 风险等级（可作为中介变量）
    ]

    edges = [
        # 学科背景 -> 风险认知
        ('SSXKMLMC', 'RISK_LEVEL'),
        ('SSYJXKMC', 'RISK_LEVEL'),

        # 学生属性 -> 风险行为
        ('PYCCMC', 'MULTI_HIT'),
        ('RXNF', 'MULTI_HIT'),
        ('XWLX', 'MULTI_HIT'),
        ('XSLX', 'MULTI_HIT'),
        ('XSLBMC', 'MULTI_HIT'),
        ('SZXYMC', 'MULTI_HIT'),

        # 导师影响 -> 学生行为（直接及通过风险等级）
        ('HIT_YEARS', 'MULTI_HIT'),
        ('MAX_TYPE', 'MULTI_HIT'),
        ('HIT_YEARS', 'RISK_LEVEL'),
        ('MAX_TYPE', 'RISK_LEVEL'),

        # 风险等级 -> 中招行为
        ('RISK_LEVEL', 'MULTI_HIT'),

        # 交叉影响
        ('SSXKMLMC', 'SSYJXKMC'),
        ('PYCCMC', 'XWLX'),
        ('XWLX', 'XSLBMC'),
    ]

    return nodes, edges