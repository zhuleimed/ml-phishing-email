#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配置模块：钓鱼邮件中招风险预测系统（队列分析版，基于 V2.0 改编）
================================================================================
本配置文件将原有横截面研究升级为队列分析：
    - 结局变量 : IS_HIT_2026（学生2026年是否再次中招），替代原 MULTI_HIT
    - 排除变量 : 除了原有的泄漏特征 RISK_LEVEL，新增排除 MULTI_HIT （因其与
                 S_HIT_YEARS/S_MAX_TYPE 高度共线）
    - 保留所有背景特征、学生行为特征、导师行为特征共12个预测变量
    - 因果 DAG 已重建以反映“历史行为 → 未来中招”的路径

所有模块将自动适配新结局，其余逻辑与 V2.0 相同。
================================================================================
"""

import os
import numpy as np

# ==================== 路径配置 ====================
# 输入数据路径（请根据实际文件名修改）
CSV_PATH = r"./input/risk_data_2023_2025_2026.csv"       # 新数据集路径

# 输出根目录（所有中间结果和最终报告均保存在此）
OUTPUT_BASE = r"./output"

# ==================== 功能开关 ====================
DO_HYPEROPT = True                     # 是否进行超参数搜索（随机搜索，20次迭代）
SHAP_ENABLED = True                    # 是否进行SHAP可解释性分析
DO_CORRELATION_FILTER = False          # 是否进行相关性过滤（建议保持关闭，避免丢失重要特征）
DO_CAUSAL_INFERENCE = True             # 是否进行因果推断（含中介效应分析）
DO_THRESHOLD_OPTIMIZATION = True       # 是否进行阈值优化
SAVE_INTERMEDIATE_RESULTS = True       # 是否保存中间数据（如编码后的特征矩阵）

# ==================== 核心变量分析配置（模块08） ====================
DO_CORE_VARIABLES_ANALYSIS = True      # 是否启用核心变量深度分析模块

# 核心变量分析专属参数
CORE_VAR_CORRELATION_METHOD = 'spearman'   # 相关性计算方法，推荐 'spearman' 处理有序分类
CORE_VAR_HEATMAP_FIGSIZE = (12, 10)        # 热力图尺寸（因变量增多，适当放大）
CORE_VAR_COND_PROB_TOP_N = 5               # 条件概率分析时展示的Top N组合数
CORE_VAR_SANKEY_ENABLED = True             # 是否绘制桑基图（需安装 plotly）
CORE_VAR_MEDIATION_BOOTSTRAP = 500         # 中介效应分析的 Bootstrap 抽样次数

# 核心变量分析的输出子目录（相对于 OUTPUT_BASE）
CORE_VAR_OUTPUT_SUBDIR = "core_variables_analysis"

# ==================== 计算资源配置 ====================
MAX_CORES = 9                         # 限制使用的最大CPU核心数（适配36核服务器，留有余量）
N_JOBS = MAX_CORES                     # 超参数搜索使用的并行核数
PARALLEL_SHAP_WORKERS = 8              # SHAP分析并行进程数（内存充足时可设8，不足则降低至4）

# ==================== 随机种子 ====================
RANDOM_STATE = 2026                    # 固定随机种子，保证结果完全可重复

# ==================== 数据划分 ====================
TEST_SIZE = 0.3                        # 测试集占总样本的比例（30%测试，70%训练）

# ==================== 相关性过滤阈值 ====================
CORRELATION_THRESHOLD = 0.6            # 相关系数绝对值超过此值的特征视为冗余（若启用过滤）

# ==================== 阈值优化配置 ====================
THRESHOLD_GRID_STEP = 0.01             # 阈值网格搜索步长
SENSITIVITY_TARGET = 0.9               # 灵敏度目标值（筛查场景：要求灵敏度≥90%）
SPECIFICITY_TARGET = 0.9               # 特异度目标值（确诊场景：要求特异度≥90%）

# ==================== 需要排除的特征（防止数据泄漏与共线性） ====================
# RISK_LEVEL : 由学生和导师行为复合计算的风险标签，直接纳入预测会导致数据泄漏
# MULTI_HIT   : 历史多次中招标签，与 S_HIT_YEARS/S_MAX_TYPE 高度共线，队列研究中作为
#               历史信息建议剔除，保留更细粒度的数值特征。
FEATURES_TO_EXCLUDE = ['RISK_LEVEL', 'MULTI_HIT']

# ==================== 交互特征生成（新增功能） ====================
# 是否生成导师特征与学生特征的交互项（如 T_MAX_TYPE × S_MAX_TYPE）
GENERATE_INTERACTION_FEATURES = True
# 需要生成交互项的特征对列表，格式：(特征A, 特征B)，生成的交互项命名为 A_x_B
INTERACTION_PAIRS = [
    ('T_MAX_TYPE', 'S_MAX_TYPE'),          # 导师中招等级 × 学生中招等级
    ('T_HIT_YEARS', 'S_HIT_YEARS'),        # 导师中招年份数 × 学生中招年份数
]

# ==================== 变量类型定义（队列分析版） ====================
# 注意：剔除了 MULTI_HIT，结局改为 IS_HIT_2026
VAR_TYPES = {
    # ----- 学生背景特征（8个）-----
    'SSXKMLMC': 'nominal',      # 所属学科门类名称
    'SSYJXKMC': 'nominal',      # 所属一级学科名称
    'PYCCMC': 'ordinal',        # 培养层次名称
    'RXNF': 'nominal',          # 入学年份
    'XWLX': 'nominal',          # 学位类型
    'XSLX': 'nominal',          # 学生类型
    'XSLBMC': 'nominal',        # 学生类别名称
    'SZXYMC': 'nominal',        # 所在学院名称

    # ----- 学生自身中招行为特征（2个）-----
    'S_HIT_YEARS': 'numeric',   # 学生中招年份数量（1/2/3），连续数值型
    'S_MAX_TYPE': 'ordinal',    # 学生中招行为等级（1/2），有序分类

    # ----- 导师中招行为特征（2个）-----
    'T_HIT_YEARS': 'numeric',   # 导师中招年份数量（0/1/2/3），0表示导师未中招，连续数值型
    'T_MAX_TYPE': 'ordinal',    # 导师中招行为等级（0/1/2），0表示导师未中招，有序分类

    # ----- 新的结局变量（1个）-----
    'IS_HIT_2026': 'binary'     # 学生2026年是否再次中招（N/Y），队列结局
}

# ==================== 有序分类变量映射 ====================
ORDINAL_MAPPINGS = {
    # 培养层次
    'PYCCMC': {'硕士': 0, '博士': 1},

    # 学生中招行为等级
    'S_MAX_TYPE': {'1': 1, '2': 2},

    # 导师中招行为等级（修改，引入0值）
    'T_MAX_TYPE': {'0': 0, '1': 1, '2': 2},

    # 综合风险等级（仅用于核心变量分析，不参与预测模型）
    'RISK_LEVEL': {
        '低风险': 0,
        '中风险': 1,
        '较高风险': 2,
        '高风险': 3,
        '极高风险': 4
    }
}

# ==================== 二分类变量映射 ====================
# 注意：此处定义结局变量 IS_HIT_2026 的编码
BINARY_MAPPING = {
    'IS_HIT_2026': {'N': 0, 'Y': 1}
}

# ==================== 模型定义 ====================
def get_models():
    """
    返回模型名称到初始模型实例的字典。
    包含12种经典机器学习模型，涵盖线性、树模型、支持向量机、神经网络等。
    """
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
    """
    设置CPU亲和性和线程环境变量，优化多核服务器上的并行效率。
    注意：CPU亲和性设置仅在Linux系统上生效，Windows会跳过。
    """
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
FLASK_HOST = "0.0.0.0"          # 监听所有网络接口，允许外部访问
FLASK_PORT = 5000               # Web服务端口
FLASK_DEBUG = False             # 生产环境必须设为False

# ==================== 因果推断DAG定义（队列分析版） ====================
def define_dag():
    """
    定义钓鱼邮件中招风险的因果有向无环图（DAG），适配队列结局 IS_HIT_2026。

    新DAG引入学生自身中招行为（S_MAX_TYPE）作为中介变量，揭示“导师影响→学生行为→未来中招”的路径。
    MULTI_HIT 被移除，结局替换为 IS_HIT_2026。

    节点说明：
        - T_HIT_YEARS, T_MAX_TYPE : 导师中招行为（暴露变量/处理变量）
        - S_HIT_YEARS, S_MAX_TYPE : 学生自身中招行为（中介变量）
        - IS_HIT_2026 : 结局变量（2026年是否再次中招）
        - 学生背景协变量（SSXKMLMC, PYCCMC等）：同时影响所有节点
        - RISK_LEVEL : 综合风险等级（可作为验证用，不直接参与预测）

    返回：
        nodes : 节点列表
        edges : 有向边列表（箭头从原因指向结果）
    """
    nodes = [
        # 结局（新增）
        'IS_HIT_2026',

        # 学生背景（协变量）
        'SSXKMLMC', 'SSYJXKMC', 'PYCCMC', 'RXNF', 'XWLX', 'XSLX', 'XSLBMC', 'SZXYMC',

        # 导师行为（处理变量）
        'T_HIT_YEARS', 'T_MAX_TYPE',

        # 学生行为（中介变量）
        'S_HIT_YEARS', 'S_MAX_TYPE',

        # 综合风险（验证用）
        'RISK_LEVEL'
    ]

    edges = [
        # 1. 协变量 -> 所有节点（背景特征影响所有行为及结局）
        ('SSXKMLMC', 'S_MAX_TYPE'),
        ('SSXKMLMC', 'T_MAX_TYPE'),
        ('SSXKMLMC', 'IS_HIT_2026'),
        ('SSYJXKMC', 'S_MAX_TYPE'),
        ('SSYJXKMC', 'T_MAX_TYPE'),
        ('SSYJXKMC', 'IS_HIT_2026'),
        ('PYCCMC', 'S_MAX_TYPE'),
        ('PYCCMC', 'IS_HIT_2026'),
        ('RXNF', 'S_MAX_TYPE'),
        ('RXNF', 'IS_HIT_2026'),
        ('XWLX', 'S_MAX_TYPE'),
        ('XWLX', 'IS_HIT_2026'),
        ('XSLX', 'S_MAX_TYPE'),
        ('XSLX', 'IS_HIT_2026'),
        ('XSLBMC', 'S_MAX_TYPE'),
        ('XSLBMC', 'IS_HIT_2026'),
        ('SZXYMC', 'S_MAX_TYPE'),
        ('SZXYMC', 'IS_HIT_2026'),

        # 2. 导师行为 -> 学生行为（导师影响学生历史中招行为）
        ('T_HIT_YEARS', 'S_HIT_YEARS'),
        ('T_MAX_TYPE', 'S_MAX_TYPE'),

        # 3. 导师行为 -> 2026中招（直接影响）
        ('T_HIT_YEARS', 'IS_HIT_2026'),
        ('T_MAX_TYPE', 'IS_HIT_2026'),

        # 4. 学生历史行为 -> 2026中招（直接影响）
        ('S_HIT_YEARS', 'IS_HIT_2026'),
        ('S_MAX_TYPE', 'IS_HIT_2026'),

        # 5. 导师行为 -> 风险等级（影响综合风险）
        ('T_HIT_YEARS', 'RISK_LEVEL'),
        ('T_MAX_TYPE', 'RISK_LEVEL'),

        # 6. 学生行为 -> 风险等级
        ('S_HIT_YEARS', 'RISK_LEVEL'),
        ('S_MAX_TYPE', 'RISK_LEVEL'),

        # 7. 风险等级 -> 2026中招（复合指标与结局的关联）
        ('RISK_LEVEL', 'IS_HIT_2026'),

        # 8. 交叉关系（学科门类包含一级学科）
        ('SSXKMLMC', 'SSYJXKMC'),
        # 培养层次与学位类型相关
        ('PYCCMC', 'XWLX'),
    ]

    return nodes, edges

# ==================== 结束 ====================
if __name__ == "__main__":
    # 如果直接运行此脚本，打印当前配置摘要
    print("=" * 60)
    print("钓鱼邮件中招风险预测系统 - 配置文件（队列分析版）")
    print("=" * 60)
    print(f"数据路径: {CSV_PATH}")
    print(f"输出目录: {OUTPUT_BASE}")
    print(f"结局变量: IS_HIT_2026")
    print(f"排除的泄漏/共线特征: {FEATURES_TO_EXCLUDE}")
    print(f"特征变量数量: {len(VAR_TYPES)-1} (不含结局)")
    print(f"是否生成交互特征: {GENERATE_INTERACTION_FEATURES}")
    if GENERATE_INTERACTION_FEATURES:
        print(f"交互特征对: {INTERACTION_PAIRS}")
    print(f"随机种子: {RANDOM_STATE}")
    print(f"测试集比例: {TEST_SIZE}")
    print(f"CPU核心限制: {MAX_CORES}")
    print("=" * 60)