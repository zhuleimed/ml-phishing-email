#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配置模块：钓鱼邮件中招风险预测系统（扩展版 V2.0）
================================================================================
本配置文件基于扩展数据集（含学生-导师双视角中招行为）进行全面升级：
    - 新增学生自身中招变量：S_HIT_YEARS, S_MAX_TYPE
    - 导师特征更名为 T_HIT_YEARS, T_MAX_TYPE，并引入0值（导师未中招）
    - 更新变量类型定义和有序映射，明确0值编码
    - 重构因果DAG，引入学生行为作为中介变量
    - 新增交互特征生成开关和中介分析配置
    - 其他配置项与原版保持一致，保证模块兼容性

修改历史：
    - V1.0 (2026-04-09)：原版配置，8个学生背景特征，排除RISK_LEVEL
    - V2.0 (2026-04-14)：扩展版，特征增至12个（含学生行为与导师行为）
================================================================================
"""

import os
import numpy as np

# ==================== 路径配置 ====================
# 输入数据路径（请根据实际文件名修改）
CSV_PATH = r"./input/risk_data_20260413.csv"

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

# ==================== 需要排除的特征（防止数据泄漏） ====================
# 注意：RISK_LEVEL 是由学生和导师行为复合计算得到的风险标签，直接纳入预测会导致数据泄漏，
#       因此在预测模型构建（模块01-04、10）中被排除，但在模块08核心变量分析中会重新纳入。
FEATURES_TO_EXCLUDE = ['RISK_LEVEL']

# ==================== 交互特征生成（新增功能） ====================
# 是否生成导师特征与学生特征的交互项（如 T_MAX_TYPE × S_MAX_TYPE）
GENERATE_INTERACTION_FEATURES = True
# 需要生成交互项的特征对列表，格式：(特征A, 特征B)，生成的交互项命名为 A_x_B
INTERACTION_PAIRS = [
    ('T_MAX_TYPE', 'S_MAX_TYPE'),          # 导师中招等级 × 学生中招等级
    ('T_HIT_YEARS', 'S_HIT_YEARS'),        # 导师中招年份数 × 学生中招年份数
]

# ==================== 变量类型定义（V2.0 扩展版） ====================
# 注意：新增了 S_HIT_YEARS, S_MAX_TYPE, T_HIT_YEARS, T_MAX_TYPE
#      导师特征中的0值表示“未中招”，是有意义的数值，不是缺失值。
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

    # ----- 学生自身中招行为特征（新增，2个）-----
    'S_HIT_YEARS': 'numeric',   # 学生中招年份数量（1/2/3），连续数值型
    'S_MAX_TYPE': 'ordinal',    # 学生中招行为等级（1/2），有序分类

    # ----- 导师中招行为特征（重命名，2个）-----
    'T_HIT_YEARS': 'numeric',   # 导师中招年份数量（0/1/2/3），0表示导师未中招，连续数值型
    'T_MAX_TYPE': 'ordinal',    # 导师中招行为等级（0/1/2），0表示导师未中招，有序分类

    # ----- 结局变量（1个）-----
    'MULTI_HIT': 'binary'       # 学生是否多次中招（N/Y）
}

# ==================== 有序分类变量映射（V2.0 扩展版） ====================
# 注意：务必保证映射值与变量取值严格对应，0值在这里被明确编码。
ORDINAL_MAPPINGS = {
    # 培养层次
    'PYCCMC': {'硕士': 0, '博士': 1},

    # 学生中招行为等级（新增）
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
BINARY_MAPPING = {
    'MULTI_HIT': {'N': 0, 'Y': 1}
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

# ==================== 因果推断DAG定义（V2.0 重构版） ====================
def define_dag():
    """
    定义钓鱼邮件中招风险的因果有向无环图（DAG）。
    新DAG引入学生自身中招行为（S_MAX_TYPE）作为中介变量，揭示“导师影响→学生行为→多次中招”的潜在路径。

    节点说明：
        - T_HIT_YEARS, T_MAX_TYPE : 导师中招行为（暴露变量/处理变量）
        - S_HIT_YEARS, S_MAX_TYPE : 学生自身中招行为（中介变量）
        - MULTI_HIT : 结局变量（学生是否多次中招）
        - 学生背景协变量（SSXKMLMC, PYCCMC等）：同时影响所有节点
        - RISK_LEVEL : 综合风险等级（可作为替代结局或中介，此处作为独立节点）

    返回：
        nodes : 节点列表
        edges : 有向边列表（箭头从原因指向结果）
    """
    nodes = [
        # 结局
        'MULTI_HIT',

        # 学生背景（协变量）
        'SSXKMLMC', 'SSYJXKMC', 'PYCCMC', 'RXNF', 'XWLX', 'XSLX', 'XSLBMC', 'SZXYMC',

        # 导师行为（处理变量）
        'T_HIT_YEARS', 'T_MAX_TYPE',

        # 学生行为（中介变量）
        'S_HIT_YEARS', 'S_MAX_TYPE',

        # 综合风险（替代结局/验证用）
        'RISK_LEVEL'
    ]

    edges = [
        # 1. 协变量 -> 所有节点（背景特征影响所有行为）
        ('SSXKMLMC', 'S_MAX_TYPE'),
        ('SSXKMLMC', 'T_MAX_TYPE'),
        ('SSXKMLMC', 'MULTI_HIT'),
        ('SSYJXKMC', 'S_MAX_TYPE'),
        ('SSYJXKMC', 'T_MAX_TYPE'),
        ('SSYJXKMC', 'MULTI_HIT'),
        ('PYCCMC', 'S_MAX_TYPE'),
        ('PYCCMC', 'MULTI_HIT'),
        ('RXNF', 'S_MAX_TYPE'),
        ('RXNF', 'MULTI_HIT'),
        ('XWLX', 'S_MAX_TYPE'),
        ('XWLX', 'MULTI_HIT'),
        ('XSLX', 'S_MAX_TYPE'),
        ('XSLX', 'MULTI_HIT'),
        ('XSLBMC', 'S_MAX_TYPE'),
        ('XSLBMC', 'MULTI_HIT'),
        ('SZXYMC', 'S_MAX_TYPE'),
        ('SZXYMC', 'MULTI_HIT'),

        # 2. 导师行为 -> 学生行为（导师影响学生初次中招行为）
        ('T_HIT_YEARS', 'S_HIT_YEARS'),
        ('T_MAX_TYPE', 'S_MAX_TYPE'),

        # 3. 导师行为 -> 多次中招（直接影响）
        ('T_HIT_YEARS', 'MULTI_HIT'),
        ('T_MAX_TYPE', 'MULTI_HIT'),

        # 4. 学生行为 -> 多次中招（直接影响）
        ('S_HIT_YEARS', 'MULTI_HIT'),
        ('S_MAX_TYPE', 'MULTI_HIT'),

        # 5. 导师行为 -> 风险等级（影响综合风险）
        ('T_HIT_YEARS', 'RISK_LEVEL'),
        ('T_MAX_TYPE', 'RISK_LEVEL'),

        # 6. 学生行为 -> 风险等级
        ('S_HIT_YEARS', 'RISK_LEVEL'),
        ('S_MAX_TYPE', 'RISK_LEVEL'),

        # 7. 风险等级 -> 多次中招（复合指标与结局的关联）
        ('RISK_LEVEL', 'MULTI_HIT'),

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
    print("钓鱼邮件中招风险预测系统 - 配置文件 V2.0")
    print("=" * 60)
    print(f"数据路径: {CSV_PATH}")
    print(f"输出目录: {OUTPUT_BASE}")
    print(f"特征变量数量: {len(VAR_TYPES)-1} (不含结局)")
    print(f"结局变量: MULTI_HIT")
    print(f"排除的泄漏特征: {FEATURES_TO_EXCLUDE}")
    print(f"是否生成交互特征: {GENERATE_INTERACTION_FEATURES}")
    if GENERATE_INTERACTION_FEATURES:
        print(f"交互特征对: {INTERACTION_PAIRS}")
    print(f"随机种子: {RANDOM_STATE}")
    print(f"测试集比例: {TEST_SIZE}")
    print(f"CPU核心限制: {MAX_CORES}")
    print("=" * 60)