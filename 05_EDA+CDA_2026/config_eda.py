#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配置文件：研究生钓鱼邮件中招数据集 探索性与验证性数据分析 (EDA + CDA)
================================================================================
本配置文件定义了整个分析项目的全局参数，包括：
    1. 输入数据路径与输出根目录
    2. 所有变量的类型定义（数值型、二值型、有序分类、无序分类）
    3. 有序分类变量的类别顺序映射（用于绘图和统计分析）
    4. 随机种子、图表清晰度、并行计算设置
    5. 分类变量在图表中的最大显示类别数（避免图像过于拥挤）
    6. 各类统计检验的显著性水平（alpha值）

使用说明：
    - 请根据实际数据文件路径修改 CSV_PATH。
    - 如果服务器环境不支持某些字体，请调整 FONT_FAMILY 列表。
    - 在运行其他模块之前，确保本文件与 utils_eda.py 位于同一目录。

版本：V1.1（修复数据类型错误）
创建日期：2026-04-14
最后修改：2026-04-14（修正 MULTI_HIT 为 binary，增加类型安全处理）
================================================================================
"""

import os
import numpy as np

# ==================== 路径配置 ====================
# 原始数据文件路径（请根据实际情况修改）
CSV_PATH = r"./input/risk_data_2025_2026.csv"

# 所有分析结果的输出根目录（自动创建子目录）
OUTPUT_BASE = r"./output"

# ==================== 随机种子（保证结果可重复） ====================
RANDOM_STATE = 2026

# ==================== 计算资源配置 ====================
# 最大使用的CPU核心数（用于多进程任务，如相关性计算、降维等）
MAX_CORES = 9
# 降维算法（t-SNE/UMAP）的并行线程数
N_JOBS = MAX_CORES

# ==================== 绘图全局参数 ====================
# 图片保存清晰度（dots per inch）
FIGURE_DPI = 150

# 默认图形尺寸（宽, 高），单位英寸
DEFAULT_FIGSIZE = (10, 6)

# 热力图默认尺寸
HEATMAP_FIGSIZE = (12, 10)

# 图表中使用的颜色调色板（seaborn 风格）
COLOR_PALETTE = "husl"

# 中文字体设置（用于 matplotlib 图表中的中文标签）
# 服务器环境可能没有图形界面，请确保已安装以下字体之一
FONT_FAMILY = [
    'Noto Sans CJK SC',      # Linux 推荐字体
    'Noto Sans CJK TC',
    'SimHei',                # Windows 黑体
    'Microsoft YaHei',       # Windows 微软雅黑
    'DejaVu Sans',           # 默认回退字体
]

# ==================== 统计检验参数 ====================
# 显著性水平（alpha值），用于假设检验
SIGNIFICANCE_LEVEL = 0.05

# 是否在检验结果中显示 p 值的具体数值（否则显示为 "< 0.001"）
SHOW_EXACT_P_VALUE = True

# ==================== 分类变量可视化控制 ====================
# 当分类变量的类别数量超过此值时，将不在条形图中显示所有标签（避免重叠）
MAX_CATEGORIES_FOR_LABEL = 15

# 当分类变量类别超过此值时，在热力图中仅显示前 N 个最频繁的类别
MAX_CATEGORIES_IN_HEATMAP = 20

# ==================== 变量类型定义 ====================
# 根据数据集 14 个字段的详细描述，逐一指定变量类型。
# 类型说明：
#   'numeric' : 连续数值变量（用于直方图、箱线图、相关性分析）
#   'binary'  : 二值变量（N/Y 或 0/1），在分析中通常按分类处理，但可转换为 0/1 数值
#   'ordinal' : 有序分类变量（类别间存在自然的等级顺序）
#   'nominal' : 无序分类变量（类别间无顺序关系）

VAR_TYPES = {
    # ----- 学生背景特征（8个）-----
    'SSXKMLMC': 'nominal',      # 所属学科门类名称，如：工学、管理学等
    'SSYJXKMC': 'nominal',      # 所属一级学科名称，类别较多（约70种）
    'PYCCMC': 'ordinal',        # 培养层次名称，硕士 < 博士
    'RXNF': 'numeric',          # 入学年份，虽为年份但作为连续数值处理
    'XWLX': 'nominal',          # 学位类型，学术型 / 专业型
    'XSLX': 'nominal',          # 学生类型，全日制 / 非全日制
    'XSLBMC': 'nominal',        # 学生类别名称，类别较多（约15种）
    'SZXYMC': 'nominal',        # 所在学院名称，类别较多（约35个学院）

    # ----- 学生自身中招行为特征（2个）-----
    'S_HIT_YEARS': 'numeric',   # 学生中招年份数量，取值 1/2/3/4，连续数值型
    'S_MAX_TYPE': 'ordinal',    # 学生中招行为等级，1 < 2（数值越高越危险）

    # ----- 导师中招行为特征（2个）-----
    'T_HIT_YEARS': 'numeric',   # 导师中招年份数量，取值 0/1/2/3/4（0表示未中招），连续数值型
    'T_MAX_TYPE': 'ordinal',    # 导师中招行为等级，0 < 1 < 2（0表示未中招）

    # ----- 结局变量（1个）----- 修正：应为 binary 而非 numeric
    'MULTI_HIT': 'binary',      # 学生是否多次中招，N=否，Y=是

    # ----- 综合风险等级（1个）-----
    'RISK_LEVEL': 'ordinal'     # 综合风险等级，低 < 中 < 较高 < 高 < 极高
}

# ==================== 有序分类变量的映射（用于编码和绘图排序） ====================
# 映射字典中的值决定了绘图时的排列顺序（从小到大）。
# 注意：如果数据集中存在映射字典中未定义的类别，将在后续模块中被标记为缺失并报告。

ORDINAL_MAPPINGS = {
    # 培养层次：硕士=0，博士=1
    'PYCCMC': {
        '硕士': 0,
        '博士': 1
    },
    # 学生中招行为等级：1=1，2=2（直接使用原始数值，但此处提供映射确保一致性）
    'S_MAX_TYPE': {
        '1': 1,
        '2': 2
    },
    # 导师中招行为等级：0=0（未中招），1=1，2=2
    'T_MAX_TYPE': {
        '0': 0,
        '1': 1,
        '2': 2
    },
    # 综合风险等级：根据风险递增顺序
    'RISK_LEVEL': {
        '低风险': 0,
        '中风险': 1,
        '较高风险': 2,
        '高风险': 3,
        '极高风险': 4
    }
}

# ==================== 二分类变量的映射 ====================
# 用于将字符型二值变量转换为 0/1 数值，便于统计分析（如点双列相关）
BINARY_MAPPING = {
    'MULTI_HIT': {
        'N': 0,
        'Y': 1
    }
}

# ==================== 需要关注的变量组 ====================
# 定义在分析中需要重点关注的变量组，便于后续模块快速筛选

# 核心结局变量
TARGET_VARIABLE = 'MULTI_HIT'

# 综合风险变量（可作为替代结局或验证变量）
RISK_VARIABLE = 'RISK_LEVEL'

# 所有行为相关变量（学生 + 导师）
BEHAVIOR_VARIABLES = ['S_HIT_YEARS', 'S_MAX_TYPE', 'T_HIT_YEARS', 'T_MAX_TYPE']

# 学生背景变量
BACKGROUND_VARIABLES = ['SSXKMLMC', 'SSYJXKMC', 'PYCCMC', 'RXNF', 
                       'XWLX', 'XSLX', 'XSLBMC', 'SZXYMC']

# ==================== 缺失值与异常值处理配置 ====================
# 异常值检测方法：基于 IQR（四分位距）的倍数，通常取 1.5
IQR_MULTIPLIER = 1.5

# 是否在数据初探报告中列出所有可能的异常值
REPORT_OUTLIERS = True

# ==================== 降维与聚类配置 ====================
# t-SNE 的困惑度参数（通常在 5-50 之间，根据样本量调整）
TSNE_PERPLEXITY = 30

# t-SNE 的最大迭代次数
TSNE_MAX_ITER = 1000

# UMAP 的近邻数
UMAP_N_NEIGHBORS = 15

# UMAP 的最小距离
UMAP_MIN_DIST = 0.1

# 聚类分析的 K 值范围（KMeans 尝试的簇数量）
CLUSTER_K_RANGE = (2, 7)

# 是否启用 UMAP 降维（如果未安装 umap-learn，则自动跳过）
ENABLE_UMAP = True

# ==================== 环境设置（供其他模块调用） ====================
def setup_environment():
    """
    设置全局环境变量，限制线程数以避免服务器资源过度占用。
    注意：此函数应在所有计算密集型模块的开头调用。
    """
    # 限制 OpenBLAS / MKL 等底层库的线程数
    os.environ["OMP_NUM_THREADS"] = str(MAX_CORES)
    os.environ["MKL_NUM_THREADS"] = str(MAX_CORES)
    os.environ["OPENBLAS_NUM_THREADS"] = str(MAX_CORES)
    os.environ["NUMEXPR_NUM_THREADS"] = str(MAX_CORES)
    
    # 对于某些特定库
    os.environ["KMP_WARNINGS"] = "0"
    os.environ["OMP_DISPLAY_AFFINITY"] = "FALSE"

# ==================== 辅助函数：获取指定类型的变量列表 ====================
def get_variables_by_type(var_type):
    """
    根据变量类型返回变量名列表。
    
    参数：
        var_type : str, 可选 'numeric', 'binary', 'ordinal', 'nominal'
    
    返回：
        list : 符合该类型的变量名列表
    """
    if var_type not in ['numeric', 'binary', 'ordinal', 'nominal']:
        raise ValueError(f"无效的变量类型: {var_type}，请使用 'numeric', 'binary', 'ordinal', 'nominal'")
    return [col for col, vt in VAR_TYPES.items() if vt == var_type]

def get_numeric_variables():
    """
    返回所有纯数值型变量（不包括 binary）。
    注意：binary 变量需转换为 0/1 后才可以进行数值计算，但原始形式为分类。
    """
    return get_variables_by_type('numeric')

def get_categorical_variables():
    """返回所有分类变量（包括有序、无序、二值）"""
    return get_variables_by_type('ordinal') + get_variables_by_type('nominal') + get_variables_by_type('binary')

# ==================== 打印配置摘要（用于调试） ====================
if __name__ == "__main__":
    print("=" * 70)
    print("研究生钓鱼邮件中招数据集 EDA + CDA 项目配置文件")
    print("=" * 70)
    print(f"数据路径: {CSV_PATH}")
    print(f"输出目录: {OUTPUT_BASE}")
    print(f"随机种子: {RANDOM_STATE}")
    print(f"可用CPU核心数: {MAX_CORES}")
    print(f"图片DPI: {FIGURE_DPI}")
    print(f"显著性水平: {SIGNIFICANCE_LEVEL}")
    print("\n变量类型统计:")
    for vt in ['numeric', 'binary', 'ordinal', 'nominal']:
        cols = get_variables_by_type(vt)
        print(f"  - {vt}: {len(cols)} 个 -> {cols}")
    print("=" * 70)