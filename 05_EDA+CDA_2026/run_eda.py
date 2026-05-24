#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
主控调度脚本：顺序运行所有 EDA + CDA 分析模块（V2.0 更新版）
================================================================================
功能概述：
    本脚本是研究生钓鱼邮件中招数据集探索性与验证性数据分析项目的核心调度器，
    负责按依赖顺序串行执行以下7个功能模块：
        模块1: 数据初探与清洗 (01_data_inspection.py)
        模块2: 单变量探索性分析 (02_univariate_eda.py)
        模块3: 双变量与多变量探索性分析 (03_bivariate_eda.py)
        模块4: 降维与聚类分析 (04_dimension_reduction.py)
        模块5: 验证性数据分析/统计推断 (05_cda_inference.py)
        模块6: 高级关联分析与专项假设检验 (06_advanced_correlations.py)  [V2.0新增]
        模块7: 综合报告生成与结果归档 (07_report_generation.py)

    支持以下特性：
        - 全流程自动化运行，从数据检查到报告生成一键完成。
        - 断点续跑：自动检测每个模块的完成标志文件（.done），已完成模块可跳过。
        - 指定起始模块：通过 --start 参数可从任意模块开始运行，便于故障恢复。
        - 超时自动决策：在交互模式下，用户输入等待10秒后自动采用默认选项，适配后台运行。
        - 实时日志输出：子模块的标准输出和错误流实时打印，便于监控进度。
        - 运行时长统计：记录每个模块及总流程耗时。

用法：
    python run_eda.py                 # 从模块1开始，已完成模块询问后自动跳过
    python run_eda.py --start N       # 从第N个模块开始（N为索引，1对应模块1）
    nohup python -u run_eda.py > run_eda.log 2>&1 &   # 后台无阻塞运行

依赖模块：
    - config_eda : 全局配置（输出目录等）
    - 各分析模块 : 01_*.py 至 07_*.py
================================================================================
"""

import os
import sys
import time
import signal
import subprocess
import argparse
import logging
from datetime import datetime

# 导入配置
try:
    from config_eda import OUTPUT_BASE, MAX_CORES
except ImportError:
    print("错误：无法导入 config_eda 模块，请确保 config_eda.py 文件存在且位于同一目录。")
    sys.exit(1)

# ==================== 日志配置 ====================
LOG_DIR = os.path.join(OUTPUT_BASE, "LOG")
os.makedirs(LOG_DIR, exist_ok=True)

log_filename = f"run_eda_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
log_path = os.path.join(LOG_DIR, log_filename)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_path, encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


# ==================== 模块定义（V2.0 更新） ====================
# 模块索引从1开始，与命令行参数 --start 对应
MODULES = [
    {
        "idx": 1,
        "name": "数据初探与清洗",
        "script": "01_data_inspection.py",
        "done_file": os.path.join(LOG_DIR, "01_data_inspection.done")
    },
    {
        "idx": 2,
        "name": "单变量探索性分析",
        "script": "02_univariate_eda.py",
        "done_file": os.path.join(LOG_DIR, "02_univariate_eda.done")
    },
    {
        "idx": 3,
        "name": "双变量与多变量探索性分析",
        "script": "03_bivariate_eda.py",
        "done_file": os.path.join(LOG_DIR, "03_bivariate_eda.done")
    },
    {
        "idx": 4,
        "name": "降维与聚类分析",
        "script": "04_dimension_reduction.py",
        "done_file": os.path.join(LOG_DIR, "04_dimension_reduction.done")
    },
    {
        "idx": 5,
        "name": "验证性数据分析（统计推断）",
        "script": "05_cda_inference.py",
        "done_file": os.path.join(LOG_DIR, "05_cda_inference.done")
    },
    {
        "idx": 6,
        "name": "高级关联分析与专项假设检验",
        "script": "06_advanced_correlations.py",
        "done_file": os.path.join(LOG_DIR, "06_advanced_correlations.done")
    },
    {
        "idx": 7,
        "name": "综合报告生成与结果归档",
        "script": "07_report_generation.py",
        "done_file": os.path.join(LOG_DIR, "07_report_generation.done")
    }
]


# ==================== 辅助函数 ====================
def timed_input(prompt, timeout=10, default='skip'):
    """
    带超时的用户输入函数。在非交互环境（如后台运行）自动返回默认值。

    参数：
        prompt : str, 提示信息
        timeout : int, 超时秒数
        default : str, 超时或非交互时的默认返回值

    返回：
        str : 用户输入的字符串（小写），或默认值。
    """
    if not sys.stdin.isatty():
        # 非交互模式（如 nohup 后台运行），直接返回默认值
        logger.info(f"非交互模式，自动选择默认选项: {default}")
        return default

    def timeout_handler(signum, frame):
        raise TimeoutError

    original_handler = signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(timeout)
    try:
        answer = input(prompt).strip().lower()
        signal.alarm(0)
        return answer
    except TimeoutError:
        print(f"\n超时({timeout}秒)，自动选择: {default}")
        return default
    finally:
        signal.signal(signal.SIGALRM, original_handler)


def run_module(module):
    """
    运行单个模块，并实时输出子进程日志。

    参数：
        module : dict, 模块信息字典，包含 name, script, done_file 等

    返回：
        bool : True 表示成功，False 表示失败
    """
    script_path = module["script"]
    if not os.path.exists(script_path):
        logger.error(f"脚本文件不存在: {script_path}")
        return False

    logger.info(f"开始运行模块 {module['idx']}: {module['name']} ({script_path})")
    start_time = time.time()

    # 传递环境变量，确保子进程继承配置（如 CPU 核心数）
    env = os.environ.copy()
    env["MAX_CORES"] = str(MAX_CORES)

    try:
        # 使用 Popen 实时输出子进程日志
        process = subprocess.Popen(
            [sys.executable, script_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            bufsize=1,
            universal_newlines=True
        )
        # 逐行打印子进程输出
        for line in process.stdout:
            print(line, end='')
        process.wait()
        returncode = process.returncode
    except Exception as e:
        logger.error(f"运行模块 {module['idx']} 时发生异常: {e}")
        return False

    end_time = time.time()
    elapsed = end_time - start_time
    logger.info(f"模块 {module['idx']} 运行结束，耗时 {elapsed:.2f} 秒 ({elapsed/60:.2f} 分钟)")

    if returncode == 0:
        logger.info(f"模块 {module['idx']} 成功完成。")
        # 写入完成标志文件
        with open(module["done_file"], "w", encoding='utf-8') as f:
            f.write(f"完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"耗时: {elapsed:.2f} 秒\n")
        return True
    else:
        logger.error(f"模块 {module['idx']} 运行失败，返回码: {returncode}")
        return False


def pre_run_check():
    """
    运行前配置检查，确保关键设置正确，并显示当前配置。
    """
    logger.info("=" * 70)
    logger.info("运行前配置检查")
    logger.info("=" * 70)
    logger.info(f"输出根目录: {OUTPUT_BASE}")
    logger.info(f"日志目录: {LOG_DIR}")
    logger.info(f"使用 CPU 核心数: {MAX_CORES} (通过 config_eda 设置)")
    logger.info(f"Python 解释器: {sys.executable}")
    logger.info(f"当前工作目录: {os.getcwd()}")

    # 检查输入数据文件是否存在（由 config_eda.CSV_PATH 定义）
    try:
        from config_eda import CSV_PATH
        if not os.path.exists(CSV_PATH):
            logger.warning(f"输入数据文件不存在: {CSV_PATH}，请确保数据文件放置在正确位置。")
        else:
            logger.info(f"输入数据文件: {CSV_PATH} 存在。")
    except ImportError:
        logger.warning("无法导入 CSV_PATH，请检查 config_eda.py。")

    logger.info("=" * 70)


# ==================== 主函数 ====================
def main():
    parser = argparse.ArgumentParser(
        description="研究生钓鱼邮件中招数据集 EDA+CDA 主控脚本 V2.0 - 顺序运行所有分析模块"
    )
    parser.add_argument(
        "--start", type=int, default=1,
        help="从第N个模块开始运行（N为模块索引，1=模块1，2=模块2，...，默认从1开始）"
    )
    args = parser.parse_args()

    start_idx = args.start
    if start_idx < 1 or start_idx > len(MODULES):
        logger.error(f"无效的起始索引: {start_idx}，有效范围: 1-{len(MODULES)}")
        sys.exit(1)

    logger.info("=" * 70)
    logger.info("研究生钓鱼邮件中招数据集 - 探索性与验证性数据分析 (EDA+CDA) V2.0")
    logger.info("主控调度脚本")
    logger.info(f"输出根目录: {OUTPUT_BASE}")
    logger.info(f"日志目录: {LOG_DIR}")
    logger.info(f"起始模块索引: {start_idx} (对应模块 {start_idx} - {MODULES[start_idx-1]['name']})")
    logger.info("=" * 70)

    # 运行前检查
    pre_run_check()

    overall_start = time.time()

    # 按顺序处理每个模块
    for module in MODULES:
        if module["idx"] < start_idx:
            logger.info(f"跳过模块 {module['idx']}: {module['name']} (起始索引 {start_idx} 之后开始)")
            continue

        # 检查是否已完成
        if os.path.exists(module["done_file"]):
            logger.info(f"模块 {module['idx']} 已完成，检测到标志文件: {module['done_file']}")
            answer = timed_input(
                f"模块 {module['idx']} ({module['name']}) 已完成，是否跳过？(y/n/skip) 10秒后自动跳过: ",
                timeout=10, default='skip'
            )
            if answer in ('y', 'skip', ''):
                logger.info(f"跳过模块 {module['idx']}")
                continue
            else:
                logger.info(f"用户选择重新运行模块 {module['idx']}")

        # 运行模块
        success = run_module(module)
        if not success:
            logger.error(f"模块 {module['idx']} 运行失败，请检查日志。")
            if not sys.stdin.isatty():
                logger.info("非交互模式，自动继续执行后续模块...")
                continue
            else:
                cont = timed_input("是否继续执行后续模块？(y/n) 10秒后自动继续: ", timeout=10, default='y')
                if cont != 'y':
                    logger.info("用户选择终止运行。")
                    break
                else:
                    logger.info("继续执行后续模块...")
                    continue

    overall_end = time.time()
    overall_elapsed = overall_end - overall_start
    logger.info("=" * 70)
    logger.info(f"主控脚本执行完毕，总耗时 {overall_elapsed:.2f} 秒 ({overall_elapsed/60:.2f} 分钟)")
    logger.info(f"最终报告位置: {os.path.join(OUTPUT_BASE, '07_final_report', 'EDA_CDA_Comprehensive_Report.html')}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()