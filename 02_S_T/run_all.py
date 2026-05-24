#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
主控调度脚本：顺序运行所有子模块（扩展版 V2.0）
================================================================================
功能概述：
    本脚本是钓鱼邮件中招风险预测系统的核心调度器，负责按依赖顺序串行执行10个功能模块。
    支持以下特性：
        - 全流程自动化运行，从数据预处理到Web部署一键完成。
        - 断点续跑：自动检测每个模块的完成标志文件（.done），已完成模块可跳过。
        - 指定起始模块：通过 --start 参数可从任意模块开始运行，便于故障恢复。
        - 超时自动决策：在交互模式下，用户输入等待10秒后自动采用默认选项，适配后台运行。
        - 实时日志输出：子模块的标准输出和错误流实时打印，便于监控进度。
        - 运行时长统计：记录每个模块及总流程耗时。

模块列表（V2.0，共10个模块）：
    索引0: 模块01 - 数据预处理
    索引1: 模块02 - 超参数优化与模型训练
    索引2: 模块03 - 模型测试与全面评估
    索引3: 模块04 - 加权软投票集成模型构建
    索引4: 模块05 - SHAP模型可解释性分析
    索引5: 模块06 - 双机器学习因果推断与中介效应分析
    索引6: 模块07 - 阈值优化与决策点识别
    索引7: 模块08 - 核心变量深度分析（新增）
    索引8: 模块09 - 综合报告生成与结果归档
    索引9: 模块10 - 模型部署Web服务

用法：
    python run_all.py                 # 从模块1开始，已完成模块询问后自动跳过
    python run_all.py --start N       # 从第N个模块开始（N为索引，0对应模块01）
    nohup python run_all.py > run_all.log 2>&1 &   # 后台无阻塞运行

依赖模块：
    - config : 全局配置（输出目录、核心数、功能开关等）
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
    from config import (
        CSV_PATH, OUTPUT_BASE, MAX_CORES, FEATURES_TO_EXCLUDE, DO_CORRELATION_FILTER,
        DO_CORE_VARIABLES_ANALYSIS
    )
except ImportError:
    print("错误：无法导入config模块，请确保config.py文件存在且位于同一目录。")
    sys.exit(1)

# ==================== 日志配置 ====================
LOG_DIR = os.path.join(OUTPUT_BASE, "LOG")
os.makedirs(LOG_DIR, exist_ok=True)

log_filename = f"run_all_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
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


# ==================== 模块定义 ====================
# 注意：索引从0开始，与命令行参数 --start 对应
MODULES = [
    {
        "idx": 1,
        "name": "数据预处理",
        "script": "01_data_preprocessing.py",
        "done_file": os.path.join(LOG_DIR, "01_data_preprocessing.done")
    },
    {
        "idx": 2,
        "name": "超参数优化与模型训练",
        "script": "02_model_hyperopt.py",
        "done_file": os.path.join(LOG_DIR, "02_model_hyperopt.done")
    },
    {
        "idx": 3,
        "name": "模型测试与全面评估",
        "script": "03_model_evaluation.py",
        "done_file": os.path.join(LOG_DIR, "03_model_evaluation.done")
    },
    {
        "idx": 4,
        "name": "加权软投票集成模型构建",
        "script": "04_ensemble_model.py",
        "done_file": os.path.join(LOG_DIR, "04_ensemble_model.done")
    },
    {
        "idx": 5,
        "name": "SHAP模型可解释性分析",
        "script": "05_shap_analysis.py",
        "done_file": os.path.join(LOG_DIR, "05_shap_analysis.done")
    },
    {
        "idx": 6,
        "name": "双机器学习因果推断与中介效应分析",
        "script": "06_causal_inference.py",
        "done_file": os.path.join(LOG_DIR, "06_causal_inference.done")
    },
    {
        "idx": 7,
        "name": "阈值优化与决策点识别",
        "script": "07_threshold_optimization.py",
        "done_file": os.path.join(LOG_DIR, "07_threshold_optimization.done")
    },
    # 新增模块08：核心变量深度分析
    {
        "idx": 8,
        "name": "核心变量深度分析",
        "script": "08_core_variables_analysis.py",
        "done_file": os.path.join(LOG_DIR, "08_core_variables_analysis.done")
    },
    {
        "idx": 9,
        "name": "综合报告生成与结果归档",
        "script": "09_report_and_save.py",
        "done_file": os.path.join(LOG_DIR, "09_report_and_save.done")
    },
    {
        "idx": 10,
        "name": "模型部署Web服务",
        "script": "10_deployment.py",
        "done_file": os.path.join(LOG_DIR, "10_deployment.done")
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

    # 传递环境变量，确保子进程继承配置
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
        with open(module["done_file"], "w") as f:
            f.write(f"完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"耗时: {elapsed:.2f} 秒\n")
        return True
    else:
        logger.error(f"模块 {module['idx']} 运行失败，返回码: {returncode}")
        return False


def pre_run_check():
    """
    运行前配置检查，确保关键设置正确，避免数据泄漏或无效运行。
    """
    logger.info("=" * 70)
    logger.info("运行前配置检查")
    logger.info("=" * 70)
    logger.info(f"输出根目录: {OUTPUT_BASE}")
    logger.info(f"使用CPU核心数: {MAX_CORES}")
    logger.info(f"相关性过滤开关: {DO_CORRELATION_FILTER}")
    logger.info(f"已排除的泄漏特征: {FEATURES_TO_EXCLUDE}")
    logger.info(f"核心变量分析模块(08)启用状态: {DO_CORE_VARIABLES_ANALYSIS}")

    if not FEATURES_TO_EXCLUDE:
        logger.warning("警告：FEATURES_TO_EXCLUDE 为空，未排除任何特征。如果数据中存在与结局高度相关的特征（如RISK_LEVEL），可能导致模型过拟合。")
        if sys.stdin.isatty():
            answer = timed_input("是否继续运行？(y/n，10秒后自动继续): ", timeout=10, default='y')
            if answer != 'y':
                logger.info("用户选择终止运行。")
                sys.exit(0)
    else:
        logger.info(f"已配置排除特征: {FEATURES_TO_EXCLUDE}，可有效防止数据泄漏。")

    # 检查输入数据文件是否存在
    if not os.path.exists(CSV_PATH):
        logger.warning(f"输入数据文件不存在: {csv_path}，请确保数据文件放置在正确位置。")

    logger.info("=" * 70)


# ==================== 主函数 ====================
def main():
    parser = argparse.ArgumentParser(description="主控脚本：顺序运行所有子模块")
    parser.add_argument("--start", type=int, default=0,
                        help="从第N个模块开始运行（索引从0开始，例如 --start 7 从模块08开始）")
    args = parser.parse_args()

    start_idx = args.start
    if start_idx < 0 or start_idx >= len(MODULES):
        logger.error(f"无效的起始索引: {start_idx}，有效范围: 0-{len(MODULES)-1}")
        sys.exit(1)

    logger.info("=" * 70)
    logger.info("钓鱼邮件中招风险预测系统 - 全流程主控脚本 V2.0")
    logger.info(f"输出根目录: {OUTPUT_BASE}")
    logger.info(f"日志目录: {LOG_DIR}")
    logger.info(f"使用CPU核心数: {MAX_CORES} (config中设置)")
    logger.info(f"起始模块索引: {start_idx} (对应模块 {MODULES[start_idx]['idx']} - {MODULES[start_idx]['name']})")
    logger.info("=" * 70)

    # 运行前检查
    pre_run_check()

    overall_start = time.time()

    # 按顺序处理每个模块
    for i, module in enumerate(MODULES):
        if i < start_idx:
            logger.info(f"跳过模块 {module['idx']}: {module['name']} (起始索引 {start_idx} 之后开始)")
            continue

        # 检查是否已完成
        if os.path.exists(module["done_file"]):
            logger.info(f"模块 {module['idx']} 已完成，检测到标志文件: {module['done_file']}")
            answer = timed_input(f"模块 {module['idx']} ({module['name']}) 已完成，是否跳过？(y/n) 10秒后自动跳过: ",
                                 timeout=10, default='skip')
            if answer == 'y' or answer == 'skip':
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
                cont = timed_input("是否继续执行后续模块？(y/n，10秒后自动继续): ", timeout=10, default='y')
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
    logger.info("=" * 70)


if __name__ == "__main__":
    main()