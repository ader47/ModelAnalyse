#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import argparse
import glob
import logging
import re
import shutil
import subprocess
import threading
import traceback
import warnings
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pandas as pd
from tqdm import tqdm

warnings.filterwarnings('ignore', category=FutureWarning)

SINGLE_PROF_TIMEOUT = 1000  # 限时 120s
SINGLE_ACCUR_TIMEOUT = 300  # 限时 300s
PROF_BATCH_SIZE = 100  # run_batch_prof 最大批次
BATCH_PROF_TIMEOUT = 60 * PROF_BATCH_SIZE
RESULT_LOCK = threading.Lock()  # 多线程中读写result_df要加锁
SAVE_LOCK = threading.Lock()  # 写入锁


HEADER_OP_NAME = "Op Name"
HEADER_OP_TYPE = "Op Type"
HEADER_TASK_DURATION = "Task Duration(us)"
HEADER_BLOCK_DIM = "Block Dim"
HEADER_MIX_BLOCK_DIM = "Mix Block Dim"
HEADER_DEVICE_ID = "Device Id"
HEADER_CURRENT_FREQ = "Current Freq"
HEADER_RATED_FREQ = "Rated Freq"

MSPROF_OP_HEADERS = [
    HEADER_OP_NAME,
    HEADER_OP_TYPE,
    HEADER_TASK_DURATION,
    HEADER_BLOCK_DIM,
    HEADER_MIX_BLOCK_DIM,
    HEADER_DEVICE_ID,
    HEADER_CURRENT_FREQ,
    HEADER_RATED_FREQ,
]

HEADER_L0C_TO_GM_USAGE = "L0C_to_GM_bw_usage_rate(%)"
HEADER_GM_TO_L1_USAGE = "GM_to_L1_bw_usage_rate(%)"
HEADER_AIC_MEM_WRITE_BW = "aic_main_mem_write_bw(GB/s)"
HEADER_AIC_MEM_READ_BW = "aic_main_mem_read_bw(GB/s)"
HEADER_GM_TO_L1_DATA = "GM_to_L1_datas(KB)"
HEADER_L0C_TO_GM_DATA = "L0C_to_GM_datas(KB)"

MEMORY_HEADERS = [
    HEADER_L0C_TO_GM_USAGE,
    HEADER_GM_TO_L1_USAGE,
    HEADER_AIC_MEM_WRITE_BW,
    HEADER_AIC_MEM_READ_BW,
    HEADER_GM_TO_L1_DATA,
    HEADER_L0C_TO_GM_DATA,
]

HEADER_AIC_TIMES = "aic_time(us)"
HEADER_AIC_CUBE_TIME = "aic_cube_time(us)"
HEADER_AIC_CUBE_RATIO = "aic_cube_ratio"
HEADER_AIC_SCALAR_TIME = "aic_scalar_time(us)"
HEADER_AIC_SCALAR_RATIO = "aic_scalar_ratio"
HEADER_AIC_MTE1_TIME = "aic_mte1_time(us)"
HEADER_AIC_MTE1_RATIO = "aic_mte1_ratio"
HEADER_AIC_MTE2_TIME = "aic_mte2_time(us)"
HEADER_AIC_MTE2_RATIO = "aic_mte2_ratio"
HEADER_AIC_MTE3_TMIE = "aic_mte3_time(us)"
HEADER_AIC_MTE3_RATIO = "aic_mte3_ratio"
HEADER_AIC_FIXPIPE_TIME = "aic_fixpipe_time(us)"
HEADER_AIC_FIXPIPE_RATIO = "aic_fixpipe_ratio"
HEADER_AIV_TIME = "aiv_time(us)"
HEADER_AIV_VEC_TIME = "aiv_vec_time(us)"
HEADER_AIV_VEC_RATIO = "aiv_vec_ratio"
HEADER_AIV_SCALAR_TIME = "aiv_scalar_time(us)"
HEADER_AIV_SCALAR_RATIO = "aiv_scalar_ratio"
HEADER_AIV_MTE2_TIME = "aiv_mte2_time(us)"
HEADER_AIV_MTE2_RATIO = "aiv_mte2_ratio"
HEADER_AIV_MTE3_TIME = "aiv_mte3_time(us)"
HEADER_AIV_MTE3_RATIO = "aiv_mte3_ratio"

PIPE_UTILIZATION_HEADERS = [
    HEADER_AIC_TIMES,
    HEADER_AIC_CUBE_TIME,
    HEADER_AIC_CUBE_RATIO,
    HEADER_AIC_SCALAR_TIME,
    HEADER_AIC_SCALAR_RATIO,
    HEADER_AIC_MTE1_TIME,
    HEADER_AIC_MTE1_RATIO,
    HEADER_AIC_MTE2_TIME,
    HEADER_AIC_MTE2_RATIO,
    HEADER_AIC_MTE3_TMIE,
    HEADER_AIC_MTE3_RATIO,
    HEADER_AIC_FIXPIPE_TIME,
    HEADER_AIC_FIXPIPE_RATIO,
    HEADER_AIV_TIME,
    HEADER_AIV_VEC_TIME,
    HEADER_AIV_VEC_RATIO,
    HEADER_AIV_SCALAR_TIME,
    HEADER_AIV_SCALAR_RATIO,
    HEADER_AIV_MTE2_TIME,
    HEADER_AIV_MTE2_RATIO,
    HEADER_AIV_MTE3_TIME,
    HEADER_AIV_MTE3_RATIO
]

EXTRA_HEADERS = [
    "mTileInL1",
    "nTileInL1",
    "kTileInL1",
    "mTileInL0",
    "nTileInL0",
    "kTileInL0",
    "paddingTagA",
    "paddingTagB",
    "paddingTagC",
    "TilingKey",
]

ACCUR_CHECK_HEADERS = [
    "Status",
    "Error Num",
    "Max Absolute Error",
    "Gloden Value(Absolute)",
    "Result Value(Absolute)",
    "Max Relative Error",
    "Gloden Value(Relative)",
    "Result Value(Relative)",
]


def get_opinfo_path_list(odir: Path, prefix: str) -> list[str]:
    """
    prefix: OpBasicInfo / Memory / ...
    单个kernel {odir} / {prefix}.csv
    多个kernle {odir} / {kernel} / {num} / {prefix}_xxx.csv
    """
    if prefix == "Memory":
        path_list = glob.glob(f"{odir}/{prefix}.csv")
    else:
        path_list = glob.glob(f"{odir}/{prefix}*.csv")

    if len(path_list) == 1:
        return path_list
    path_list = glob.glob(f"{odir}/*/*/{prefix}*.csv")
    if len(path_list) != 0:
        return sorted(path_list)
    else:
        return []


def get_opinfo(path_list: list[str]) -> pd.DataFrame:
    df_list = []
    for path in path_list:
        df = pd.read_csv(path).filter(items=MSPROF_OP_HEADERS)
        df_list.append(df)
    return pd.concat(df_list, ignore_index=True)


def get_memory(path_list: list[str]) -> pd.DataFrame:
    df_list = []
    for path in path_list:
        df = pd.read_csv(path).filter(items=MEMORY_HEADERS)
        df_list.append(df)
    if not df_list:
        return pd.DataFrame()  # 返回空 DataFrame 而非报错
    return pd.concat(df_list, ignore_index=True)


def get_utilization(path_list: list[str]) -> pd.DataFrame:
    df_list = []
    for path in path_list:
        df = pd.read_csv(path).filter(items=PIPE_UTILIZATION_HEADERS)
        df_list.append(df)
    if not df_list:
        return pd.DataFrame()  # 返回空 DataFrame 而非报错
    return pd.concat(df_list, ignore_index=True)


def save_callback(task: Future) -> None:
    global result_path

    try:
        df = task.result()
        with SAVE_LOCK:
            shutil.copyfile(f"{result_path}", f"{result_path}.bak")
            df.to_csv(result_path, index=None)
    except Exception as e:
        logging.error(f"thread run failed {e}")
        logging.error(traceback.format_exc())

def kill_process_group(proc: subprocess.Popen, logger: logging.Logger) -> None:
    try:
        if hasattr(os, "killpg"):
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
        proc.wait()
    except ProcessLookupError:
        pass
    except Exception as e:
        logger.error(f"kill timeout process failed: {e}")

def run_single_prof(
    row_idx: int,
    exe_path: Path,
    app_arg_row: pd.Series,
    cards: list[int],
    output_dir: Path,
    replay_mode: str,
    pbar: tqdm,
) -> pd.DataFrame:
    global result_df

    logger = logging.getLogger("single_prof")

    current_thread = threading.current_thread()
    thread_name = current_thread.name  # thread_xxxxx_{id}
    thread_id = int(re.findall(r"(\d+)$", thread_name)[0])  # 0/1/...
    dev_id = cards[thread_id]
    app_args_str = " ".join(str(v) for v in app_arg_row.values) + f" {dev_id}"  # arg1 arg2 ... dev_id
    cmd = f"{exe_path} {app_args_str}"
    msprof_output_dir = (
        output_dir / "prof" / "_".join(app_arg_row.astype(str).tolist()) / datetime.now().strftime("%Y%m%d%H%M%S")
    )
    msprof_output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / f"thread{thread_id}.log"
    msprof_cmd = (
        f"msprof op --launch-count=5 --replay-mode={replay_mode} --output={msprof_output_dir} {cmd} >{log_path} 2>&1"
    )
    
    msprof_cmd_application_mode = (
        f"msprof op --launch-count=5 --replay-mode=application --output={msprof_output_dir} {cmd} >{log_path} 2>&1"
    )

    run_fail, fail_msg = False, ""
    try:
        ret = subprocess.run(msprof_cmd, shell=True, timeout=SINGLE_PROF_TIMEOUT)
        proc = subprocess.Popen(msprof_cmd, shell=True, start_new_session=True)
        returncode = proc.wait(timeout=SINGLE_PROF_TIMEOUT)
        
        # mem_error = "[ERROR] <CreateSnapshot> failed to create memory snapshot"
        # has_mem_error = False
        # with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
        #     content = f.read()
        #     if mem_error in content:
        #         has_mem_error = True
        
        # if has_mem_error:
        #     folder = Path(msprof_output_dir)
        #     [shutil.rmtree(f) if f.is_dir() else f.unlink() for f in folder.iterdir()]
        #     ret = subprocess.run(msprof_cmd_application_mode, shell=True, timeout=SINGLE_PROF_TIMEOUT)
                
        if returncode == 0:
            logger.info(f"run {row_idx}: {app_args_str} sucessfully")
        else:
            logger.error(f"run {row_idx}: {app_args_str} failed returncode={returncode}")
            run_fail, fail_msg = True, "RUN FAIL"
    except subprocess.TimeoutExpired:
        kill_process_group(proc, logger)
        logger.error(f"run {row_idx}: {app_args_str} timeout")
        run_fail, fail_msg = True, "TIMEOUT"

    if run_fail:
        pbar.update()
        with RESULT_LOCK:
            result_df.at[row_idx, HEADER_OP_NAME] = fail_msg
            result_df.at[row_idx, HEADER_TASK_DURATION] = -1
            return result_df.copy()

    with open(log_path, "r") as f:
        stdout = f.read()
    subprocess.Popen(f"cp {log_path} {msprof_output_dir}/run.log", shell=True)

    profiling_match = re.search("Profiling results saved in (.*)\n", stdout)
    if profiling_match is not None:
        profiling_path = profiling_match.group(1)
        opinfo_path_list = get_opinfo_path_list(profiling_path, "OpBasicInfo")  # maybe has more than 1 kernel
        opinfo_df = get_opinfo(opinfo_path_list)
        memory_path_list = get_opinfo_path_list(profiling_path, "Memory")
        utilization_path_list = get_opinfo_path_list(profiling_path, "PipeUtilization")
        memory_df = get_memory(memory_path_list)
        mean_memory_df = memory_df.mean().to_frame().T
        utilization_df = get_utilization(utilization_path_list)
        mean_utilization_df = utilization_df.mean().to_frame().T
    else:
        opinfo_df = pd.DataFrame(columns=MSPROF_OP_HEADERS)

    with RESULT_LOCK:
        if len(opinfo_df) == 0 or len(memory_df) == 0 or len(utilization_df) == 0 or opinfo_df[HEADER_OP_NAME].hasnans:
            result_df.at[row_idx, HEADER_OP_NAME] = "MISS"
            result_df.at[row_idx, HEADER_TASK_DURATION] = -1
        else:
            for header in MSPROF_OP_HEADERS:
                if header == HEADER_TASK_DURATION:
                    result_df.at[row_idx, HEADER_TASK_DURATION] = sum(opinfo_df[HEADER_TASK_DURATION])
                else:
                    result_df.at[row_idx, header] = "@".join(str(v) for v in opinfo_df[header])
            for header in MEMORY_HEADERS:
                result_df.at[row_idx, header] = str(mean_memory_df[header].iloc[0])
            for header in PIPE_UTILIZATION_HEADERS:
                result_df.at[row_idx, header] = str(mean_utilization_df[header].iloc[0])
        pbar.update()
        return result_df.copy()


def parse_accur_check_stdout(stdout: str) -> pd.DataFrame:
    field_patterns = {
        "Status": r"Status: (\w+)",
        "Error Num": r"Error Num:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
        "Max Absolute Error": r"Max Absolute Error:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
        "Gloden Value(Absolute)": r"Gloden Value\(Absolute\):\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
        "Result Value(Absolute)": r"Result Value\(Absolute\):\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
        "Max Relative Error": r"Max Relative Error:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
        "Gloden Value(Relative)": r"Gloden Value\(Relative\):\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
        "Result Value(Relative)": r"Result Value\(Relative\):\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
    }
    accur_df = pd.DataFrame(columns=[*field_patterns.keys()], dtype=str)
    for field, pattern in field_patterns.items():
        matched = re.search(pattern, stdout)
        if matched is not None:
            field_val = matched.group(1)
            accur_df.at[0, field] = str(field_val)
    return accur_df


def run_accur_check(
    row_idx: int,
    exe_path: Path,
    app_arg_row: pd.Series,
    cards: list[int],
    output_dir: Path,
    pbar: tqdm,
) -> pd.DataFrame:
    global result_df

    logger = logging.getLogger("accur_check")

    current_thread = threading.current_thread()
    thread_name = current_thread.name  # thread_xxxxx_{id}
    thread_id = int(re.findall(r"(\d+)$", thread_name)[0])  # 0/1/...
    dev_id = cards[thread_id]
    app_args_str = " ".join(str(v) for v in app_arg_row.values) + f" {dev_id}"  # arg1 arg2 ... dev_id
    log_path = output_dir / f"thread{thread_id}.log"
    summary_log_path = output_dir / f"summary.log"
    cmd = f"{exe_path} {app_args_str} >{log_path} 2>&1"
    if exe_path.suffix == ".py":
        cmd = f"python {exe_path} {app_args_str} >{log_path} 2>&1"

    run_fail, fail_msg = False, ""
    try:
        ret = subprocess.run(cmd, shell=True, timeout=SINGLE_ACCUR_TIMEOUT)
        if ret.returncode == 0:
            logger.info(f"run {row_idx}: {app_args_str} sucessfully")
        else:
            logger.error(f"run {row_idx}: {app_args_str} failed returncode={ret.returncode}")
            run_fail, fail_msg = True, "RUN FAIL"
    except subprocess.TimeoutExpired:
        logger.error(f"run {row_idx}: {app_args_str} timeout")
        run_fail, fail_msg = True, "TIMEOUT"

    if run_fail:
        pbar.update()
        with RESULT_LOCK:
            result_df.at[row_idx, "Status"] = fail_msg
            return result_df.copy()

    with open(log_path, "r") as f:
        stdout = f.read()
    with RESULT_LOCK:
        with open(summary_log_path, 'a') as dst:
            dst.write(str(row_idx) + "\n")
            dst.write(stdout)

    accur_df = parse_accur_check_stdout(stdout)

    with RESULT_LOCK:
        if len(accur_df) == 0:
            result_df.at[row_idx, "Status"] = "MISS"
        else:
            for header in ACCUR_CHECK_HEADERS:
                result_df.at[row_idx, header] = accur_df.at[0, header]
        pbar.update()
        return result_df.copy()


def parse_batch_prof_stdout(stdout: str, start_idx: int, end_idx: int) -> pd.DataFrame:
    field_patterns = {
        "mTileInL1": r"mTileInL1:\s+(\d+)",
        "nTileInL1": r"nTileInL1:\s+(\d+)",
        "kTileInL1": r"kTileInL1:\s+(\d+)",
        "mTileInL0": r"mTileInL0:\s+(\d+)",
        "nTileInL0": r"nTileInL0:\s+(\d+)",
        "kTileInL0": r"kTileInL0:\s+(\d+)",
        "paddingTagA": r"paddingTagA:\s+(\d)",
        "paddingTagB": r"paddingTagB:\s+(\d)",
        "paddingTagC": r"paddingTagC:\s+(\d)",
        "TilingKey": r"TilingKey:\s+(\d+)",
        "Kernel Function Name": r"Kernel Func Name:\s+(\w+)",
        "kernel": r"kernel: (\w+)",
    }
    desc_blocks = stdout.split("BATCH_TEST_MARKER")[1:]
    extra_desc_df = pd.DataFrame(
        columns=[*field_patterns.keys(), "kernel_idx"], index=range(start_idx, start_idx + len(desc_blocks))
    )

    kernels_cnt = {}
    # 第一遍遍历，找出fail的case
    for block_idx, desc_block in enumerate(desc_blocks):
        curr_idx = start_idx + block_idx
        if re.search(r"Start profiling on device", desc_block) is None:
            extra_desc_df.at[curr_idx, "kernel_idx"] = -1

    # 第二遍遍历，匹配第一个fail之前的case的信息
    for block_idx, desc_block in enumerate(desc_blocks):
        curr_idx = start_idx + block_idx

        # Start profiling on device 2, kernel: __kernel_name__
        # 如果没有匹配到这一行，那从这一个case开始都不知道kernel的序号了
        if re.search(r"Start profiling on device", desc_block) is None:
            extra_desc_df.at[curr_idx, "kernel_idx"] = -1
            logging.warning(f"parse desc_block {block_idx} no 'Start profiling on device'")
            return extra_desc_df

        for field, pattern in field_patterns.items():
            matched = re.search(pattern, desc_block)
            if matched is not None:
                field_val = matched.group(1)
                extra_desc_df.at[curr_idx, field] = field_val
                if field == "kernel":
                    kernel_name = field_val
                    if field_val not in kernels_cnt:
                        kernels_cnt[kernel_name] = 0
                    else:
                        kernels_cnt[kernel_name] += 1
                    extra_desc_df.at[curr_idx, "kernel_idx"] = kernels_cnt[kernel_name]
    return extra_desc_df



def run_batch_prof(
    exe_path: Path, csv_path: Path, start_idx: int, end_idx: int, cards: list[int], output_dir: Path, pbar: tqdm
) -> pd.DataFrame:
    global result_df
    logger = logging.getLogger("batch_prof")

    current_thread = threading.current_thread()
    thread_name = current_thread.name  # thread_xxxxx_{id}
    thread_id = int(re.findall(r"(\d+)$", thread_name)[0])  # 0/1/...
    dev_id = cards[thread_id]
    cmd = f"{exe_path} {csv_path} {start_idx} {end_idx} {dev_id}"
    msprof_output_dir = output_dir / "prof" / f"{start_idx}_{end_idx}-{datetime.now().strftime('%Y%m%d%H%M%S')}"
    msprof_output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / f"thread{thread_id}.log"
    logger.info(f"thread {thread_id} run [{start_idx}, {end_idx}]")
    msprof_cmd = f"msprof op --launch-count={PROF_BATCH_SIZE} --output={msprof_output_dir} {cmd} >{log_path} 2>&1"

    run_fail, fail_msg = False, ""
    try:
        ret = subprocess.run(msprof_cmd, shell=True, timeout=BATCH_PROF_TIMEOUT)
        if ret.returncode == 0:
            logger.info(f"run {cmd} sucessfully")
        else:
            logger.error(f"run {cmd} failed returncode={ret.returncode}")
            run_fail, fail_msg = True, "RUN FAIL"
    except subprocess.TimeoutExpired:
        logger.error(f"run {cmd} timeout")
        run_fail, fail_msg = True, "TIMEOUT"

    with open(log_path, "r") as f:
        stdout = f.read()
    subprocess.Popen(f"cp {log_path} {msprof_output_dir}/run.log", shell=True)

    if re.search("ERROR", stdout) or re.search("failed", stdout):
        logger.warning(f"thread {thread_id} profiling log has failed or ERROR in [{start_idx}, {end_idx}]")

    if fail_msg == "RUN FAIL":
        with RESULT_LOCK:
            for row_idx in range(start_idx, end_idx):
                result_df.at[row_idx, HEADER_OP_NAME] = fail_msg
                result_df.at[row_idx, HEADER_TASK_DURATION] = -1
            pbar.update(end_idx - start_idx)
            return result_df.copy()

    extra_desc_df = parse_batch_prof_stdout(stdout, start_idx, end_idx)

    with RESULT_LOCK:
        # 第一遍遍历更新fail的case，如果超时，日志里只有前n个case，那就只更新前n个里fail的
        for row_idx, row in extra_desc_df.iterrows():  # row_idx : range(start_idx, end_idx)
            if row["kernel_idx"] == -1:
                result_df.at[row_idx, HEADER_OP_NAME] = "MISS"
                result_df.at[row_idx, HEADER_TASK_DURATION] = -1
                pbar.update(1)

        # msprofop跑挂和超时 都不会有profiling path
        profiling_match = re.search("Profiling results saved in (.*)\n", stdout)
        if profiling_match is None:
            logger.error(f"thread {thread_id} [{start_idx}, {end_idx}] no profiling_path found in log")
            return result_df.copy()

        # 有profiling path的情况下更新第一个fail之前的case
        profiling_path = profiling_match.group(1)
        logger.info(f"thread {thread_id} [{start_idx}, {end_idx}] profiling_path {profiling_path}")

        for row_idx, row in extra_desc_df.iterrows():  # row_idx : range(start_idx, end_idx)
            if row["kernel_idx"] == -1:
                break

            if (end_idx - start_idx) == 1:
                kernel_path = Path(f"{profiling_path}")
            else:
                kernel_path = Path(f"{profiling_path}/{row['kernel']}/{row['kernel_idx']}")  # dir

            if not kernel_path.exists():
                result_df.at[row_idx, HEADER_OP_NAME] = "MISS"
                result_df.at[row_idx, HEADER_TASK_DURATION] = -1
                continue
            opinfo_path_list = get_opinfo_path_list(kernel_path, "OpBasicInfo")
            if len(opinfo_path_list) == 0:
                result_df.at[row_idx, HEADER_OP_NAME] = "MISS"
                result_df.at[row_idx, HEADER_TASK_DURATION] = -1
                continue
            opinfo_df = get_opinfo(opinfo_path_list)  # 单行df
            if len(opinfo_df) == 0 or opinfo_df[HEADER_OP_NAME].hasnans:
                result_df.at[row_idx, HEADER_OP_NAME] = "MISS"
                result_df.at[row_idx, HEADER_TASK_DURATION] = -1
                continue
            for header in MSPROF_OP_HEADERS:
                result_df.at[row_idx, header] = opinfo_df.at[0, header]
            for header in extra_desc_df.columns:
                if header in ["Kernel Function Name", "kernel", "kernel_idx"]:
                    continue
                result_df.at[row_idx, header] = extra_desc_df.at[row_idx, header]
            pbar.update(1)
        return result_df.copy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        "-m",
        type=str,
        required=True,
        default="single_prof",
        choices=["1", "single_prof", "2", "batch_prof", "3", "accur_check"],
        help="choose mode: [1]single_prof, [2]batch_prof, [3]accur_check",
    )
    parser.add_argument("--application", "-a", type=str, required=True, help="Executable file path")
    parser.add_argument(
        "--inputcsv",
        "-i",
        type=str,
        default="params.csv",
        required=True,
        help="Path to the test CSV, default params.csv",
    )
    parser.add_argument(
        "--cards",
        "-c",
        default=[0],
        type=lambda s: list(set([int(x) for x in s.split(",")])),
        help="Specify which devices are to be used, for example: --cards=0,1,2 default use card 0",
    )
    # The card number lists must be identical between the two runs.
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="./output_" + datetime.now().strftime("%Y%m%d%H%M%S"),
        help="output dir, auto reuse existing result data default, default ./output_{timestamp}",
    )
    parser.add_argument(
        "--replay-mode",
        type=str,
        default="kernel",
        choices=["application", "kernel"],
        help="Data collection replay Mode, select application/kernel, the default value is kernel",
    )
    args = parser.parse_args()
    # validate args
    application_path = Path(args.application).absolute()
    assert application_path.exists(), f"application path {application_path} not exists"
    output_dir = Path(args.output).absolute()
    output_dir.mkdir(parents=True, exist_ok=True)
    inputcsv_path = Path(args.inputcsv).absolute()
    assert inputcsv_path.exists(), f"inputcsv path {inputcsv_path} not exists"
    assert len(args.cards) > 0, "no cards specified"

    logging.basicConfig(
        filename=Path(args.output) / "perf_test.log",
        format="[%(asctime)s] [%(levelname)s]  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=logging.INFO,
    )
    logging.info(args)

    inputcsv_df = pd.read_csv(inputcsv_path, skip_blank_lines=True)

    result_path = output_dir / f"{inputcsv_path.stem}_result.csv"
    if args.mode in ["3", "accur_check"]:
        result_path = output_dir / f"{inputcsv_path.stem}_accur.csv"

    # 定义各模式下需要为 object 类型的列
    str_headers = []
    if args.mode in ["1", "single_prof"]:
        str_headers += [h for h in MSPROF_OP_HEADERS if h != HEADER_TASK_DURATION]
        str_headers += MEMORY_HEADERS
        str_headers += PIPE_UTILIZATION_HEADERS
    if args.mode in ["2", "batch_prof"]:
        str_headers += [h for h in MSPROF_OP_HEADERS if h != HEADER_TASK_DURATION]
    if args.mode in ["3", "accur_check"]:
        str_headers += ACCUR_CHECK_HEADERS

    if result_path.exists():
        result_df = pd.read_csv(result_path, na_values=["NaN", "NA"], skip_blank_lines=True)
        # 确保已有结果的字符串列也是 object dtype，避免后续写入字符串报错
        existing_str_cols = [h for h in str_headers if h in result_df.columns]
        result_df[existing_str_cols] = result_df[existing_str_cols].astype(object)
        logging.info(f"read existing {result_path}")
        assert len(inputcsv_df) == len(result_df), (
            f"len(result_df) {len(result_df)} != len(inputcsv_df) {len(inputcsv_df)}"
        )
    else:
        headers = inputcsv_df.columns.tolist()
        if args.mode in ["1", "single_prof"]:
            headers += MSPROF_OP_HEADERS
            headers += MEMORY_HEADERS
            headers += PIPE_UTILIZATION_HEADERS
        if args.mode in ["2", "batch_prof"]:
            headers += MSPROF_OP_HEADERS + EXTRA_HEADERS
        if args.mode in ["3", "accur_check"]:
            headers += ACCUR_CHECK_HEADERS
        result_df = pd.DataFrame(data=inputcsv_df, columns=headers)
        # 将非数值列转为 object dtype，避免向 float64 列写入字符串时报 LossySetitemError
        result_df[str_headers] = result_df[str_headers].astype(object)
        logging.info(f"no existing {result_path} found, creating a new result dataframe")
    if args.mode in ["1", "single_prof", "2", "batch_prof"]:
        result_df[HEADER_TASK_DURATION] = pd.to_numeric(result_df[HEADER_TASK_DURATION]).fillna(0)
        result_df.to_csv(result_path, index=None)
    if args.mode in ["3", "accur_check"]:
        result_df["Status"] = result_df["Status"].fillna("0")
        result_df.to_csv(result_path, index=None)

    total_num = len(result_df)
    if args.mode in ["1", "single_prof"]:
        if args.replay_mode == "application":
            SINGLE_PROF_TIMEOUT = 60 * 5
        # task_duration完成状态转成01字符串
        initial_finish_state = "".join((result_df[HEADER_TASK_DURATION] != 0).astype(int).astype(str).tolist())
        pbar = tqdm(initial=initial_finish_state.count("1"), total=total_num)
        with ThreadPoolExecutor(max_workers=len(args.cards), thread_name_prefix="Thread") as pool:
            for p in re.finditer("0", initial_finish_state):
                row_idx = p.start()
                pool.submit(
                    run_single_prof,
                    row_idx,
                    application_path,
                    inputcsv_df.loc[row_idx],
                    args.cards,
                    output_dir,
                    args.replay_mode,
                    pbar,
                ).add_done_callback(save_callback)
        result_df.to_csv(result_path, index=None)

    if args.mode in ["2", "batch_prof"]:
        while True:
            if (result_df[HEADER_TASK_DURATION] != 0).all():
                logging.info("batch_prof is complete")
                break
            # task_duration完成状态转成01字符串
            initial_finish_state = "".join((result_df[HEADER_TASK_DURATION] != 0).astype(int).astype(str).tolist())
            pbar = tqdm(initial=initial_finish_state.count("1"), total=total_num)
            index_pattern = "0{1,%s}" % PROF_BATCH_SIZE

            with ThreadPoolExecutor(max_workers=len(args.cards), thread_name_prefix="Thread") as pool:
                for p in re.finditer(index_pattern, initial_finish_state):
                    pool.submit(
                        run_batch_prof,
                        application_path,
                        inputcsv_path,
                        p.start(),
                        p.end(),
                        args.cards,
                        output_dir,
                        pbar,
                    ).add_done_callback(save_callback)
                    logging.info(f"submit zone [{p.start()}, {p.end()}] to run_batch_prof")
            result_df.to_csv(result_path, index=None)
            curr_finish_state = "".join((result_df[HEADER_TASK_DURATION] != 0).astype(int).astype(str).tolist())
            if curr_finish_state == initial_finish_state:
                logging.warning(f"after run all cases, no case update data, fallback to PROF_BATCH_SIZE=1")
                PROF_BATCH_SIZE = 1
    
    if args.mode in ["3", "accur_check"]:
        # status完成状态转成01字符串
        initial_finish_state = "".join((result_df["Status"] != "0").astype(int).astype(str).tolist())
        pbar = tqdm(initial=initial_finish_state.count("1"), total=total_num)
        with ThreadPoolExecutor(max_workers=len(args.cards), thread_name_prefix="Thread") as pool:
            for p in re.finditer("0", initial_finish_state):
                row_idx = p.start()
                pool.submit(
                    run_accur_check,
                    row_idx,
                    application_path,
                    inputcsv_df.loc[row_idx],
                    args.cards,
                    output_dir,
                    pbar,
                ).add_done_callback(save_callback)
        result_df.to_csv(result_path, index=None)
