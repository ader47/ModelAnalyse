import os
import subprocess
import shutil
import pandas as pd
import logging
from pathlib import Path
from datetime import datetime

# --- 配置中心 ---
CONFIG = {
    "search_path": Path('./log_ca'),
    "target_file": 'OpBasicInfo.csv',
    "result_csv": Path('result.csv'),
    "bak_dir": Path('./log_bak'),
    "base_app": "./test_template"
}

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def extract_and_append(search_path, target_file, output_file):
    """从生成的日志中提取耗时数据并追加到结果文件"""
    # 使用 glob 快速查找文件
    target_paths = list(search_path.rglob(target_file))
    
    if not target_paths:
        logging.warning(f"未找到文件: {target_file}")
        return

    try:
        df = pd.read_csv(target_paths[0])
        column_name = 'Task Duration(us)'
        
        if column_name in df.columns:
            extracted_data = df[[column_name]]
            file_exists = output_file.exists()
            
            extracted_data.to_csv(
                output_file, 
                mode='a', 
                index=False, 
                header=not file_exists, 
                encoding='utf-8-sig'
            )
            logging.info(f"成功追加 {len(extracted_data)} 条数据至 {output_file}")
        else:
            logging.error(f"列 '{column_name}' 不存在。")
    except Exception as e:
        logging.error(f"处理 CSV 时出错: {e}")

def run_msprof_task(params_str, folder_name):
    """封装底层的 subprocess 调用"""
    cmd = [
        'msprof', 'op',
        f'--application={CONFIG["base_app"]} {params_str}',
        f'--output={CONFIG["search_path"]}'
    ]
    
    logging.info(f"正在执行任务: {folder_name}")
    try:
        # 执行命令并捕获输出
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        
        # 1. 提取数据
        extract_and_append(CONFIG["search_path"], CONFIG["target_file"], CONFIG["result_csv"])
        
        # 2. 备份文件夹
        target_bak = CONFIG["bak_dir"] / folder_name
        if target_bak.exists():
            shutil.rmtree(target_bak) # 如果已存在则覆盖
            
        shutil.move(str(CONFIG["search_path"]), str(target_bak))
        logging.info(f"任务完成，日志已移至: {target_bak}")
        
    except subprocess.CalledProcessError as e:
        logging.error(f"命令执行失败: {e.stderr}")
    except Exception as e:
        logging.error(f"备份过程出错: {e}")

def batch_esl_processing(blockDim_array, lenburst_array, addr_offset_array, instra_num):
    for blockDim in blockDim_array:
        for lenburst in lenburst_array:
            for addr_offst in addr_offset_array:
                for instra in instra_num:
                    params = (
                        f"{blockDim} {instra} {addr_offst} 1 {lenburst} 0 0 0 0 0 0 "
                        f"1 {lenburst} 0 0 0 0 0 0 512 128 0 0 0 0 0 0 0 0 0 0 0 0 0 0 "
                        f"0 0 0 0 0 0 512 0 16 16 1 0 1 0 0 0 1 0 0 1"
                    )
                    
                    folder_name = f"BlockDim_{blockDim}_lenburst_{lenburst}_instra_{instra}_addr_{addr_offst}"
                    run_msprof_task(params, folder_name)

def batch_esl_processing_nd2nz(blockDim_array, nV_array, dV_array, loop1_stride_array, instra_num):
    """ND2NZ 模式下的批处理实验"""
    for blockDim in blockDim_array:
        for nValue in nV_array:
            for dValue in dV_array:
                for loop1 in loop1_stride_array:
                    for instra in instra_num:
                        # 格式化参数字符串，对应原逻辑中的位置
                        # 注意：原代码中 nd2nz 的 lenburst 位置多为 0
                        params = (
                            f"{blockDim} {instra} 0 1 0 0 0 0 0 0 0 1 "
                            f"0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 "
                            f"0 0 0 0 0 0 0 0 0 {loop1} 0 {nValue} {dValue} "
                            f"{nValue} 0 1 0 0 0 1 0 0 0"
                        )
                        
                        folder_name = f"ND2NZ_BDim_{blockDim}_nV_{nValue}_dV_{dValue}_srcD_{loop1}_instra_{instra}"
                        run_msprof_task(params, folder_name)

if __name__ == '__main__':
    # 确保备份根目录存在
    CONFIG["bak_dir"].mkdir(parents=True, exist_ok=True)

    # 实验参数
    blockDim_list = [1]
    lenburst_list = [8192]
    addr_offset_list = [0]
    instra_list = [1000]

    # ND2NZ指令参数
    nv_list = [64]
    dv_list = [256]
    loop1_src_stride_list = list(range(256, 66049, 256))


    # 执行
    batch_esl_processing(blockDim_list, lenburst_list, addr_offset_list, instra_list)

    # 执行ND2NZ任务
    #batch_esl_processing_nd2nz(bd_list, nv_list, dv_list, stride_list, instra_list)