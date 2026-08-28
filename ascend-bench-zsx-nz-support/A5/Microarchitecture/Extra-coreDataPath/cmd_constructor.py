import json
import sys
from typing import Dict, Any

class ArgsConfig:
    def __init__(self, config_file: str):
        self.config_file = config_file
        self.config = self.load_config()
    
    def load_config(self) -> Dict[str, Any]:
        """加载JSON配置文件"""
        try:
            with open(self.config_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"配置文件 {self.config_file} 未找到")
            sys.exit(1)
        except json.JSONDecodeError as e:
            print(f"JSON解析错误: {e}")
            sys.exit(1)
    
    def get_kernel_args(self) -> Dict[str, Any]:
        """获取完整的kernel参数"""
        return self.config.get("kernel_args", {})
    
    def get_common_args(self) -> Dict[str, Any]:
        """获取通用参数"""
        kernel_args = self.get_kernel_args()
        return {
            "blockDim": kernel_args.get("blockDim"),
            "intrinsicRepeatTimes": kernel_args.get("intrinsicRepeatTimes"),
            "addrOffst": kernel_args.get("addrOffst"),
        }
    
    def _get_section_args(self, section_name: str) -> Dict[str, Any]:
        """通用方法：获取指定section的参数"""
        return self.get_kernel_args().get(section_name, {})
    
    def get_gm_to_l1_args(self) -> Dict[str, Any]:
        """获取GmToL1参数"""
        return self._get_section_args("GmToL1")

    def get_gm_to_ub_args(self) -> Dict[str, Any]:
        """获取GmToUb参数"""
        return self._get_section_args("GmToUb")
    
    def get_l0c_to_gm_args(self) -> Dict[str, Any]:
        """获取L0CToGm参数"""
        return self._get_section_args("L0CToGm")
    
    def get_gm_to_l1_nd2nz_args(self) -> Dict[str, Any]:
        """获取GmToL1Nd2Nz参数"""
        return self._get_section_args("GmToL1Nd2Nz")
    
    def get_mte2_nz_para_args(self) -> Dict[str, Any]:
        """获取Mte2NzPara参数"""
        return self._get_section_args("Mte2NzPara")
    
    def get_loop3_para_args(self) -> Dict[str, Any]:
        """获取Loop3Para参数"""
        return self._get_section_args("Loop3Para")
    
    def get_all_parameters(self):
        """获取所有参数并格式化为字符串"""
        sections = [
            ("通用参数", self.get_common_args()),
            ("GmToL1参数", self.get_gm_to_l1_args()),
            ("GmToUb参数", self.get_gm_to_ub_args()),
            ("L0CToGm参数", self.get_l0c_to_gm_args()),
            ("GmToL1Nd2Nz参数", self.get_gm_to_l1_nd2nz_args()),
            ("Mte2NzPara", self.get_mte2_nz_para_args()),
            ("Loop3Para", self.get_loop3_para_args())

        ]
        
        print("=== Kernel参数配置 ===")
        params = []
        para_idx = 1
        
        for section_name, section_args in sections:
            print(f"\n--- {section_name} ---")
            for key, value in section_args.items():
                print(f"{para_idx} - {key}: {value}")
                params.append(value)
                para_idx += 1
        
        return " ".join(str(p) for p in params)

# 使用示例
if __name__ == "__main__":
    # 创建配置对象
    config = ArgsConfig("args_config.json")
    
    # 打印所有参数
    param_str = config.get_all_parameters()

    # 打印指令入参
    print()
    print(param_str)
    command = f'msprof op --application="./test_template {param_str}" --output=./log_ca'
    print()
    print(command)
    