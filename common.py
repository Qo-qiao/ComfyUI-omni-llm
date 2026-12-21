# -*- coding: utf-8 -*-
"""
ComfyUI-omni-llm 公共组件

Author: 亲卿于情 (@Qo-qiao)
GitHub: https://github.com/Qo-qiao
License: See LICENSE file for details
"""
import os
import io
import gc
import json
import base64
import random
import struct
import re
import torch
import inspect
import numpy as np
import psutil
import platform
import sys
import functools
import contextlib
import subprocess
import threading
from typing import Dict, List, Optional, Union
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

LLAMA_CPP_PYTHON_RELEASES_URL = "https://github.com/JamePeng/llama-cpp-python/releases"
MIN_LLAMA_CPP_VERSION = "0.4.3"
# 自动安装与升级提示使用的推荐版本（不强制老版本用户升级，仅影响新环境自动安装）
RECOMMENDED_LLAMA_CPP_VERSION = "0.4.11"
MIN_LLAMA_CPP_MTMD_AUDIO_VERSION = "0.4.0"
# Qwen4（含 PLE 分片/原生视频）需要 0.4.10+；低于该版本时仅提示，不阻断其他模型
MIN_LLAMA_CPP_QWEN4_VERSION = "0.4.10"
# Qwen4 MTP：0.4.11 修复 NextN/输出嵌入维度不一致时的隐藏态分配与缓冲区越界，低版本禁用 MTP
MIN_LLAMA_CPP_QWEN4_MTP_VERSION = "0.4.11"

LLAMA_CPP_WHEEL_CONFIG = {
    "Windows": {
        "date_suffix": "20261219",
        "variant": "cu128",
        "filename_pattern": "llama_cpp_python-{version}+{variant}-{py_tag}-{py_tag}-win_amd64.whl",
        "url_pattern": "https://github.com/JamePeng/llama-cpp-python/releases/download/v{version}-{variant}-win-{date_suffix}/{filename}"
    },
    "Linux": {
        "date_suffix": "20261219",
        "variant": "cu128",
        "filename_pattern": "llama_cpp_python-{version}+{variant}-{py_tag}-{py_tag}-linux_x86_64.whl",
        "url_pattern": "https://github.com/JamePeng/llama-cpp-python/releases/download/v{version}-{variant}-linux-{date_suffix}/{filename}"
    },
    "Darwin": {
        "date_suffix": "20261219",
        "variant": "Metal",
        "filename_pattern": "llama_cpp_python-{version}-{py_tag}-{py_tag}-macosx_11_0_arm64.whl",
        "url_pattern": "https://github.com/JamePeng/llama-cpp-python/releases/download/v{version}-{variant}-macos-{date_suffix}/{filename}"
    }
}

class LlamaCppDependencyError(Exception):
    """llama-cpp-python 依赖错误异常"""
    pass

class ComfyUINotFoundError(Exception):
    """ComfyUI环境未找到异常"""
    pass

def _get_platform_wheel_url():
    """根据当前环境获取最合适的预编译wheel URL"""
    py_version = sys.version_info
    py_tag = f"cp{py_version.major}{py_version.minor}"
    
    system = platform.system()
    arch = platform.machine()
    
    # 根据平台选择合适的wheel（与 requirements.txt 保持一致）
    config = LLAMA_CPP_WHEEL_CONFIG.get(system)
    if config:
        filename = config["filename_pattern"].format(
            version=RECOMMENDED_LLAMA_CPP_VERSION,
            variant=config["variant"],
            py_tag=py_tag
        )
        base_url = config["url_pattern"].format(
            version=RECOMMENDED_LLAMA_CPP_VERSION,
            variant=config["variant"],
            date_suffix=config["date_suffix"],
            filename=filename
        )
    else:
        base_url = None
    
    return base_url, system, py_tag

def _check_llama_cpp_version(min_version=MIN_LLAMA_CPP_VERSION):
    """检查llama-cpp-python版本是否满足最低要求"""
    try:
        import llama_cpp
        from packaging import version
        
        current_version = getattr(llama_cpp, '__version__', '0.0.0')
        
        if version.parse(current_version) >= version.parse(min_version):
            return True, current_version
        else:
            print(f"【警告】llama-cpp-python版本 {current_version} 低于要求的 {min_version}")
            print(f"【警告】部分功能（如MoE/MTP/Qwen2.5-VL）可能不可用")
            return False, current_version
    except ImportError:
        return False, None
    except Exception as e:
        print(f"【错误】版本检查失败: {e}")
        return False, None

def _validate_requirements_sync():
    """验证common.py中的wheel配置与requirements.txt是否同步"""
    import re
    
    requirements_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "requirements.txt")
    if not os.path.exists(requirements_path):
        return
    
    try:
        with open(requirements_path, "r", encoding="utf-8") as f:
            content = f.read()
        
        version_pattern = r"v(\d+\.\d+\.\d+)-"
        date_pattern = r"-(\d{8})/"
        
        matches = re.findall(r"llama-cpp-python.*https://.*releases/download/v(\d+\.\d+\.\d+)-(\w+)-(\w+)-(\d{8})/", content)
        
        if matches:
            req_version = matches[0][0]
            if req_version != MIN_LLAMA_CPP_VERSION:
                print(f"【警告】requirements.txt中的版本({req_version})与common.py中的版本({MIN_LLAMA_CPP_VERSION})不一致")
            
            for match in matches:
                version, variant, platform, date = match
                config = LLAMA_CPP_WHEEL_CONFIG.get(platform.capitalize())
                if config:
                    if config["date_suffix"] != date:
                        print(f"【警告】{platform}平台的日期后缀不一致: requirements.txt({date}) vs common.py({config['date_suffix']})")
                    if config["variant"] != variant:
                        print(f"【警告】{platform}平台的变体不一致: requirements.txt({variant}) vs common.py({config['variant']})")
    
    except Exception as e:
        print(f"【错误】验证requirements.txt同步失败: {e}")

def _check_build_tools():
    """检查系统是否具备C/C++构建工具链"""
    system = platform.system()
    
    if system == "Windows":
        for tool in ["nmake", "cl"]:
            try:
                result = subprocess.run(
                    [tool, "/?"],
                    capture_output=True,
                    text=True,
                    timeout=5
                )
                if result.returncode == 0 or result.returncode == 1:
                    continue
                else:
                    return False
            except (FileNotFoundError, subprocess.TimeoutExpired):
                return False
        return True
        
    elif system == "Linux":
        for tool in ["gcc", "g++", "cmake"]:
            try:
                result = subprocess.run(
                    [tool, "--version"],
                    capture_output=True,
                    text=True,
                    timeout=5
                )
                if result.returncode != 0:
                    return False
            except (FileNotFoundError, subprocess.TimeoutExpired):
                return False
        return True
        
    elif system == "Darwin":
        try:
            result = subprocess.run(
                ["xcode-select", "--print-path"],
                capture_output=True,
                text=True,
                timeout=5
            )
            if result.returncode == 0:
                return True
            else:
                return False
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return False
            
    else:
        return False

def _check_and_install_llama_cpp_python():
    """检查并尝试安装llama-cpp-python，如果已安装则检查版本"""
    _validate_requirements_sync()
    
    try:
        import llama_cpp
        current_version = getattr(llama_cpp, '__version__', '未知版本')
        
        is_version_ok, _ = _check_llama_cpp_version()
        
        print(f"【依赖检查】llama-cpp-python 已安装，版本: {current_version}")
        if not is_version_ok:
            print(f"【升级提示】建议升级到 {RECOMMENDED_LLAMA_CPP_VERSION}+ 以获得完整功能支持")
        print(f"【升级地址】{LLAMA_CPP_PYTHON_RELEASES_URL}")
        return True
    except ImportError:
        print(f"【错误】缺少 llama-cpp-python 依赖")
        print(f"【下载地址】{LLAMA_CPP_PYTHON_RELEASES_URL}")
        
        wheel_url, system, py_tag = _get_platform_wheel_url()
        
        if wheel_url:
            print(f"【自动安装】检测到环境: {system} Python {py_tag}")
            print(f"【自动安装】正在尝试安装预编译版本...")
            
            try:
                result = subprocess.run(
                    [sys.executable, "-m", "pip", "install", wheel_url, "--quiet"],
                    capture_output=True,
                    text=True,
                    timeout=600
                )
                
                if result.returncode == 0:
                    print(f"【自动安装】llama-cpp-python 预编译版本安装成功！")
                    try:
                        import llama_cpp
                        installed_version = getattr(llama_cpp, '__version__', '未知')
                        print(f"【自动安装】当前版本: {installed_version}")
                        
                        is_version_ok, _ = _check_llama_cpp_version()
                        if not is_version_ok:
                            print(f"【功能提示】如需使用MoE/MTP等新功能，建议升级到最新版本")
                    except:
                        pass
                    print(f"【升级地址】{LLAMA_CPP_PYTHON_RELEASES_URL}")
                    return True
                else:
                    print(f"【自动安装】预编译版本安装失败，尝试通用版本...")
            except subprocess.TimeoutExpired:
                print(f"【自动安装】预编译版本安装超时，尝试通用版本...")
            except Exception as e:
                print(f"【自动安装】预编译版本安装出错: {e}，尝试通用版本...")
        
        # Fallback: 安装通用版本（需要C/C++构建工具链）
        print(f"【自动安装】正在尝试安装通用版本...")
        
        if not _check_build_tools():
            print(f"【自动安装】检测到系统缺少C/C++构建工具链")
            print(f"【手动安装】请从 {LLAMA_CPP_PYTHON_RELEASES_URL} 手动下载适合您环境的wheel")
            print(f"【手动安装】或先安装构建工具:")
            print(f"【手动安装】  Windows: 安装 Visual Studio Build Tools (包含MSVC、NMake)")
            print(f"【手动安装】  Linux: sudo apt-get install build-essential cmake")
            print(f"【手动安装】  macOS: xcode-select --install")
            return False
            
        try:
            result = subprocess.run(
                [sys.executable, "-m", "pip", "install", f"llama-cpp-python>={MIN_LLAMA_CPP_VERSION}", "--quiet"],
                capture_output=True,
                text=True,
                timeout=600
            )
            
            if result.returncode == 0:
                print(f"【自动安装】llama-cpp-python 通用版本安装成功！")
                try:
                    import llama_cpp
                    installed_version = getattr(llama_cpp, '__version__', '未知')
                    print(f"【自动安装】当前版本: {installed_version}")
                    
                    is_version_ok, _ = _check_llama_cpp_version()
                    if not is_version_ok:
                        print(f"【功能提示】如需使用MoE/MTP等新功能，建议手动升级到带CUDA的版本")
                except:
                    pass
                print(f"【升级地址】{LLAMA_CPP_PYTHON_RELEASES_URL}")
                return True
            else:
                print(f"【自动安装】通用版本安装失败: {result.stderr}")
                print(f"【手动安装】请从 {LLAMA_CPP_PYTHON_RELEASES_URL} 手动下载适合您环境的wheel")
                print(f"【手动安装】或运行: pip install llama-cpp-python>={MIN_LLAMA_CPP_VERSION}")
                return False
        except subprocess.TimeoutExpired:
            print(f"【自动安装】安装超时")
            print(f"【手动安装】请从 {LLAMA_CPP_PYTHON_RELEASES_URL} 手动下载适合您环境的wheel")
            return False
        except Exception as e:
            print(f"【自动安装】安装过程出错: {e}")
            print(f"【手动安装】请从 {LLAMA_CPP_PYTHON_RELEASES_URL} 手动下载适合您环境的wheel")
            return False

print("=" * 60)
print("【ComfyUI-omni-llm】正在检查依赖...")
print("=" * 60)

LLAMA_CPP_AVAILABLE = False
_llama_cpp = None

if _check_and_install_llama_cpp_python():
    try:
        import llama_cpp
        from llama_cpp import Llama
        import llama_cpp.llama_chat_format as chat_format
        from packaging import version
        
        LLAMA_CPP_AVAILABLE = True
        _llama_cpp = llama_cpp
        _llama_cpp_version = getattr(llama_cpp, '__version__', '0.0.0')
        
        # MTMD 支持检查：>= 0.3.35 支持 MTMD 基础功能
        _has_mtmd = version.parse(_llama_cpp_version) >= version.parse("0.3.35")
        
        # MTMD 音频支持检查：>= 0.4.0
        _has_mtmd_audio = version.parse(_llama_cpp_version) >= version.parse(MIN_LLAMA_CPP_MTMD_AUDIO_VERSION)

        if not _has_mtmd:
            print(f"【版本警告】llama-cpp-python {_llama_cpp_version} 不支持MTMD功能")
        if not _has_mtmd_audio:
            print(f"【版本警告】llama-cpp-python {_llama_cpp_version} 不支持MTMD音频功能，建议升级到 {MIN_LLAMA_CPP_MTMD_AUDIO_VERSION}+")

        print(f"【依赖检查】llama-cpp-python 版本: {_llama_cpp_version}, MTMD: {_has_mtmd}, MTMD音频: {_has_mtmd_audio}")
            
    except ImportError as e:
        print(f"【错误】llama-cpp-python 导入失败: {e}")
        print(f"【建议】请从以下地址下载并安装正确版本:")
        print(f"【地址】{LLAMA_CPP_PYTHON_RELEASES_URL}")
        raise LlamaCppDependencyError(
            f"llama-cpp-python 导入失败: {e}\n"
            f"请从 {LLAMA_CPP_PYTHON_RELEASES_URL} 下载并安装正确版本"
        )
else:
    print(f"【警告】llama-cpp-python 未正确安装，核心功能将不可用")
    print(f"【建议】请从以下地址下载并安装正确版本:")
    print(f"【地址】{LLAMA_CPP_PYTHON_RELEASES_URL}")
    raise LlamaCppDependencyError(
        f"llama-cpp-python 未正确安装\n"
        f"请从 {LLAMA_CPP_PYTHON_RELEASES_URL} 下载并安装"
    )

try:
    import folder_paths
    import comfy.model_management as mm
    import comfy.utils
    _has_comfy = True
except ImportError as e:
    _has_comfy = False
    mm = None
    comfy = None
    print(f"【错误】未检测到ComfyUI环境，请将该文件放入ComfyUI/custom_nodes/ComfyUI-omni-llm/目录下")
    raise ComfyUINotFoundError(
        "未检测到ComfyUI环境，请将该文件放入ComfyUI/custom_nodes/ComfyUI-omni-llm/目录下"
    )

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

# -------------------------- 模型加载进度输出类 --------------------------
# -------------------------- 硬件检测（保留提速优化） --------------------------
def get_hardware_info():
    hardware_info = {
        "has_cuda": torch.cuda.is_available(),
        "has_rocm": False,
        "gpu_name": "未知显卡",
        "gpu_vram_total": 0.0,
        "gpu_vendor": "unknown",
        "gpu_count": 0,
        "cpu_cores": os.cpu_count() or 4,
        "is_high_perf": False,
        "is_low_perf": True
    }
    
    if hardware_info["has_cuda"]:
        try:
            hardware_info["gpu_count"] = torch.cuda.device_count()
            device_prop = torch.cuda.get_device_properties(0)
            hardware_info["gpu_name"] = device_prop.name
            hardware_info["gpu_vram_total"] = round(device_prop.total_memory / (1024 ** 3), 2)
            hardware_info["gpu_vendor"] = "nvidia"
            
            # 按显存大小和显卡型号分级
            gpu_vram = hardware_info["gpu_vram_total"]
            gpu_name_lower = hardware_info["gpu_name"].lower()
            
            # 高性能显卡标志（24GB+显存）
            high_perf_flags = ["5090", "4090", "3090", "a100", "a10", "rtx 6000", "titan"]
            # 中高性能显卡标志（16GB显存）
            mid_high_perf_flags = ["4080", "3080 ti"]
            # 中性能显卡标志（12GB显存）
            mid_perf_flags = ["4070 ti", "3080", "3070 ti"]
            # 中低性能显卡标志（8GB显存）
            mid_low_perf_flags = ["4070", "3070", "2080 ti", "2080", "1660 ti", "1660 super"]
            
            if gpu_vram >= 24 or any(flag.lower() in gpu_name_lower for flag in high_perf_flags):
                hardware_info["is_high_perf"] = True
                hardware_info["is_low_perf"] = False
                hardware_info["perf_level"] = "high"  # 24GB+
            elif gpu_vram >= 16 or any(flag.lower() in gpu_name_lower for flag in mid_high_perf_flags):
                hardware_info["is_high_perf"] = False
                hardware_info["is_low_perf"] = False
                hardware_info["perf_level"] = "mid_high"  # 16GB
            elif gpu_vram >= 12 or any(flag.lower() in gpu_name_lower for flag in mid_perf_flags):
                hardware_info["is_high_perf"] = False
                hardware_info["is_low_perf"] = False
                hardware_info["perf_level"] = "mid"  # 12GB
            elif gpu_vram >= 4 or any(flag.lower() in gpu_name_lower for flag in mid_low_perf_flags):
                hardware_info["is_high_perf"] = False
                hardware_info["is_low_perf"] = False
                hardware_info["perf_level"] = "mid_low"  # 4-8GB
            else:
                hardware_info["is_high_perf"] = False
                hardware_info["is_low_perf"] = True
                hardware_info["perf_level"] = "low"  # <4GB
            print(f"【硬件检测】显卡：{hardware_info['gpu_name']}，显存：{hardware_info['gpu_vram_total']}GB，GPU数量：{hardware_info['gpu_count']}")
        except Exception as e:
            print(f"【提示】显卡信息检测失败，自动使用兼容模式：{e}")
    else:
        # 尝试检测AMD显卡（ROCm）
        try:
            if hasattr(torch, 'hip') or hasattr(torch, 'rocm'):
                hardware_info["has_rocm"] = True
                hardware_info["gpu_vendor"] = "amd"
                
                # 尝试获取AMD显卡信息
                try:
                    if hasattr(torch, 'hip'):
                        hardware_info["gpu_count"] = torch.hip.device_count()
                        device_prop = torch.hip.get_device_properties(0)
                    elif hasattr(torch, 'rocm'):
                        hardware_info["gpu_count"] = torch.rocm.device_count()
                        device_prop = torch.rocm.get_device_properties(0)
                    else:
                        raise AttributeError("No ROCm device properties available")
                    
                    hardware_info["gpu_name"] = device_prop.name
                    hardware_info["gpu_vram_total"] = round(device_prop.total_memory / (1024 ** 3), 2)
                    
                    # AMD显卡性能分级
                    gpu_vram = hardware_info["gpu_vram_total"]
                    gpu_name_lower = hardware_info["gpu_name"].lower()
                    
                    # 高性能AMD显卡（24GB+显存）
                    amd_high_perf_flags = ["mi300", "mi250", "instinct", "7900 xtx", "7900 xt"]
                    # 中高性能AMD显卡（16GB显存）
                    amd_mid_high_perf_flags = ["7900", "7800 xt", "6950 xt", "6900 xt", "6800 xt"]
                    # 中性能AMD显卡（12GB显存）
                    amd_mid_perf_flags = ["7800", "7700 xt", "6750 xt", "6700 xt", "6600 xt"]
                    # 中低性能AMD显卡（8GB显存）
                    amd_mid_low_perf_flags = ["7700", "7600", "6750", "6700", "6650 xt", "6600", "rx 7600", "rx 6600"]
                    
                    if gpu_vram >= 24 or any(flag.lower() in gpu_name_lower for flag in amd_high_perf_flags):
                        hardware_info["is_high_perf"] = True
                        hardware_info["is_low_perf"] = False
                        hardware_info["perf_level"] = "high"  # 24GB+
                    elif gpu_vram >= 16 or any(flag.lower() in gpu_name_lower for flag in amd_mid_high_perf_flags):
                        hardware_info["is_high_perf"] = False
                        hardware_info["is_low_perf"] = False
                        hardware_info["perf_level"] = "mid_high"  # 16GB
                    elif gpu_vram >= 12 or any(flag.lower() in gpu_name_lower for flag in amd_mid_perf_flags):
                        hardware_info["is_high_perf"] = False
                        hardware_info["is_low_perf"] = False
                        hardware_info["perf_level"] = "mid"  # 12GB
                    elif gpu_vram >= 4 or any(flag.lower() in gpu_name_lower for flag in amd_mid_low_perf_flags):
                        hardware_info["is_high_perf"] = False
                        hardware_info["is_low_perf"] = False
                        hardware_info["perf_level"] = "mid_low"  # 4-8GB
                    else:
                        hardware_info["is_high_perf"] = False
                        hardware_info["is_low_perf"] = True
                        hardware_info["perf_level"] = "low"  # <4GB
                    
                    print(f"【硬件检测】AMD显卡：{hardware_info['gpu_name']}，显存：{hardware_info['gpu_vram_total']}GB")
                except AttributeError:
                    # 如果无法获取设备属性，尝试使用默认设置
                    hardware_info["gpu_name"] = "AMD GPU (ROCm)"
                    hardware_info["gpu_vram_total"] = 16.0  # 默认值
                    hardware_info["is_high_perf"] = False
                    hardware_info["is_low_perf"] = False
                    hardware_info["perf_level"] = "mid_high"  # 默认中高性能
                    hardware_info["gpu_count"] = 1
                    print(f"【硬件检测】检测到AMD ROCm环境，使用默认设置")
            else:
                # 尝试通过系统信息检测AMD显卡
                try:
                    import subprocess
                    if platform.system() == "Windows":
                        # Windows: 使用wmic命令
                        result = subprocess.run(['wmic', 'path', 'win32_VideoController', 'get', 'name'], 
                                           capture_output=True, text=True, timeout=5)
                        gpu_names = result.stdout
                        if 'amd' in gpu_names.lower() or 'radeon' in gpu_names.lower():
                            hardware_info["gpu_vendor"] = "amd"
                            hardware_info["gpu_name"] = "AMD GPU"
                            hardware_info["is_high_perf"] = False
                            hardware_info["is_low_perf"] = False
                            hardware_info["perf_level"] = "mid"  # 默认中性能
                            hardware_info["gpu_count"] = 1
                            print(f"【硬件检测】检测到AMD显卡（Windows）")
                    elif platform.system() == "Linux":
                        # Linux: 使用lspci命令
                        result = subprocess.run(['lspci', '-nn'], capture_output=True, text=True, timeout=5)
                        gpu_info = result.stdout
                        if 'amd' in gpu_info.lower() or 'radeon' in gpu_info.lower():
                            hardware_info["gpu_vendor"] = "amd"
                            hardware_info["gpu_name"] = "AMD GPU"
                            hardware_info["is_high_perf"] = False
                            hardware_info["is_low_perf"] = False
                            hardware_info["perf_level"] = "mid"  # 默认中性能
                            hardware_info["gpu_count"] = 1
                            print(f"【硬件检测】检测到AMD显卡（Linux）")
                except Exception:
                    pass
                
                if hardware_info["gpu_vendor"] == "unknown":
                    try:
                        if platform.system() == "Windows":
                            result = subprocess.run(['wmic', 'path', 'win32_VideoController', 'get', 'name'],
                                               capture_output=True, text=True, timeout=5)
                            gpu_names = result.stdout
                            if 'intel' in gpu_names.lower() or 'uhd' in gpu_names.lower() or 'iris' in gpu_names.lower() or 'arc' in gpu_names.lower():
                                hardware_info["gpu_vendor"] = "intel"
                                hardware_info["gpu_name"] = "Intel GPU"
                                hardware_info["is_high_perf"] = False
                                hardware_info["is_low_perf"] = False
                                hardware_info["perf_level"] = "mid_low"
                                hardware_info["gpu_count"] = 1
                                print(f"【硬件检测】检测到Intel显卡（Windows）")
                        elif platform.system() == "Linux":
                            result = subprocess.run(['lspci', '-nn'], capture_output=True, text=True, timeout=5)
                            gpu_info = result.stdout
                            if 'intel' in gpu_info.lower() or 'uhd' in gpu_info.lower():
                                hardware_info["gpu_vendor"] = "intel"
                                hardware_info["gpu_name"] = "Intel GPU"
                                hardware_info["is_high_perf"] = False
                                hardware_info["is_low_perf"] = False
                                hardware_info["perf_level"] = "mid_low"
                                hardware_info["gpu_count"] = 1
                                print(f"【硬件检测】检测到Intel显卡（Linux）")
                    except Exception:
                        pass

                if hardware_info["gpu_vendor"] == "unknown":
                    print(f"【硬件检测】未检测到NVIDIA CUDA或AMD ROCm显卡，自动使用CPU/通用显卡兼容模式")
        except Exception as e:
            print(f"【提示】AMD显卡检测失败，自动使用兼容模式：{e}")
    
    print(f"【硬件检测】CPU核心数：{hardware_info['cpu_cores']}")
    return hardware_info

HARDWARE_INFO = get_hardware_info()

# -------------------------- GGUF/VRAM Module --------------------------
def read_u32(f):
    return struct.unpack("<I", f.read(4))[0]


def read_u64(f):
    return struct.unpack("<Q", f.read(8))[0]


def read_string(f):
    ln = read_u64(f)
    return f.read(ln).decode("utf-8")


def read_value(f):
    vtype = read_u32(f)
    if vtype == 0:
        return struct.unpack("<B", f.read(1))[0]
    if vtype == 1:
        return struct.unpack("<b", f.read(1))[0]
    if vtype == 2:
        return struct.unpack("<H", f.read(2))[0]
    if vtype == 3:
        return struct.unpack("<h", f.read(2))[0]
    if vtype == 4:
        return struct.unpack("<I", f.read(4))[0]
    if vtype == 5:
        return struct.unpack("<i", f.read(4))[0]
    if vtype == 6:
        return struct.unpack("<f", f.read(4))[0]
    if vtype == 7:
        return struct.unpack("<?", f.read(1))[0]
    if vtype == 8:
        return read_string(f)
    if vtype == 9:
        atype = read_u32(f)
        count = read_u64(f)
        return [read_value_of_type(f, atype) for _ in range(count)]
    if vtype == 10:
        return struct.unpack("<Q", f.read(8))[0]
    if vtype == 11:
        return struct.unpack("<q", f.read(8))[0]
    if vtype == 12:
        return struct.unpack("<d", f.read(8))[0]
    raise ValueError(f"Unknown value type {vtype}")


def read_value_of_type(f, atype):
    if atype == 0:
        return struct.unpack("<B", f.read(1))[0]
    if atype == 1:
        return struct.unpack("<b", f.read(1))[0]
    if atype == 2:
        return struct.unpack("<H", f.read(2))[0]
    if atype == 3:
        return struct.unpack("<h", f.read(2))[0]
    if atype == 4:
        return struct.unpack("<I", f.read(4))[0]
    if atype == 5:
        return struct.unpack("<i", f.read(4))[0]
    if atype == 6:
        return struct.unpack("<f", f.read(4))[0]
    if atype == 7:
        return struct.unpack("<?", f.read(1))[0]
    if atype == 8:
        return read_string(f)
    if atype == 10:
        return struct.unpack("<Q", f.read(8))[0]
    if atype == 11:
        return struct.unpack("<q", f.read(8))[0]
    if atype == 12:
        return struct.unpack("<d", f.read(8))[0]
    raise ValueError(f"Unknown array item type {atype}")


def get_layer_count(path):
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("Not a GGUF file!")

        version = read_u32(f)
        tensor_count = read_u64(f)
        kv_count = read_u64(f)
        meta = {}

        for _ in range(kv_count):
            key = read_string(f)
            value = read_value(f)
            meta[key] = value

    for k, v in meta.items():
        if k.lower().endswith(".block_count"):
            return v

    try:
        from gguf import GGUFReader
        reader = GGUFReader(path)
        layer_count = reader.get_field("llama.block_count")
        if layer_count is None:
            for field in reader.fields.values():
                if field.name.endswith(".block_count"):
                    layer_count = field.parts[field.data[0]]
                    break
        if layer_count:
            return int(layer_count[0] if isinstance(layer_count, list) else layer_count)
    except Exception as e:
        print(f"[GGUFReader] Failed to get block_count: {e}")

    return None


def calculate_vram_layers(model_path, vram_limit_gb, mmproj_size_gb=0, compression_factor=1.55):
    if vram_limit_gb == -1:
        return -1

    gguf_layers = get_layer_count(model_path)
    if gguf_layers is None:
        gguf_layers = 32

    gguf_size = os.path.getsize(model_path) * compression_factor / (1024 ** 3)
    gguf_layer_size = gguf_size / gguf_layers

    available_vram = vram_limit_gb - mmproj_size_gb
    if available_vram <= 0:
        return 0

    n_gpu_layers = max(1, int(available_vram / gguf_layer_size))
    return min(n_gpu_layers, gguf_layers)


def get_gguf_model_info(path):
    file_size = os.path.getsize(path) / (1024 ** 3)
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            return None
        version = read_u32(f)
        tensor_count = read_u64(f)
        kv_count = read_u64(f)
        meta = {}
        for _ in range(kv_count):
            key = read_string(f)
            value = read_value(f)
            meta[key] = value

    info = {"version": version, "tensor_count": tensor_count, "kv_count": kv_count,
            "file_size_gb": file_size, "layers": None, "hidden_size": None,
            "attention_heads": None, "vocab_size": None}

    for k, v in meta.items():
        k_lower = k.lower()
        if k_lower.endswith(".block_count"):
            info["layers"] = v
        elif k_lower in ("hidden_size", "embedding_length"):
            info["hidden_size"] = v
        elif k_lower in ("attention.head_count", "num_attention_heads"):
            info["attention_heads"] = v
        elif k_lower in ("vocab_size", "tokenizer.model.vocab_size"):
            info["vocab_size"] = v

    return info


def estimate_vram_for_safetensors(model_path, gpu_vram, mmproj_size_gb=0):
    total_size = 0
    tensor_count = 0

    if os.path.isdir(model_path):
        for filename in os.listdir(model_path):
            if filename.endswith('.safetensors'):
                filepath = os.path.join(model_path, filename)
                total_size += os.path.getsize(filepath)
                try:
                    with open(filepath, 'rb') as f:
                        while True:
                            header_size_data = f.read(8)
                            if not header_size_data or len(header_size_data) < 8:
                                break
                            tensor_count += 1
                            header_size = int.from_bytes(header_size_data[:4], 'little')
                            f.read(header_size)
                except Exception:
                    pass
    elif model_path.endswith('.safetensors'):
        total_size = os.path.getsize(model_path)
        try:
            with open(model_path, 'rb') as f:
                while True:
                    header_size_data = f.read(8)
                    if not header_size_data or len(header_size_data) < 8:
                        break
                    tensor_count += 1
                    header_size = int.from_bytes(header_size_data[:4], 'little')
                    f.read(header_size)
        except Exception:
            pass

    total_size_gb = total_size / (1024 ** 3)
    estimated_layers = max(1, int(total_size_gb / 0.5))

    return {
        "tensor_count": tensor_count,
        "estimated_layers": estimated_layers,
        "total_size_gb": total_size_gb,
        "n_gpu_layers": -1
    }


def calculate_safetensors_vram_layers(model_path, vram_limit_gb, mmproj_size_gb=0):
    info = estimate_vram_for_safetensors(model_path, vram_limit_gb, mmproj_size_gb)
    
    if vram_limit_gb == -1:
        return info["n_gpu_layers"]
    
    available_vram = vram_limit_gb - mmproj_size_gb
    if available_vram <= 0:
        return 0
    
    layer_size_gb = info["total_size_gb"] / info["estimated_layers"] if info["estimated_layers"] > 0 else 0.5
    
    n_gpu_layers = max(1, int(available_vram / layer_size_gb))
    
    return min(n_gpu_layers, info["estimated_layers"])

# -------------------------- 模型和结果缓存 --------------------------
# 模型缓存：存储已加载的模型实例
MODEL_CACHE = {}
# 结果缓存：存储推理结果
RESULT_CACHE = {}
# 缓存大小限制
CACHE_SIZE = 2  # 模型缓存大小
RESULT_CACHE_SIZE = 20  # 结果缓存大小

# -------------------------- 设置进程高优先级 --------------------------
def set_high_priority():
    try:
        p = psutil.Process()
        if platform.system() == "Windows":
            p.nice(psutil.HIGH_PRIORITY_CLASS)
        else:
            p.nice(max(-10, p.nice() - 5))
        print(f"【优化】已设置进程高优先级，提速更明显")
    except Exception as e:
        print(f"【提示】进程优先级设置失败（不影响核心功能）：{e}")

set_high_priority()

# -------------------------- 对话解析功能 --------------------------

class DialogueParser:
    """
    对话解析器 - 用于解析和验证对话内容
    """

    @staticmethod
    def parse_dialogue(dialogue_text, default_speaker="角色1", default_emotion="默认"):
        if not dialogue_text:
            return []
        lines = dialogue_text.strip().split('\n')
        dialogue = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            # 支持多种格式：
            # 1. 角色名: 文本
            # 2. [角色名] 文本
            # 3. 角色名(情感): 文本
            # 4. [角色名](情感) 文本
            match = re.match(r'^[\[\【]*(.*?)[\]\】]*(?:\((.*?)\))?(?:[:\s]+)(.*)$', line)
            if match:
                speaker = match.group(1).strip() or default_speaker
                emotion = match.group(2).strip() if match.group(2) else default_emotion
                text = match.group(3).strip()
                # 移除文本中可能包含的角色名前缀
                text = re.sub(r'^[\[\【]*' + re.escape(speaker) + r'[\]\】]*\s*', '', text)
                dialogue.append({"speaker": speaker, "emotion": emotion, "text": text})
            else:
                dialogue.append({"speaker": default_speaker, "emotion": default_emotion, "text": line})
        return dialogue

    @staticmethod
    def validate_dialogue(dialogue):
        errors = []
        if not dialogue:
            errors.append("对话为空")
            return False, errors
        for i, turn in enumerate(dialogue):
            if not isinstance(turn, dict):
                errors.append(f"第{i+1}轮对话不是有效的字典格式")
                continue
            if "speaker" not in turn or not turn["speaker"]:
                errors.append(f"第{i+1}轮对话缺少说话人")
            if "text" not in turn or not turn["text"]:
                errors.append(f"第{i+1}轮对话缺少文本内容")
            if "emotion" not in turn:
                errors.append(f"第{i+1}轮对话缺少情感标签")
        return len(errors) == 0, errors

    @staticmethod
    def format_dialogue_info(dialogue):
        if not dialogue:
            return "空对话"
        info_lines = []
        for i, segment in enumerate(dialogue):
            speaker = segment.get("speaker", "未知")
            emotion = segment.get("emotion", "默认")
            text = segment.get("text", "")
            info_lines.append(f"第{i+1}轮: [{speaker}]({emotion}) - {text}")
        return "\n".join(info_lines)


def parse_json(text, use_full_content=False):
    if not text:
        return None
    try:
        json_match = re.search(r'\{[\s\S]*?\}|\[[\s\S]*?\]', text)
        if json_match:
            json_str = json_match.group(0)
            data = json.loads(json_str)
            return data
        try:
            data = json.loads(text)
            return data
        except json.JSONDecodeError:
            pass
        if use_full_content:
            return {"content": text}
        return None
    except Exception as e:
        print(f"【JSON解析】解析失败: {e}")
        return None


def extract_json_from_response(response):
    if not response:
        return None
    try:
        data = json.loads(response)
        return data
    except json.JSONDecodeError:
        pass
    json_start = response.find('{')
    json_end = response.rfind('}')
    if json_start != -1 and json_end != -1 and json_start < json_end:
        try:
            json_str = response[json_start:json_end+1]
            data = json.loads(json_str)
            return data
        except json.JSONDecodeError:
            pass
    json_start = response.find('[')
    json_end = response.rfind(']')
    if json_start != -1 and json_end != -1 and json_start < json_end:
        try:
            json_str = response[json_start:json_end+1]
            data = json.loads(json_str)
            return data
        except json.JSONDecodeError:
            pass
    return None

# -------------------------- ChatHandler管理器（动态管理所有ChatHandler） --------------------------

class ChatHandlerManager:
    """
    ChatHandler管理器 - 动态管理llama-cpp-python中的所有ChatHandler
    支持自动检测、缓存和智能匹配
    """
    
    # 标准模型名称映射表（类级别常量，避免重复创建）
    _DISPLAY_MAP = {
        'qwen25vl': 'Qwen2.5-VL',
        'qwen3vl': 'Qwen3-VL',
        'qwen3vlchat': 'Qwen3-VL-Chat',
        'qwen3vlinstruct': 'Qwen3-VL-Instruct',
        'qwen3vlthinking': 'Qwen3-VL-Thinking',
        'qwen35': 'Qwen3.5',
        'qwen35thinking': 'Qwen3.5-Thinking',
        'qwen4': 'Qwen4',
        'qwen4thinking': 'Qwen4-Thinking',
        'qwen25omni': 'Qwen2.5-Omni',
        'inkling2mini': 'Inkling-2-Mini',
        'minicpmocr': 'MiniCPM-OCR-1.0',
        'lfm3d1': 'LFM3-D1',
        'lfm3': 'LFM3',
        'qwen35gguf': 'Qwen3.5-GGUF',
        'glm46v': 'GLM-4.6V',
        'glm46vthinking': 'GLM-4.6V-Thinking',
        'glm41v': 'GLM-4.1V-Thinking',
        'minicpmv45': 'MiniCPM-v4.5',
        'minicpmv45thinking': 'MiniCPM-v4.5-Thinking',
        'minicpmv46': 'MiniCPM-v4.6',
        'minicpmv46thinking': 'MiniCPM-v4.6-Thinking',
        'minicpmv26': 'MiniCPM-v2.6',
        'minicpmo45': 'MiniCPM-O-4.5',
        'minicpmo46': 'MiniCPM-O-4.6',
        'minicpmo26': 'MiniCPM-O-2.6',
        'minicpmlama3v25': 'MiniCPM-Llama3-V 2.5',
        'moondream3': 'Moondream3',
        'moondream2': 'Moondream2',
        'llava15': 'LLaVA-1.5',
        'llava16': 'LLaVA-1.6',
        'nanollava': 'NanoLLaVA',
        'llama3visionalpha': 'Llama3-Vision-Alpha',
        'llama32visioninstruct': 'Llama-3.2-11B-Vision-Instruct',
        'llama31vision': 'LLaMA-3.1-Vision',
        'gemma3': 'Gemma-3',
        'gemma4': 'Gemma-4',
        'granitedocling': 'Granite-DocLing',
        'lfm2vl': 'Lfm-2-VL',
        'lfm25vl': 'Lfm-2.5-VL',
        'paddleocr': 'PaddleOCR-VL-1.5',
        'obsidian': 'Obsidian',
        'step3vl': 'Step3-VL',
        'mtmd': 'DeepSeek-OCR',
        'cogvlm2': 'CogVLM2',
        'cogvlmmoe': 'CogVLM-MOE',
        'phi35vision': 'Phi-3.5-vision-instruct',
        'phi3vision128k': 'Phi-3-vision-128k-instruct',
        'internlmxcomposer2vl': 'InternLM-XComposer2-VL',
        'yutuvl4binstruct': 'Youtu-VL-4B-Instruct',
        'eraxvl7bv15': 'EraX-VL-7B-V1.5',
        'mimovl7brl': 'MiMo-VL-7B-RL',
        'asidcaptioner7b': 'ASID-Captioner-7B',
        'zen3vli1': 'zen3-vl-i1',
        'lightonocr21b': 'LightOnOCR-2-1B',
        'yivl6b': 'Yi-VL-6B',
        'yivl20': 'Yi-VL-2.0',
        'internvl15': 'InternVL-1.5',
        'internvl20': 'InternVL-2.0',
        'olmocr2': 'olmOCR-2',
        'toriigate': 'ToriiGate',
    }
    
    def __init__(self):
        self._handlers = {}  # 缓存已加载的ChatHandler类
        self._handler_info = {}  # ChatHandler元数据
        self._model_mappings = {}  # 模型名称到ChatHandler的映射
        self._available_handlers = []  # 检测到的可用ChatHandler列表
        self._detect_handlers()
        self._build_mappings()
    
    def _detect_handlers(self):
        """自动检测llama_cpp.llama_chat_format中所有可用的ChatHandler"""
        try:
            import llama_cpp.llama_chat_format as chat_format
            
            # 扫描所有以ChatHandler结尾的类
            for attr_name in dir(chat_format):
                if attr_name.endswith('ChatHandler'):
                    try:
                        handler_cls = getattr(chat_format, attr_name)
                        # 验证是否是类且可以实例化
                        if isinstance(handler_cls, type):
                            self._available_handlers.append(attr_name)
                            self._handlers[attr_name] = handler_cls
                            
                            # 提取模型信息
                            model_info = self._extract_model_info(attr_name)
                            self._handler_info[attr_name] = model_info
                            
                            print(f"【ChatHandler检测】发现: {attr_name} -> {model_info['display_name']}")
                    except Exception as e:
                        print(f"【ChatHandler检测】跳过 {attr_name}: {e}")
            
            print(f"【ChatHandler检测】共发现 {len(self._available_handlers)} 个ChatHandler")
            
        except ImportError as e:
            print(f"【ChatHandler检测】无法导入llama_cpp.llama_chat_format: {e}")
        except Exception as e:
            print(f"【ChatHandler检测】检测过程出错: {e}")
    
    def _extract_model_info(self, handler_name):
        """从ChatHandler名称提取模型信息"""
        # 移除ChatHandler后缀
        base_name = handler_name.replace('ChatHandler', '')
        
        # 使用正则添加连字符
        model_name = re.sub(r'([a-z])([A-Z])', r'\1-\2', base_name)
        model_name = re.sub(r'([0-9])([A-Z])', r'\1-\2', model_name)
        model_name = re.sub(r'([A-Z])([0-9])', r'\1-\2', model_name)
        
        # 转换为小写
        model_key = model_name.lower().replace('-', '')
        
        # 获取显示名称
        display_name = self._get_display_name(model_key, model_name)
        
        # 检测是否是Qwen系列（需要特殊处理）
        is_qwen = 'qwen' in model_key
        
        # 检测参数类型
        param_type = self._detect_param_type(handler_name)
        
        return {
            'handler_name': handler_name,
            'model_key': model_key,
            'display_name': display_name,
            'is_qwen': is_qwen,
            'param_type': param_type,
            'base_name': base_name
        }
    
    def _get_display_name(self, model_key, default_name):
        """获取模型的显示名称"""
        return self._DISPLAY_MAP.get(model_key, default_name.title().replace('-', ' '))
    
    def _detect_param_type(self, handler_name):
        """检测ChatHandler的参数类型"""
        try:
            handler_cls = self._handlers.get(handler_name)
            if handler_cls is None:
                return 'unknown'
            
            sig = inspect.signature(handler_cls.__init__)
            params = list(sig.parameters.keys())
            
            if 'clip_model_path' in params:
                return 'clip_model_path'
            elif 'mmproj' in params:
                return 'mmproj'
            else:
                return 'none'
        except Exception:
            return 'unknown'
    
    def _build_mappings(self):
        """构建模型名称到ChatHandler的映射"""
        for handler_name, info in self._handler_info.items():
            # 多种键格式映射
            keys = [
                info['model_key'],
                info['model_key'].replace('-', ''),
                info['display_name'].lower().replace(' ', ''),
                info['display_name'].lower().replace(' ', '-'),
                info['base_name'].lower(),
            ]
            
            for key in keys:
                self._model_mappings[key] = handler_name
                self._model_mappings[key.replace('-', '')] = handler_name
    
    def get_handler(self, name):
        """
        获取ChatHandler类
        
        Args:
            name: ChatHandler名称（如'Qwen3VLChatHandler'）或模型名称（如'Qwen3-VL'）
        
        Returns:
            ChatHandler类或None
        """
        # 直接匹配
        if name in self._handlers:
            return self._handlers[name]
        
        # 添加ChatHandler后缀尝试
        if not name.endswith('ChatHandler'):
            handler_name = name + 'ChatHandler'
            if handler_name in self._handlers:
                return self._handlers[handler_name]
        
        # 通过模型名称映射查找
        key = name.lower().replace(' ', '').replace('-', '')
        if key in self._model_mappings:
            handler_name = self._model_mappings[key]
            return self._handlers.get(handler_name)
        
        return None
    
    def get_handler_for_model(self, model_name):
        """
        根据模型名称获取最佳匹配的ChatHandler
        使用统一的MODEL_REGISTRY进行匹配
        
        Args:
            model_name: 模型名称或文件名
        
        Returns:
            (handler_name, handler_cls) 元组或 (None, None)
        """
        model_lower = model_name.lower()
        
        fallback_map = {
            'Qwen25VLChatHandler': 'Qwen3VLChatHandler',
            'Qwen36VLChatHandler': 'Qwen35ChatHandler',
            'Llama32VisionInstructChatHandler': 'Llama3VisionAlphaChatHandler',
            'Llama31VisionChatHandler': 'Llama3VisionAlphaChatHandler',
            'Phi35VisionChatHandler': 'Phi3Vision128kChatHandler',
        }
        
        for pattern, handler_name, _, _ in MODEL_REGISTRY:
            if pattern in model_lower:
                if self._handlers.get(handler_name):
                    return handler_name, self._handlers[handler_name]
                fallback_name = fallback_map.get(handler_name)
                if fallback_name and self._handlers.get(fallback_name):
                    return fallback_name, self._handlers[fallback_name]
        
        if 'thinking' in model_lower:
            if self._handlers.get('Qwen35ChatHandler'):
                return 'Qwen35ChatHandler', self._handlers['Qwen35ChatHandler']
        
        return None, None
    
    def get_all_handlers(self):
        """获取所有可用的ChatHandler名称"""
        return list(self._available_handlers)
    
    def get_all_models(self):
        """获取所有支持的模型显示名称"""
        return [info['display_name'] for info in self._handler_info.values()]
    
    def get_handler_info(self, handler_name):
        """获取ChatHandler的详细信息"""
        return self._handler_info.get(handler_name)


# 创建全局ChatHandler管理器实例
chat_handler_manager = ChatHandlerManager()

# -------------------------- 初始化ChatHandler（支持所有模型） --------------------------

# 基础模型列表（无需ChatHandler的模型 - 保留向后兼容）
base_models = ["LLaVA-1.6", "nanoLLaVA", "llama-joycaption", "moondream3-preview", "Moondream2", 
               "MiniCPM-v4.5", "MiniCPM-v4.5-Thinking", "MiniCPM-v4.6", "MiniCPM-v4.6-Thinking", "MiniCPM-v4.7", "MiniCPM-v4.7-Thinking", "GLM-4.6V", "GLM-4.6V-Thinking", "GLM-4.1V-Thinking", "InternLM-XComposer2-VL", "DreamOmni2", 
               "MiniCPM-Llama3-V 2.5", "Llama-3.2-11B-Vision-Instruct", "CogVLM2", 
               "CogVLM-MOE", "Phi-3.5-vision-instruct", "Phi-3-vision-128k-instruct", 
               "Qwen2.5-VL", "Qwen3-VL", "Qwen3-VL-Thinking", "Qwen3-VL-Chat", "Qwen3-VL-Instruct", 
               "Qwen3.5", "Qwen3.5-Thinking", "Qwen3.6", "Qwen3.6-Thinking", "Qwen3.6-VL", "Qwen3.6-VL-Thinking", "Qwen3.8", "Qwen3.8-Thinking", "Qwen4", "Qwen4-Thinking", "Qwen2.5-Omni", "MiniCPM-O-4.5", "MiniCPM-O-4.6",
               "LLaMA-3.1-Vision", "olmOCR-2", 
               "InternVL-1.5", "InternVL-2.0", "Yi-VL-2.0", "Gemma-3", "Gemma-4", "Granite-DocLing", 
               "Inkling-2-Mini", "MiniCPM-OCR-1.0", "LFM3-D1", "LFM3", "Muse Glimmer 1.5",
               "Lfm-2-VL", "Lfm-2.5-VL", "Llama3-Vision-Alpha", "LLaVA-1.5", "MiniCPM-v2.6", "Obsidian", 
               "Youtu-VL-4B-Instruct", "EraX-VL-7B-V1.5", "MiMo-VL-7B-RL", "MiMo-VL-7B-RL-2508", "Yi-VL-6B",
               "PaddleOCR", "Zen3-VL-I1", "LightOn-OCR-2-1B", "ASID-Captioner-7B"]

# -------------------------- Hook 工具模块 --------------------------

class StderrFilter:
    def __init__(self):
        self.original_stderr = sys.stderr
        self.buffer = io.StringIO()

    def write(self, text):
        if "find_slot" in text:
            match = re.search(
                r'find_slot: non-consecutive token position (\d+) after (\d+) for sequence (\d+) with (\d+) new tokens',
                text
            )
            if match:
                pos = match.group(1)
                prev_pos = match.group(2)
                seq = match.group(3)
                tokens = match.group(4)
                translated = f"find_slot: 序列 {seq} 的非连续token位置 {pos}（前一位置 {prev_pos}），使用 {tokens} 个新tokens"
                self.original_stderr.write(translated + "\n")
            else:
                translated = text.replace("find_slot: non-consecutive token position", "find_slot: 非连续token位置")
                translated = translated.replace("after", "在")
                translated = translated.replace("for sequence", "对于序列")
                translated = translated.replace("with", "使用")
                translated = translated.replace("new tokens", "新tokens")
                self.original_stderr.write(translated)
        else:
            self.original_stderr.write(text)

    def flush(self):
        self.original_stderr.flush()


@contextlib.contextmanager
def filter_stderr():
    filter = StderrFilter()
    sys.stderr = filter
    try:
        yield
    finally:
        sys.stderr = filter.original_stderr


class MultiLevelFilter:
    DEBUG = 0
    INFO = 1
    WARNING = 2
    ERROR = 3

    def __init__(self, level=INFO):
        self.original_stderr = sys.stderr
        self.level = level
        self._filter_patterns = [
            (r"find_slot", self.INFO),
            (r"kv cache", self.DEBUG),
            (r"loading model", self.INFO),
            (r"error|failed|exception", self.ERROR),
        ]

    def write(self, text):
        if self.level <= self.DEBUG:
            self.original_stderr.write(text)
            return
        should_print = True
        for pattern, min_level in self._filter_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                if self._get_level(pattern) < self.level:
                    should_print = False
                    break
        if should_print:
            self.original_stderr.write(text)

    def _get_level(self, pattern):
        for p, lvl in self._filter_patterns:
            if p == pattern:
                return lvl
        return self.INFO

    def flush(self):
        self.original_stderr.flush()

    def set_level(self, level):
        self.level = level

    def add_filter(self, pattern, level):
        self._filter_patterns.append((pattern, level))


@contextlib.contextmanager
def filtered_stderr(level=MultiLevelFilter.INFO):
    filter = MultiLevelFilter(level)
    sys.stderr = filter
    try:
        yield
    finally:
        sys.stderr = filter.original_stderr


class ModelUnloadHook:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self._llama_storage = None
        self._original_unload = None

    def register_hook(self, llama_storage):
        if not _has_comfy or hasattr(mm, "unload_all_models_backup"):
            return
        self._llama_storage = llama_storage
        self._original_unload = mm.unload_all_models

        def patched_unload_all_models(*args, **kwargs):
            if self._llama_storage is not None:
                try:
                    self._llama_storage.clean(all=True)
                    print("[llama-cpp] Model cleaned via unload hook")
                except Exception:
                    pass
            return self._original_unload(*args, **kwargs)

        mm.unload_all_models = patched_unload_all_models
        mm.unload_all_models_backup = self._original_unload
        print("[llama-cpp] Model unload hook applied")

    def uninstall_hook(self):
        if not _has_comfy or self._original_unload is None:
            return
        if hasattr(mm, "unload_all_models_backup"):
            mm.unload_all_models = mm.unload_all_models_backup
            delattr(mm, "unload_all_models_backup")
            print("[llama-cpp] Model unload hook removed")


def install_model_unload_hook(llama_storage):
    ModelUnloadHook().register_hook(llama_storage)


def uninstall_model_unload_hook():
    ModelUnloadHook().uninstall_hook()


def apply_acceleration_hooks(llama_storage):
    install_model_unload_hook(llama_storage)

# -------------------------- 进度条模块 --------------------------

class cqdm:
    def __init__(self, iterable=None, total=None, desc="Processing", disable=False, **kwargs):
        self.iterable = iterable
        self.total = total
        self.desc = desc
        if iterable is not None and total is None:
            try:
                self.total = len(iterable)
            except (TypeError, AttributeError):
                self.total = None
        if _has_comfy and comfy is not None:
            self.pbar = comfy.utils.ProgressBar(self.total) if self.total is not None else None
        else:
            self.pbar = None
        if tqdm is not None:
            self.tqdm = tqdm(
                iterable=self.iterable,
                total=self.total,
                desc=self.desc,
                disable=disable,
                dynamic_ncols=True,
                file=sys.stdout,
                **kwargs
            )
        else:
            self.tqdm = None

    def __iter__(self):
        if self.tqdm is None:
            return
        for item in self.tqdm:
            if self.pbar:
                self.pbar.update(1)
            yield item

    def update(self, n=1):
        if self.tqdm:
            self.tqdm.update(n)
        if self.pbar:
            self.pbar.update(n)

    def set_description(self, desc):
        if self.tqdm:
            self.tqdm.set_description(desc)

    def set_postfix(self, *args, **kwargs):
        if self.tqdm:
            self.tqdm.set_postfix(*args, **kwargs)

    def close(self):
        if self.tqdm is not None:
            self.tqdm.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def __len__(self):
        return self.total


def create_progress_bar(total=None, desc="Processing", disable=False):
    return cqdm(total=total, desc=desc, disable=disable)

# 动态检测llama_cpp_python中的ChatHandler和模型支持（使用新的管理器）
def detect_available_chat_handlers():
    """
    自动检测llama_cpp.llama_chat_format中可用的ChatHandler
    现在使用ChatHandlerManager进行检测
    """
    # 从管理器获取已检测到的信息
    available_handlers = chat_handler_manager.get_all_handlers()
    detected_models = chat_handler_manager.get_all_models()
    
    print(f"【模型检测】发现{len(available_handlers)}个可用的ChatHandler")
    print(f"【模型检测】推断出{len(detected_models)}个模型")
    
    return available_handlers, detected_models

# 执行模型检测（使用新的管理器）
available_handlers, detected_models = detect_available_chat_handlers()

# 生成chat_handlers列表 - 合并基础模型和动态检测的模型
# 优先使用管理器检测到的模型，确保与llama-cpp-python版本匹配
manager_models = chat_handler_manager.get_all_models()
chat_handlers = ["None"] + base_models + manager_models

# 去重，保持顺序
seen = set()
chat_handlers = [x for x in chat_handlers if not (x in seen or seen.add(x))]

print(f"【模型列表】最终生成了{len(chat_handlers)}个模型选项")
print(f"【模型列表】前10个模型：{chat_handlers[:10]}")

# 构建模型信息映射表（供后续使用）
all_models = []
for handler_name in available_handlers:
    info = chat_handler_manager.get_handler_info(handler_name)
    if info:
        all_models.append({
            "handler": handler_name,
            "models": [info['display_name']],
            "is_qwen": info['is_qwen'],
            "param_type": info['param_type']
        })

# 动态导入所有ChatHandler（通过管理器已缓存，这里仅做兼容性处理）
for model_info in all_models:
    handler_name = model_info["handler"]
    models = model_info["models"]
    
    # 检查是否已在管理器中
    if chat_handler_manager.get_handler(handler_name):
        print(f"【模型支持】成功兼容{models[0]}模型（通过ChatHandlerManager）")
    else:
        print(f"【模型支持】{models[0]}模型暂未加载")


# -------------------------- 通用工具类 --------------------------
class AnyType(str):
    def __ne__(self, __value: object) -> bool:
        return False

any_type = AnyType("*")

def image2base64(image):
    img = Image.fromarray(image)
    buffered = io.BytesIO()
    jpeg_quality = 70 if HARDWARE_INFO["is_low_perf"] else 75
    optimize = True if HARDWARE_INFO["is_high_perf"] else False
    img.save(buffered, format="JPEG", quality=jpeg_quality, optimize=optimize)
    img_base64 = base64.b64encode(buffered.getbuffer()).decode('utf-8')
    return img_base64

def scale_image(image, max_size: int = 128):
    try:
        # 检查输入类型并进行相应处理
        if hasattr(image, 'cpu'):
            # PyTorch 张量
            img_np = np.clip(255.0 * image.cpu().numpy().squeeze(), 0, 255).astype(np.uint8)
        elif isinstance(image, np.ndarray):
            # numpy 数组
            img_np = np.clip(255.0 * image.squeeze(), 0, 255).astype(np.uint8)
        else:
            # 其他类型，尝试直接转换
            img_np = np.array(image)
        
        img_pil = Image.fromarray(img_np)
        w, h = img_pil.size
        scale = min(max_size / max(w, h), 1.0)
        if scale < 1.0:
            new_w = int(w * scale)
            new_h = int(h * scale)
            resample_mode = Image.Resampling.LANCZOS if HARDWARE_INFO["cpu_cores"] >= 8 else Image.Resampling.BILINEAR
            img_pil = img_pil.resize((new_w, new_h), resample=resample_mode)
        img_np = np.array(img_pil)
        return img_np
    except Exception as e:
        print(f"【错误】图片缩放失败：{e}")
        # 安全回退：尝试直接转换为numpy数组
        try:
            if hasattr(image, 'cpu'):
                return np.array(Image.fromarray(np.clip(255.0 * image.cpu().numpy().squeeze(), 0, 255).astype(np.uint8)))
            elif isinstance(image, np.ndarray):
                return np.array(Image.fromarray(np.clip(255.0 * image.squeeze(), 0, 255).astype(np.uint8)))
            else:
                return np.array(image)
        except:
            # 最终回退：返回原始图像
            return image

def image_to_data_uri(image):
    try:
        if isinstance(image, str):
            image = Image.open(image)
        if hasattr(image, 'cpu'):
            img_np = np.clip(255.0 * image.cpu().numpy().squeeze(), 0, 255).astype(np.uint8)
            image = Image.fromarray(img_np)
        if image.mode != 'RGB':
            image = image.convert('RGB')
        buffered = io.BytesIO()
        image.save(buffered, format="JPEG", quality=95)
        img_str = base64.b64encode(buffered.getvalue()).decode('utf-8')
        data_uri = f"data:image/jpeg;base64,{img_str}"
        return data_uri
    except Exception as e:
        print(f"【图像处理】转换data URI失败: {e}")
        return None

def parse_json(json_str):
    try:
        if isinstance(json_str, str):
            return json.loads(json_str)
        return json_str
    except Exception as e:
        print(f"【错误】解析JSON失败：{e}")
        return {}

# 统一模型注册表 - 将文件名模式直接映射到 (handler_name, display_name)
# 格式: (pattern, handler_class_name, display_name, priority)
# 按优先级排序：更具体的模式在前（数字越大优先级越高）
MODEL_REGISTRY = [
    # ===== Omni / 原生音频输入模型（mmproj 同时提供视觉/音频能力） =====
    # 0.4.0 无专用 Handler 时统一使用模板驱动的 GenericMTMDChatHandler（支持 <|audio_pad|>/<|audio|> 等媒体占位符）
    ('qwen3-omni', 'GenericMTMDChatHandler', 'Qwen3-Omni', 35),
    ('qwen3omni', 'GenericMTMDChatHandler', 'Qwen3-Omni', 35),
    ('qwen3-audio', 'GenericMTMDChatHandler', 'Qwen3-Audio', 35),
    ('qwen3audio', 'GenericMTMDChatHandler', 'Qwen3-Audio', 35),
    ('mimo-audio', 'GenericMTMDChatHandler', 'MiMo-Audio', 35),
    ('mimo-omni', 'GenericMTMDChatHandler', 'MiMo-Omni', 35),
    # Gemma-4 为视觉+音频全模态，使用自带音频模板的 Gemma4ChatHandler
    ('gemma-4', 'Gemma4ChatHandler', 'Gemma-4', 35),

    # ===== 0.4.11 新增多模态模型（无专用 Handler，走模板驱动 GenericMTMD） =====
    # Muse Glimmer 1.5：原生图像/视频，<|patch|> 等媒体占位符由 GenericMTMD 自动规范化
    ('muse-glimmer', 'GenericMTMDChatHandler', 'Muse Glimmer 1.5', 30),
    ('muse_glimmer', 'GenericMTMDChatHandler', 'Muse Glimmer 1.5', 30),
    ('muse glimmer', 'GenericMTMDChatHandler', 'Muse Glimmer 1.5', 30),

    # ===== 0.4.9/0.4.10 新增多模态模型（无专用 Handler，走模板驱动 GenericMTMD） =====
    # Inkling 2 Mini：目标 GGUF + 视觉投影仪，可选 DFlash2/DSpark 草稿（插件不加载外部草稿）
    ('inkling-2', 'GenericMTMDChatHandler', 'Inkling-2-Mini', 30),
    ('inkling2', 'GenericMTMDChatHandler', 'Inkling-2-Mini', 30),
    # MiniCPM-OCR 1.0：通用 MTMD 消息顺序（先图后提示）
    ('minicpm-ocr', 'GenericMTMDChatHandler', 'MiniCPM-OCR-1.0', 30),
    # LFM3/LFM3-D1：MTMD 原生 LFM3 图像/视频边界（D1 为决策头，这里仅按多模态聊天骨干登记）
    ('lfm3-d1', 'GenericMTMDChatHandler', 'LFM3-D1', 30),
    ('lfm3', 'GenericMTMDChatHandler', 'LFM3', 25),

    # ===== Nemotron 系列（libmtmd 运行，无专用 Handler） =====
    # 图像编码由底层 libmtmd 接管（等价于 Llama(mmproj_path=...) 自动创建的 GenericMTMDChatHandler），
    # 必须配合 mmproj 文件，禁止兜底到 LLaVA 等旧式 clip Handler；
    # 末尾的 nemotron 通配用于文件名带其他前缀/参数段的变体（如 Llama-Nemotron-2-16B-VL）
    ('nemotron-3.5-super-vl', 'GenericMTMDChatHandler', 'Nemotron-3.5-Super-VL', 25),
    ('nemotron-super-vl', 'GenericMTMDChatHandler', 'Nemotron-Super-VL', 25),
    ('nemotron-vl', 'GenericMTMDChatHandler', 'Nemotron-VL', 25),
    ('nemotron', 'GenericMTMDChatHandler', 'Nemotron', 15),

    # ===== Qwen 系列 =====
    # Qwen4-35B-A3B：0.4.10 起支持，复用 Qwen3.5 家族 ChatML/思考模板（原生解析器另支持 Qwen4 工具消息）
    ('qwen4-thinking', 'Qwen35ChatHandler', 'Qwen4-Thinking', 35),
    ('qwen4-35b-a3b', 'Qwen35ChatHandler', 'Qwen4', 35),
    ('qwen4', 'Qwen35ChatHandler', 'Qwen4', 35),
    ('qwen3.6-vl-thinking', 'Qwen3VLChatHandler', 'Qwen3.6-VL-Thinking', 30),
    ('qwen3-vl-thinking', 'Qwen3VLChatHandler', 'Qwen3-VL-Thinking', 30),
    ('qwen3.6-vl', 'Qwen3VLChatHandler', 'Qwen3.6-VL', 25),
    ('qwen3-vl', 'Qwen3VLChatHandler', 'Qwen3-VL', 25),
    ('qwen2.5-vl', 'Qwen25VLChatHandler', 'Qwen2.5-VL', 25),
    ('qwen2.5-omni', 'GenericMTMDChatHandler', 'Qwen2.5-Omni', 25),
    ('mineru2.5-pro', 'Qwen25VLChatHandler', 'MinerU2.5-Pro', 25),
    ('qwen3.5-thinking', 'Qwen35ChatHandler', 'Qwen3.5-Thinking', 20),
    ('qwen3.6-thinking', 'Qwen35ChatHandler', 'Qwen3.6-Thinking', 20),
    ('qwen3.5', 'Qwen35ChatHandler', 'Qwen3.5', 15),
    ('qwen35', 'Qwen35ChatHandler', 'Qwen3.5', 15),
    ('qwen3.6', 'Qwen35ChatHandler', 'Qwen3.6', 15),
    ('qwen36', 'Qwen35ChatHandler', 'Qwen3.6', 15),
    ('qwen3.8-thinking', 'Qwen35ChatHandler', 'Qwen3.8-Thinking', 20),
    ('qwen3.8', 'Qwen35ChatHandler', 'Qwen3.8', 15),
    ('qwen38', 'Qwen35ChatHandler', 'Qwen3.8', 15),
    # Ternary-Bonsai-2-27B 等 qwen3.8 底座变体：文件名不含 qwen3.8 关键字，需单独识别
    ('ternary', 'Qwen35ChatHandler', 'Qwen3.8', 15),
    ('deepseek-v4-flash', 'Qwen35ChatHandler', 'Qwen3.5-DeepSeek-V4-Flash', 15),
    ('qwen3.5-mtp', 'Qwen35ChatHandler', 'Qwen3.5-MTP', 15),
    ('qwen35-mtp', 'Qwen35ChatHandler', 'Qwen3.5-MTP', 15),
    ('toriigate', 'Qwen25VLChatHandler', 'ToriiGate', 15),
    # ===== Nex-N2 系列 (基于 Qwen3.5 架构) =====
    ('huihui-nex-n2-mini', 'Qwen35ChatHandler', 'Huihui-Nex-N2-Mini', 15),
    ('nex-n2-mini', 'Qwen35ChatHandler', 'Nex-N2-Mini', 15),
    ('nex-n2', 'Qwen35ChatHandler', 'Nex-N2', 15),
     
    # ===== MiniCPM 系列 =====
    ('minicpm-o-4.6', 'GenericMTMDChatHandler', 'MiniCPM-O-4.6', 30),
    # 注意：llama-cpp-python 0.4.3 实际类名为 MiniCPMV46ChatHandler（V大写），写错大小写会导致 get_handler 返回 None
    ('minicpm-v-4.7', 'MiniCPMV46ChatHandler', 'MiniCPM-v4.7', 30),
    ('minicpm-v-4.6', 'MiniCPMV46ChatHandler', 'MiniCPM-v4.6', 30),
    ('minicpm-o-4.6-thinking', 'GenericMTMDChatHandler', 'MiniCPM-O-4.6-Thinking', 30),
    ('minicpm-v-4.6-thinking', 'MiniCPMV46ChatHandler', 'MiniCPM-v4.6-Thinking', 30),
    ('minicpm-o-4.5', 'GenericMTMDChatHandler', 'MiniCPM-O-4.5', 25),
    ('minicpm-v-4.5', 'MiniCPMv45ChatHandler', 'MiniCPM-v4.5', 25),
    ('minicpm-o-4.5-thinking', 'GenericMTMDChatHandler', 'MiniCPM-O-4.5-Thinking', 25),
    ('minicpm-v-4.5-thinking', 'MiniCPMv45ChatHandler', 'MiniCPM-v4.5-Thinking', 25),
    ('minicpm-llama3-v-2.5', 'MiniCPMv26ChatHandler', 'MiniCPM-Llama3-V 2.5', 20),
    ('minicpm-v-2.6', 'MiniCPMv26ChatHandler', 'MiniCPM-v2.6', 20),
    ('minicpmo2.6', 'GenericMTMDChatHandler', 'MiniCPM-O-2.6', 20),
    
    # ===== GLM 系列 =====
    ('glm-4.6v-thinking', 'GLM46VChatHandler', 'GLM-4.6V-Thinking', 30),
    ('glm-4.6v', 'GLM46VChatHandler', 'GLM-4.6V', 25),
    ('glm-4v', 'GLM46VChatHandler', 'GLM-4.6V', 25),
    ('glm-4.1v-thinking', 'GLM41VChatHandler', 'GLM-4.1V-Thinking', 25),
    ('glm-4.1v', 'GLM41VChatHandler', 'GLM-4.1V-Thinking', 25),
    
    # ===== LLaVA 系列 =====
    ('llava-1.6', 'Llava16ChatHandler', 'LLaVA-1.6', 20),
    # 官方仓库命名习惯为 llava-v1.6-mistral-7b / llava-v1.5-7b，与上面不带 v 的模式不相邻，需单独注册
    ('llava-v1.6', 'Llava16ChatHandler', 'LLaVA-1.6', 20),
    ('llava-1.5', 'Llava15ChatHandler', 'LLaVA-1.5', 20),
    ('llava-v1.5', 'Llava15ChatHandler', 'LLaVA-1.5', 20),
    ('nanollava', 'NanoLlavaChatHandler', 'nanoLLaVA', 20),
    
    # ===== Gemma 系列 =====
    ('gemma-3', 'Gemma3ChatHandler', 'Gemma-3', 20),
    
    # ===== 其他视觉模型 =====
    ('llama-3.2-11b-vision', 'Llama32VisionInstructChatHandler', 'Llama-3.2-11B-Vision-Instruct', 20),
    ('llama-3.1-vision', 'Llama31VisionChatHandler', 'LLaMA-3.1-Vision', 20),
    ('phi-3.5-vision', 'Phi35VisionChatHandler', 'Phi-3.5-vision-instruct', 20),
    ('phi-3-vision', 'Phi3Vision128kChatHandler', 'Phi-3-vision-128k-instruct', 20),
    ('yi-vl', 'YiVL6BChatHandler', 'Yi-VL-6B', 20),
    ('internvl2', 'InternLMXComposer2VLChatHandler', 'InternVL-2.0', 20),
    ('internvl', 'InternLMXComposer2VLChatHandler', 'InternVL-1.5', 20),
    ('mimo-vl-2508', 'Qwen25VLChatHandler', 'MiMo-VL-7B-RL-2508', 20),
    ('mimo-vl', 'Qwen25VLChatHandler', 'MiMo-VL-7B-RL', 20),
    ('lfm-2.5-vl', 'LFM25VLChatHandler', 'Lfm-2.5-VL', 20),
    ('lfm-2-vl', 'LFM2VLChatHandler', 'Lfm-2-VL', 20),
    ('granite-docling', 'GraniteDoclingChatHandler', 'Granite-DocLing', 20),
    
    # ===== OCR 模型 =====
    ('joycaption', 'Llava15ChatHandler', 'llama-joycaption', 15),
    ('llama-joycaption', 'Llava15ChatHandler', 'llama-joycaption', 15),
    ('olmocr', 'ObsidianChatHandler', 'olmOCR-2', 15),
    ('lightonocr', 'LightOnOCR21BChatHandler', 'LightOnOCR-2-1B', 15),
    ('paddleocr', 'PaddleOCRChatHandler', 'PaddleOCR-VL-1.5', 15),
    ('erax-vl', 'EraXVL7BV15ChatHandler', 'EraX-VL-7B-V1.5', 15),
    ('asid-captioner', 'ASIDCaptioner7BChatHandler', 'ASID-Captioner-7B', 15),
    ('zen3-vl', 'Zen3VLI1ChatHandler', 'zen3-vl-i1', 15),
    ('youtu-vl', 'YutuVL4BInstructChatHandler', 'Youtu-VL-4B-Instruct', 15),
    ('obsidian', 'ObsidianChatHandler', 'Obsidian', 15),
    
    # ===== CogVLM =====
    ('cogvlm2', 'CogVLM2ChatHandler', 'CogVLM2', 15),
    ('cogvlm', 'CogVLM2ChatHandler', 'CogVLM2', 15),
    
    # ===== Moondream =====
    ('moondream2', 'MoondreamChatHandler', 'Moondream2', 15),
    ('moondream-2', 'MoondreamChatHandler', 'Moondream2', 15),
    
    # ===== Llama3 Vision Alpha =====
    ('llama3visionalpha', 'Llama3VisionAlphaChatHandler', 'Llama3-Vision-Alpha', 15),
    
    # ===== MTMDChatHandler (DeepSeek-OCR) =====
    ('deepseek-ocr', 'MTMDChatHandler', 'DeepSeek-OCR', 15),
    
    # ===== Step3-VL =====
    ('step3-vl', 'Step3VLChatHandler', 'Step3-VL', 15),
]

MODEL_REGISTRY.sort(key=lambda x: -x[3])

MODEL_FILE_CHAT_HANDLER_MAP = {}

def detect_model_chat_handler(model_filename):
    """
    根据模型文件名自动检测应该使用的ChatHandler
    使用统一的MODEL_REGISTRY进行匹配
    
    Args:
        model_filename: 模型文件名（如 'Qwen3-VL-8B-Instruct-Q4_K_M.gguf'）
    
    Returns:
        str: 推荐的ChatHandler显示名称，如果无法检测则返回None
    """
    if not model_filename:
        return None
    
    filename_lower = model_filename.lower()
    filename_lower = filename_lower.replace('.gguf', '').replace('.safetensors', '')
    
    for pattern, handler_name, display_name, _ in MODEL_REGISTRY:
        if pattern in filename_lower:
            handler_cls = chat_handler_manager.get_handler(handler_name)
            if handler_cls:
                print(f"【智能匹配】模型 {model_filename} -> {display_name} ({handler_name})")
                return display_name
    
    return None

def get_model_info(model_name):
    return {"model_name": model_name, "supported": False}

def qwen3bbox(image, json):
    img = Image.fromarray(np.clip(255.0 * image.cpu().numpy().squeeze(), 0, 255).astype(np.uint8))
    bboxes = []
    for item in json:
        x0, y0, x1, y1 = item["bbox_2d"]
        size = 1000
        x0 = x0 / size * img.width
        y0 = y0 / size * img.height
        x1 = x1 / size * img.width
        y1 = y1 / size * img.height
        bboxes.append((x0, y0, x1, y1))
    return bboxes

def draw_bbox(image, json_data, mode):
    label_colors = {}
    img = Image.fromarray(np.clip(255.0 * image.cpu().numpy().squeeze(), 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)

    try:
        if isinstance(json_data, str):
            json_data = json.loads(json_data)
    except Exception:
        pass

    for item in json_data:
        try:
            label = item.get("label", item.get("text_content", "bbox"))
        except Exception:
            label = "bbox"
        x0, y0, x1, y1 = item["bbox_2d"]
        if mode in ["Qwen3-VL", "Qwen2.5-VL"]:
            size = 1000
            x0 = x0 / size * img.width
            y0 = y0 / size * img.height
            x1 = x1 / size * img.width
            y1 = y1 / size * img.height
        bbox = (x0, y0, x1, y1)

        if label not in label_colors:
            label_colors[label] = tuple(random.randint(80, 180) for _ in range(3))
        color = label_colors[label]
        draw.rectangle(bbox, outline=color, width=4)
        text_y = max(0, y0 - 10)
        text_size = draw.textbbox((x0, text_y), label)
        draw.rectangle([text_size[0], text_size[1]-2, text_size[2]+4, text_size[3]+2], fill=color)
        draw.text((x0+2, text_y), label, fill=(255,255,255))
    return torch.from_numpy(np.array(img).astype(np.float32) / 255.0).unsqueeze(0)

# -------------------------- llama.cpp 枚举值安全访问 --------------------------
def _get_llama_enum_value(enum_name, member_name, fallback=None):
    """安全获取 llama_cpp 中的枚举值，兼容不同版本/导出路径。

    不同 llama-cpp-python 版本会把 llama_context_type / llama_ftype 等枚举
    导出到不同模块（llama_cpp.llama_cpp、llama_cpp.llama_types 或包根命名空间），
    这里逐一探测以避免因导入路径变化而报错。
    """
    for module in (
        getattr(llama_cpp, "llama_cpp", None),
        getattr(llama_cpp, "llama_types", None),
        llama_cpp,
    ):
        if module is None:
            continue
        enum_cls = getattr(module, enum_name, None)
        if enum_cls is not None:
            value = getattr(enum_cls, member_name, None)
            if value is not None:
                return int(value)
    return fallback


# -------------------------- 模型存储类（单例模式） --------------------------
class LLAMA_CPP_STORAGE:
    llm = None
    chat_handler = None
    current_config = None
    model_path = None
    model_name = None
    messages = {}
    sys_prompts = {}
    
    @classmethod
    def clean_state(cls, id=-1):
        if id == -1:
            cls.messages.clear()
            cls.sys_prompts.clear()
            print(f"【会话管理】已清理所有会话状态")
        else:
            cls.messages.pop(f"{id}", None)
            cls.sys_prompts.pop(f"{id}", None)
            print(f"【会话管理】已清理会话状态 (id={id})")
    
    @classmethod
    def clean(cls, all=False):
        try:
            if cls.llm is not None:
                print(f"【资源释放】开始彻底清理LLM模型...")
                llm = cls.llm
                
                # 1. 清理模型内部缓存
                try:
                    if hasattr(llm, '_ctx') and hasattr(llm._ctx, 'memory_clear'):
                        llm._ctx.memory_clear(True)
                        print(f"【资源释放】已调用ctx.memory_clear(True)")
                except Exception as e:
                    print(f"【资源释放】清理ctx内存失败: {e}")
                
                # 2. 清理混合缓存管理器
                try:
                    if hasattr(llm, '_hybrid_cache_mgr') and llm._hybrid_cache_mgr is not None:
                        llm._hybrid_cache_mgr.clear()
                        print(f"【资源释放】已清理_hybrid_cache_mgr")
                except Exception as e:
                    print(f"【资源释放】清理_hybrid_cache_mgr失败: {e}")
                
                # 3. 尝试多种卸载方法
                unload_methods = [
                    ('close', lambda x: x.close()),
                    ('free', lambda x: x.free()),
                    ('unload', lambda x: x.unload())
                ]
                success = False
                for method_name, method_func in unload_methods:
                    if hasattr(llm, method_name):
                        try:
                            method_func(llm)
                            print(f"【资源释放】已调用{method_name}()")
                            success = True
                            break
                        except Exception as e:
                            print(f"【资源释放】调用{method_name}()失败: {e}")
                
                if not success:
                    print(f"【资源释放】未找到合适的卸载方法，尝试直接清理内部属性...")
                
                # 4. 清理模型的n_tokens
                if hasattr(llm, 'n_tokens'):
                    try:
                        llm.n_tokens = 0
                        print(f"【资源释放】已清空n_tokens")
                    except Exception as e:
                        pass
                
                # 5. 清理内部的ctx（如果有的话）
                try:
                    if hasattr(llm, '_ctx') and hasattr(llm._ctx, 'model'):
                        llm._ctx.model = None
                        print(f"【资源释放】已清空模型引用")
                except Exception as e:
                    pass
                
                print(f"【资源释放】成功清理LLM模型")
        except Exception as e:
            print(f"【提示】关闭LLM模型失败（忽略，继续释放资源）：{e}")
        
        if cls.chat_handler is not None:
            release_methods = [("_exit_stack", lambda x: x.close()), ("close", lambda x: x()), ("cleanup", lambda x: x())]
            for attr, func in release_methods:
                if hasattr(cls.chat_handler, attr):
                    try:
                        attr_value = getattr(cls.chat_handler, attr)
                        if attr_value is not None:
                            func(attr_value)
                            print(f"【资源释放】成功释放ChatHandler资源 ({attr})")
                        else:
                            print(f"【提示】ChatHandler资源 ({attr}) 为None，跳过释放")
                    except Exception as e:
                        print(f"【提示】释放ChatHandler资源失败 ({attr})（忽略）：{e}")
        
        # 清理结果缓存
        try:
            _nodes_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nodes')
            if _nodes_dir not in sys.path:
                sys.path.insert(0, _nodes_dir)
            from unified_inference import omni_llm_unified_inference
            if hasattr(omni_llm_unified_inference, "_result_cache"):
                omni_llm_unified_inference._result_cache.clear()
                print(f"【结果缓存】已清理所有推理结果缓存")
        except Exception as e:
            print(f"【提示】清理结果缓存失败（忽略）：{e}")
        
        cls.llm = None
        cls.chat_handler = None
        cls.current_config = None
        cls.model_path = None
        cls.model_name = None
        
        # 强制垃圾回收，释放内存
        gc.collect()
        print(f"【资源释放】已触发垃圾回收(gc.collect)")
        
        if all:
            cls.clean_state()
    
    @classmethod
    def get_chat_handler_cls(cls, chat_handler_name):
        if not chat_handler_name or chat_handler_name == "None":
            return None

        display_name_to_handler = {
            "Qwen3.5": "Qwen35ChatHandler",
            "Qwen3.5-Thinking": "Qwen35ChatHandler",
            "Qwen3.6": "Qwen35ChatHandler",
            "Qwen3.6-Thinking": "Qwen35ChatHandler",
            "Qwen3.6-VL": "Qwen3VLChatHandler",
            "Qwen3.6-VL-Thinking": "Qwen3VLChatHandler",
            "Qwen3.8": "Qwen35ChatHandler",
            "Qwen3.8-Thinking": "Qwen35ChatHandler",
            "Qwen4": "Qwen35ChatHandler",
            "Qwen4-Thinking": "Qwen35ChatHandler",
            "Qwen3-VL": "Qwen3VLChatHandler",
            "Qwen3-VL-Thinking": "Qwen3VLChatHandler",
            "Qwen2.5-VL": "Qwen25VLChatHandler",
            "Inkling-2-Mini": "GenericMTMDChatHandler",
            "MiniCPM-OCR-1.0": "GenericMTMDChatHandler",
            "LFM3-D1": "GenericMTMDChatHandler",
            "LFM3": "GenericMTMDChatHandler",
            "Muse Glimmer 1.5": "GenericMTMDChatHandler",
             "Qwen2.5-Omni": "GenericMTMDChatHandler",
            "Qwen3-Omni": "GenericMTMDChatHandler",
            "Qwen3-Audio": "GenericMTMDChatHandler",
            "MiMo-Audio": "GenericMTMDChatHandler",
            "ToriiGate": "Qwen25VLChatHandler",
            "MinerU2.5-Pro": "Qwen25VLChatHandler",
            "DeepSeek-OCR": "MTMDChatHandler",
            "Step3-VL": "Step3VLChatHandler",
            "LLaVA-1.5": "Llava15ChatHandler",
            "LLaVA-1.6": "Llava16ChatHandler",
            "Moondream2": "MoondreamChatHandler",
            "nanoLLaVA": "NanoLlavaChatHandler",
            "llama3-Vision-Alpha": "Llama3VisionAlphaChatHandler",
            "MiniCPM-v2.6": "MiniCPMv26ChatHandler",
            "MiniCPM-v4.5": "MiniCPMv45ChatHandler",
            "MiniCPM-v4.5-Thinking": "MiniCPMv45ChatHandler",
            "MiniCPM-v4.7": "MiniCPMV46ChatHandler",
            "MiniCPM-v4.7-Thinking": "MiniCPMV46ChatHandler",
            "MiniCPM-v4.6": "MiniCPMV46ChatHandler",
            "MiniCPM-v4.6-Thinking": "MiniCPMV46ChatHandler",
             "MiniCPM-O-4.5": "GenericMTMDChatHandler",
             "MiniCPM-O-4.6": "GenericMTMDChatHandler",
            "Gemma3": "Gemma3ChatHandler",
            "Gemma4": "Gemma4ChatHandler",
            "Gemma-3": "Gemma3ChatHandler",
            "Gemma-4": "Gemma4ChatHandler",
            "GLM-4.6V": "GLM46VChatHandler",
            "GLM-4.1V-Thinking": "GLM41VChatHandler",
            "Lfm-2-VL": "LFM2VLChatHandler",
            "LFM2-VL": "LFM2VLChatHandler",
            "LFM2.5-VL": "LFM25VLChatHandler",
            "Lfm-2.5-VL": "LFM25VLChatHandler",
            "Granite-Docling": "GraniteDoclingChatHandler",
            "Granite-DocLing": "GraniteDoclingChatHandler",
            "PaddleOCR-VL-1.5": "PaddleOCRChatHandler",
            "PaddleOCR": "PaddleOCRChatHandler",
            "Obsidian": "ObsidianChatHandler",
            "olmOCR-2": "ObsidianChatHandler",
        }

        handler_name = display_name_to_handler.get(chat_handler_name)
        if handler_name:
            return chat_handler_manager.get_handler(handler_name)
        
        if chat_handler_name.startswith("Qwen2.5-Omni-"):
            return chat_handler_manager.get_handler("GenericMTMDChatHandler")
        if chat_handler_name.startswith("Qwen3.5"):
            return chat_handler_manager.get_handler("Qwen35ChatHandler")
        if chat_handler_name.startswith("Qwen3.6"):
            if "VL" in chat_handler_name or "vl" in chat_handler_name:
                return chat_handler_manager.get_handler("Qwen3VLChatHandler")
            return chat_handler_manager.get_handler("Qwen35ChatHandler")
        if chat_handler_name.startswith("Qwen3.8"):
            return chat_handler_manager.get_handler("Qwen35ChatHandler")
        if chat_handler_name.startswith("Qwen4"):
            return chat_handler_manager.get_handler("Qwen35ChatHandler")
        if chat_handler_name.startswith("Qwen3-VL"):
            return chat_handler_manager.get_handler("Qwen3VLChatHandler")
        if chat_handler_name.startswith("MiniCPM-v4.7") or chat_handler_name.startswith("MiniCPM-v4.6"):
            return chat_handler_manager.get_handler("MiniCPMV46ChatHandler")
        if chat_handler_name.startswith("MiniCPM-v4.5") or chat_handler_name.startswith("MiniCPM-v2.6"):
            return chat_handler_manager.get_handler("MiniCPMv45ChatHandler")
        if chat_handler_name.startswith("MiniCPM-O-"):
            return chat_handler_manager.get_handler("GenericMTMDChatHandler")
        if "Llama3" in chat_handler_name and "MiniCPM" in chat_handler_name:
            return chat_handler_manager.get_handler("MiniCPMv26ChatHandler")
        if chat_handler_name.startswith("GLM-4.6V"):
            return chat_handler_manager.get_handler("GLM46VChatHandler")
        if chat_handler_name.startswith("MiMo-VL"):
            return chat_handler_manager.get_handler("Qwen25VLChatHandler")
        # Nemotron-3.5-Super-VL 等 libmtmd 模型：无专用 Handler，走模板驱动 GenericMTMDChatHandler
        if chat_handler_name.startswith("Nemotron"):
            return chat_handler_manager.get_handler("GenericMTMDChatHandler")
        if chat_handler_name in ["InternVL-1.5", "InternVL-2.0", "InternLM-XComposer2-VL"]:
            return None

        handler = getattr(chat_handler_manager, chat_handler_name, None)
        return handler if callable(handler) else None
    
    @classmethod
    def init_chat_handler(cls, handler_cls, mmproj_path, chat_handler_name, image_max_tokens, image_min_tokens, model_path=None, video_input=False, enable_thinking=False):
        """
        初始化ChatHandler - 参考 ComfyUI-llama-cpp_vlm 的简洁处理方式
        """
        if handler_cls is None:
            return None
        
        init_params = {"verbose": False}
        think_mode = enable_thinking or ("Thinking" in chat_handler_name)
        
        try:
            handler_name = handler_cls.__name__
            print(f"【ChatHandler初始化】开始初始化：{handler_name}")
            
            vl_handlers = ["Qwen3-VL", "Qwen3-VL-Thinking", "Qwen2.5-VL", "Qwen3.6-VL", "Qwen3.6-VL-Thinking", "MiMo-VL", "MiMo-VL-7B-RL", "MiMo-VL-7B-RL-2508"]

            # Omni/音频输入模型：GenericMTMDChatHandler 为模板驱动型，chat_format 必填，
            # 传 None 由其在首次推理时从 GGUF 元数据 tokenizer.chat_template 解析（支持音频/图像/视频媒体占位符）
            if handler_name == "GenericMTMDChatHandler":
                if not mmproj_path:
                    raise ValueError("Omni/音频模型必须提供mmproj文件（音频/视觉编码模型）")
                init_params["chat_format"] = None
                init_params["mmproj_path"] = mmproj_path
                init_params["use_gpu"] = True
                if image_max_tokens > 0:
                    init_params["image_max_tokens"] = image_max_tokens
                if image_min_tokens > 0:
                    init_params["image_min_tokens"] = image_min_tokens
                cls.chat_handler = handler_cls(**init_params)
                print(f"【ChatHandler初始化】✅ 成功：{handler_name}（模板驱动，支持音频/视觉媒体输入）")
                return cls.chat_handler

            if mmproj_path and chat_handler_name in vl_handlers:
                init_params["clip_model_path"] = mmproj_path
                if chat_handler_name in ["Qwen3-VL", "Qwen3-VL-Thinking", "Qwen3.6-VL", "Qwen3.6-VL-Thinking"]:
                    init_params["force_reasoning"] = think_mode
                    if image_max_tokens > 0:
                        init_params["image_max_tokens"] = image_max_tokens
                    if image_min_tokens > 0:
                        init_params["image_min_tokens"] = image_min_tokens
            elif mmproj_path:
                init_params["clip_model_path"] = mmproj_path
            
            if chat_handler_name in ["MiniCPM-v4.5", "MiniCPM-v4.5-Thinking", "MiniCPM-v4.6", "MiniCPM-v4.6-Thinking", "MiniCPM-v4.7", "MiniCPM-v4.7-Thinking", "GLM-4.6V", "GLM-4.6V-Thinking"]:
                init_params["enable_thinking"] = think_mode
            
            # Qwen3.5/Qwen3.6/Qwen3.8/Qwen4 需要特殊处理
            if chat_handler_name in ["Qwen3.5", "Qwen3.5-Thinking", "Qwen3.6", "Qwen3.6-Thinking", "Qwen3.8", "Qwen3.8-Thinking", "Qwen4", "Qwen4-Thinking"]:
                init_params["enable_thinking"] = think_mode
                # Qwen35ChatHandler可以在没有mmproj的情况下运行（文本模式）
                if mmproj_path:
                    init_params["clip_model_path"] = mmproj_path
                    if image_max_tokens > 0:
                        init_params["image_max_tokens"] = image_max_tokens
                    if image_min_tokens > 0:
                        init_params["image_min_tokens"] = image_min_tokens
                else:
                    print(f"【ChatHandler初始化】Qwen3.5/Qwen3.6/Qwen3.8/Qwen4 无mmproj，以纯文本模式运行")
            
            if _has_mtmd:
                if image_max_tokens > 0:
                    init_params["image_max_tokens"] = image_max_tokens
                if image_min_tokens > 0:
                    init_params["image_min_tokens"] = image_min_tokens
            
            print(f"【ChatHandler初始化】参数：{list(init_params.keys())}")
            
            cls.chat_handler = handler_cls(**init_params)
            print(f"【ChatHandler初始化】✅ 成功：{handler_name}")
            return cls.chat_handler
        except Exception as e:
            print(f"【ChatHandler初始化错误】{e}")
            print(f"【提示】请更新 llama-cpp-python：https://github.com/JamePeng/llama-cpp-python/releases")
            return None

    @classmethod
    def _probe_mtmd_capabilities(cls):
        """
        提前初始化 ChatHandler 的 MTMD 上下文并探测 mmproj 能力。
        - 初始化后 handler.is_support_vision / is_support_audio / is_support_video 为真实能力，
          推理节点据此决定是否将音频/视频直接挂到主模型消息（Omni 全模态输入）。
        - 上下文内部有幂等保护，首次 chat 推理时不会重复初始化。
        """
        try:
            handler = cls.chat_handler
            if handler is None or cls.llm is None:
                return
            # 仅 MTMD 系列处理器具备该接口
            if not hasattr(handler, "_init_mtmd_context"):
                return
            if getattr(handler, "mtmd_ctx", None) is not None:
                return
            handler._init_mtmd_context(cls.llm)
            cap_vision = getattr(handler, "is_support_vision", False)
            cap_audio = getattr(handler, "is_support_audio", False)
            cap_video = getattr(handler, "is_support_video", False)
            print(f"【MMProj能力】视觉={cap_vision}，音频={cap_audio}，视频={cap_video}")
            if cap_audio:
                print(f"【Omni支持】检测到音频输入能力，音频可直接送入主模型进行全模态理解（无需独立ASR节点）")
        except Exception as e:
            print(f"【MMProj能力探测】提前初始化MTMD上下文失败（将在首次推理时重试）: {e}")

    @classmethod
    def load_model(cls, config):
        try:
            # 首先释放旧的模型资源，避免资源冲突
            print(f"【模型加载】开始加载新模型，正在释放旧资源...")
            cls.clean()
            
            model = config["model"]
            enable_mmproj = config["enable_mmproj"]
            mmproj = config["mmproj"]
            chat_handler_name = config["chat_handler"]
            device_mode = config.get("device_mode", "GPU")  # 默认使用 GPU 模式
            n_ctx = config["n_ctx"]
            n_gpu_layers = config["n_gpu_layers"]
            vram_limit = config["vram_limit"]
            image_min_tokens = config["image_min_tokens"]
            image_max_tokens = config["image_max_tokens"]
            
            # 新增参数
            n_batch = config.get("n_batch", 2048)
            n_ubatch = config.get("n_ubatch", 0)
            n_threads = config.get("n_threads", 0)
            n_threads_batch = config.get("n_threads_batch", 0)
            enable_thinking = config.get("enable_thinking", False)
            tensor_split_str = config.get("tensor_split", "")
            
            # MTP (Multi-Token Prediction) 模型检测
            # MTP 模型文件名通常包含 "mtp"（如 Qwen3.6-27B-MTP、NEO-IMATRIX-MAX-MTP），
            # 也可能在文件夹名中（例如 Qwen3.5-9B-MTP/Qwen3.5-9B-Q6_K.gguf）
            mtp_keywords = ("mtp", "multitoken", "multi-token", "multi_token")
            is_mtp_model = any(keyword in model.lower() for keyword in mtp_keywords)
            
            if is_mtp_model:
                print(f"【MTP检测】检测到MTP（Multi-Token Prediction）模型：{model}")
                print(f"【MTP提示】MTP模型需llama-cpp-python支持load_mtp/ctx_type参数才能启用推测解码加速")
            else:
                print(f"【MTP检测】非MTP模型，跳过MTP功能：{model}")
            
            # 自动计算高级参数（从UI中移除，改为后台自动调整）
            # Flash Attention：根据GPU类型自动决定
            flash_attention = "Auto"
            # K/Q/V卸载：默认启用（提升GPU性能）
            offload_kqv = True
            # 模型加载模式（llama-cpp-python 0.3.40+ 统一API，替代废弃的 use_mmap/use_mlock）
            # LLAMA_LOAD_MODE_MMAP=1, LLAMA_LOAD_MODE_MLOCK=2, LLAMA_LOAD_MODE_MMAP_MLOCK=3, LLAMA_LOAD_MODE_DIRECT_IO=4
            load_mode = 1  # MMAP（内存映射，默认）
            
            # 根据设备模式调整参数
            if device_mode == "CPU":
                # CPU 模式：忽略 GPU 相关参数，强制使用纯 CPU
                print(f"【设备模式】使用 CPU 模式")
                n_gpu_layers = 0
                vram_limit = -1
            else:
                # GPU 模式：使用用户设置的参数
                print(f"【设备模式】使用 GPU 模式（n_gpu_layers={n_gpu_layers}, vram_limit={vram_limit}GB）")
            
            # 检查是否是Qwen3-VL模型，如果是则强制设置image_min_tokens为1024
            is_qwen3vl = "qwen3-vl" in model.lower() or "qwen3vl" in model.lower()
            if is_qwen3vl and image_min_tokens < 1024:
                print(f"【Qwen3-VL优化】强制设置image_min_tokens为1024（当前：{image_min_tokens}）")
                image_min_tokens = 1024
            if is_qwen3vl and image_max_tokens < image_min_tokens:
                image_max_tokens = image_min_tokens
                print(f"【Qwen3-VL优化】强制设置image_max_tokens为{image_max_tokens}")
            
            # 构建模型路径
            if os.path.isabs(model) and os.path.exists(model):
                model_path = os.path.normpath(model)
            else:
                model_path = os.path.join(folder_paths.models_dir, 'LLM', model)

            # 检查模型路径是否存在
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"模型文件不存在：{model_path}")

            # 结合解析后的完整路径（含文件夹名）再次检测 MTP，
            # 覆盖文件名不含 "mtp"、但所在目录名包含 "mtp" 的情况
            if not is_mtp_model:
                path_for_mtp_check = os.path.dirname(model_path).lower()
                is_mtp_model = any(keyword in path_for_mtp_check for keyword in mtp_keywords)
                if is_mtp_model:
                    print(f"【MTP检测】根据模型路径补充检测到MTP模型：{model_path}")

            # 用户在模型加载节点中的 MTP 手动选项覆盖自动检测结果
            # Auto=沿用名称检测；Enable=强制开启（模型名不含mtp关键字时）；Disable=强制关闭
            mtp_mode = config.get("mtp_mode", "Auto")
            if mtp_mode == "Disable":
                if is_mtp_model:
                    print(f"【MTP检测】用户已手动关闭MTP，即使检测到MTP模型也不启用推测解码：{model_path}")
                is_mtp_model = False
            elif mtp_mode == "Enable":
                print(f"【MTP检测】用户手动强制开启MTP推测解码：{model_path}")
                is_mtp_model = True
            
            # 获取模型格式
            model_ext = os.path.splitext(model)[1].lower()
            if model_ext != ".gguf":
                print(f"【提示】仅支持GGUF格式模型，当前格式：{model_ext}")

            # 构建MMProj路径
            mmproj_path = None
            if enable_mmproj and mmproj and mmproj != "None":
                # 如果已经是绝对路径且存在，直接使用
                if os.path.isabs(mmproj) and os.path.exists(mmproj):
                    mmproj_path = os.path.normpath(mmproj)
                else:
                    # 尝试作为相对路径解析
                    potential_path = os.path.join(folder_paths.models_dir, 'LLM', mmproj)
                    if os.path.exists(potential_path):
                        mmproj_path = os.path.normpath(potential_path)
                    else:
                        # 最后尝试使用 folder_paths.get_full_path
                        full_path = folder_paths.get_full_path("LLM", mmproj)
                        if full_path and os.path.exists(full_path):
                            mmproj_path = os.path.normpath(full_path)
                        else:
                            raise FileNotFoundError(f"MMProj文件不存在：{mmproj}")

            # MTP + 多模态(mmproj) 组合需要 llama-cpp-python 0.4.3+
            # 0.4.3 起上游修复了 MTP 推测解码与 MTMD 图像输入的兼容问题（媒体位置/隐藏态偏移/空结果回滚）
            # 低版本下强制组合会出现输出错乱或空结果，因此直接禁用 MTP 而非让其带着错误运行
            if is_mtp_model and mmproj_path is not None:
                if version.parse(_llama_cpp_version) >= version.parse(MIN_LLAMA_CPP_VERSION):
                    print(f"【MTP优化】llama-cpp-python {_llama_cpp_version} 支持 MTP+多模态组合，保持启用")
                else:
                    print(f"【MTP警告】llama-cpp-python {_llama_cpp_version} 不支持 MTP+多模态组合（需 {MIN_LLAMA_CPP_VERSION}+），已自动禁用 MTP 推测解码，仅使用普通推理")
                    is_mtp_model = False

            # 只有在启用多模态功能时才初始化ChatHandler
            cls.chat_handler = None
            
            # 检测是否为纯文本模型（不需要VL支持的模型）
            model_lower = model.lower()
            is_text_only_model = (
                ("qwen35" in model_lower or "qwen3.5" in model_lower) and 
                "vl" not in model_lower and "vision" not in model_lower and 
                "omni" not in model_lower
            ) or (
                "llama" in model_lower and "vision" not in model_lower and
                "vl" not in model_lower and
                "qwen" not in model_lower and "glm" not in model_lower and
                "minicpm" not in model_lower and "moondream" not in model_lower
            )
            
            # 必须配合mmproj使用的模型列表（Omni/多模态模型，不支持纯文本模式）
            mmproj_required_models = [
                "minicpm-o-4.5",
                "minicpm-o-2.6",
                "qwen2.5-omni",
                "qwen3-omni",
                "qwen3omni",
                "qwen3-audio",
                "qwen3audio",
                "mimo-audio",
                "mimo-omni",
                "gemma-4",
                "gemma4",
                "qwen35",
                "qwen3.5",
                "qwen36",
                "qwen3.6",
                "qwen38",
                "qwen3.8",
                "minicpm-ocr",
                "muse-glimmer",
                "muse_glimmer",
                "muse glimmer",
            ]
            
            # 检查是否需要mmproj
            requires_mmproj = any(model_keyword in model_lower for model_keyword in mmproj_required_models)
            
            if requires_mmproj and not enable_mmproj:
                raise ValueError(
                    f"【模型加载错误】{model} 是Omni/多模态模型，必须配合MMProj模型使用！\n"
                    f"【解决方法】在模型加载节点中启用「enable_mmproj」选项，并选择对应的mmproj模型文件\n"
                    f"【提示】Qwen3.5/Qwen3.6/MiniCPM-O系列是视觉-语言模型，需要mmproj才能正常使用"
                )
            
            # Qwen3系列模型（Qwen3.5、Qwen3.6、Qwen3.8）与 Qwen4 需要特定的ChatHandler来处理消息格式
            # 注意：Qwen35ChatHandler继承自MTMDChatHandler，需要clip_model_path参数
            # 因此只有在启用mmproj时才初始化ChatHandler，纯文本模型跳过初始化
            is_qwen4 = "qwen4" in model_lower
            is_qwen3_model = "qwen35" in model_lower or "qwen3.5" in model_lower or \
                            "qwen36" in model_lower or "qwen3.6" in model_lower or \
                            "qwen38" in model_lower or "qwen3.8" in model_lower or is_qwen4

            # Qwen4 MTP 需要 llama-cpp-python 0.4.11+：
            # 0.4.11 修复了 NextN 与输出嵌入维度不一致时的隐藏态分配与缓冲区越界问题
            # （Qwen4-35B-A3B 嵌入宽度 2048、NextN 宽度 8192），低版本直接禁用 MTP
            if is_qwen4 and is_mtp_model:
                if version.parse(_llama_cpp_version) >= version.parse(MIN_LLAMA_CPP_QWEN4_MTP_VERSION):
                    print(f"【Qwen4-MTP】llama-cpp-python {_llama_cpp_version} 已包含 Qwen4 MTP 隐藏态修复，保持启用")
                else:
                    print(f"【Qwen4-MTP警告】llama-cpp-python {_llama_cpp_version} 低于 {MIN_LLAMA_CPP_QWEN4_MTP_VERSION}，存在隐藏态分配错误/缓冲区越界风险，已自动禁用 MTP 推测解码（建议升级）")
                    is_mtp_model = False
            
            need_chat_handler = enable_mmproj and not is_text_only_model or \
                                (is_qwen3_model and enable_mmproj)
            
            if need_chat_handler:
                # 获取并初始化ChatHandler
                handler_cls = cls.get_chat_handler_cls(chat_handler_name)
                cls.chat_handler = cls.init_chat_handler(handler_cls, mmproj_path, chat_handler_name, image_max_tokens, image_min_tokens, model, video_input=False, enable_thinking=enable_thinking)
                
                # ChatHandler初始化失败时的处理
                if cls.chat_handler is None:
                    if chat_handler_name == "None":
                        print(f"【警告】启用了MMProj但未选择ChatHandler，ChatHandler将为None")
                    elif handler_cls is None:
                        print(f"【警告】无法找到ChatHandler：{chat_handler_name}，ChatHandler将为None")
                    else:
                        print(f"【警告】ChatHandler初始化失败：{chat_handler_name}，ChatHandler将为None")
                        print(f"【提示】模型将以基础模式加载")
                else:
                    print(f"【成功】已启用MMProj并初始化ChatHandler：{type(cls.chat_handler).__name__}")
            else:
                if is_text_only_model:
                    print(f"【提示】{model} 是纯文本模型，跳过ChatHandler初始化")
                else:
                    print(f"【提示】未启用MMProj，ChatHandler为None，模型将以基础模式加载")
            
            # 启用CUDA优化
            enable_cuda_optimizations()
            
            # 加载LLM模型前的智能检查
            print(f"【模型加载】开始加载LLM模型：{model}（上下文：{n_ctx}，GPU层数：{n_gpu_layers}）")

            # 计算推荐的最大GPU层数（仅在 GPU 模式下）
            recommended_gpu_layers = n_gpu_layers
            # 检测是否为Qwen3.5/Qwen3.8/MiMo-VL模型（需要特殊内存优化）
            is_qwen35 = "qwen35" in model_lower or "qwen3.5" in model_lower
            is_qwen38 = "qwen38" in model_lower or "qwen3.8" in model_lower
            is_mimo_vl = "mimo-vl" in model_lower
            if device_mode == "GPU" and (HARDWARE_INFO["has_cuda"] or HARDWARE_INFO["has_rocm"]) and n_gpu_layers > 0:
                gpu_vram = HARDWARE_INFO["gpu_vram_total"]
                gpu_vendor = HARDWARE_INFO["gpu_vendor"]

                if model_ext == ".gguf":
                    mmproj_size_gb = 0
                    if enable_mmproj and mmproj != "None" and mmproj_path:
                        mmproj_size_gb = os.path.getsize(mmproj_path) * 1.55 / (1024 ** 3)

                    # 用户设置的 vram_limit 参与层数计算：-1=不额外限制，否则取设置值与实际显存的较小者
                    calc_vram = gpu_vram if vram_limit == -1 else min(vram_limit, gpu_vram)
                    recommended_gpu_layers = calculate_vram_layers(model_path, calc_vram, mmproj_size_gb)
                    print(f"【VRAM计算】推荐GPU层数={recommended_gpu_layers}（预算{calc_vram}GB）")
                    
                    # Qwen3.5/MiMo-VL/Qwen3.6/Qwen3.8/Qwen4模型特殊内存优化：降低GPU层数以确保推理成功
                    is_qwen35_model = "qwen35" in model_lower or "qwen3.5" in model_lower or \
                                      "mimo-vl" in model_lower
                    is_qwen36_model = "qwen36" in model_lower or "qwen3.6" in model_lower
                    is_qwen38_model = "qwen38" in model_lower or "qwen3.8" in model_lower
                    is_qwen4_model = "qwen4" in model_lower
                    if (is_qwen35_model or is_qwen36_model or is_qwen38_model or is_qwen4_model) and recommended_gpu_layers > 16:
                        original_layers = recommended_gpu_layers
                        recommended_gpu_layers = min(recommended_gpu_layers, 16)
                        model_type = "Qwen4" if is_qwen4_model else ("Qwen3.6" if is_qwen36_model else ("Qwen3.8" if is_qwen38_model else "Qwen3.5"))
                        print(f"【{model_type}优化】降低GPU层数从{original_layers}到{recommended_gpu_layers}以确保推理成功")
            elif device_mode == "CPU":
                print(f"【CPU模式】跳过GPU层数计算")

            # 构建模型参数
            gpu_vendor = HARDWARE_INFO["gpu_vendor"]

            # 根据设备模式和GPU厂商设置加载模式；
            # n_batch/n_threads/n_threads_batch 优先使用模型加载节点按硬件性能计算的值（config传入）
            if device_mode == "CPU":
                n_threads = os.cpu_count() or 8
                n_threads_batch = os.cpu_count() or 8
                load_mode = 1  # MMAP
            elif gpu_vendor == "amd":
                load_mode = 2  # MLOCK（AMD ROCm推荐使用内存锁定避免换页抖动）
            else:
                load_mode = 1  # MMAP
            
            # Qwen3.5模型特殊内存优化：降低n_batch以确保推理成功
            if is_qwen35 and device_mode == "GPU":
                original_batch = n_batch
                n_batch = min(n_batch, 512)
                if original_batch > n_batch:
                    print(f"【Qwen3.5优化】降低n_batch从{original_batch}到{n_batch}以确保推理成功")
                # Qwen3.5模型需要至少4096的上下文长度
                if n_ctx < 4096:
                    print(f"【Qwen3.5优化】提高n_ctx从{n_ctx}到4096以满足模型最小要求")
                    n_ctx = 4096

            # Qwen3.8模型特殊内存优化：降低n_batch并保证足够上下文（原生262k上下文，27B稠密模型）
            if is_qwen38 and device_mode == "GPU":
                original_batch = n_batch
                n_batch = min(n_batch, 512)
                if original_batch > n_batch:
                    print(f"【Qwen3.8优化】降低n_batch从{original_batch}到{n_batch}以确保推理成功")
                # Qwen3.8模型需要至少8192的上下文长度
                if n_ctx < 8192:
                    print(f"【Qwen3.8优化】提高n_ctx从{n_ctx}到8192以满足模型最小要求")
                    n_ctx = 8192

            # Qwen4模型特殊优化（35B-A3B MoE，原生多模态，支持PLE分片）
            if is_qwen4 and device_mode == "GPU":
                original_batch = n_batch
                n_batch = min(n_batch, 512)
                if original_batch > n_batch:
                    print(f"【Qwen4优化】降低n_batch从{original_batch}到{n_batch}以确保推理成功")
                if n_ctx < 8192:
                    print(f"【Qwen4优化】提高n_ctx从{n_ctx}到8192以满足模型最小要求")
                    n_ctx = 8192
                if version.parse(getattr(llama_cpp, "__version__", "0.0.0")) < version.parse(MIN_LLAMA_CPP_QWEN4_VERSION):
                    print(f"【Qwen4提示】当前llama-cpp-python {getattr(llama_cpp, '__version__', '未知')} 低于 {MIN_LLAMA_CPP_QWEN4_VERSION}，Qwen4/PLE分片可能不可用")

            # DeepSeek-V4-Flash模型特殊优化（支持1M上下文长度）
            is_deepseek_v4_flash = "deepseek-v4-flash" in model.lower() or "deepseek_v4_flash" in model.lower()
            if is_deepseek_v4_flash and device_mode == "GPU":
                original_batch = n_batch
                n_batch = min(n_batch, 256)
                if original_batch > n_batch:
                    print(f"【DeepSeek-V4-Flash优化】降低n_batch从{original_batch}到{n_batch}以确保推理成功")
                # DeepSeek-V4-Flash原生支持1M上下文长度，需要足够大的n_ctx
                if n_ctx < 131072:
                    print(f"【DeepSeek-V4-Flash优化】提高n_ctx从{n_ctx}到131072以支持长上下文推理")
                    n_ctx = 131072
            
            # Qwen3.5-MTP模型特殊优化（支持MTP推测解码）
            is_qwen35_mtp = is_qwen35 and ("mtp" in model.lower() or "multitoken" in model.lower())
            if is_qwen35_mtp and device_mode == "GPU":
                # MTP模型需要较大的上下文长度以支持推测解码
                if n_ctx < 32768:
                    print(f"【Qwen3.5-MTP优化】提高n_ctx从{n_ctx}到32768以支持MTP推测解码")
                    n_ctx = 32768
            
            # Qwen3.6-MTP模型特殊优化（支持MTP推测解码）
            is_qwen36 = "qwen36" in model.lower() or "qwen3.6" in model.lower()
            is_qwen36_mtp = is_qwen36 and ("mtp" in model.lower() or "multitoken" in model.lower())
            if is_qwen36_mtp and device_mode == "GPU":
                # MTP模型需要较大的上下文长度以支持推测解码
                if n_ctx < 32768:
                    print(f"【Qwen3.6-MTP优化】提高n_ctx从{n_ctx}到32768以支持MTP推测解码")
                    n_ctx = 32768

            # Qwen3.8-MTP模型特殊优化（支持MTP推测解码）
            is_qwen38_mtp = is_qwen38 and ("mtp" in model.lower() or "multitoken" in model.lower())
            if is_qwen38_mtp and device_mode == "GPU":
                # MTP模型需要较大的上下文长度以支持推测解码
                if n_ctx < 32768:
                    print(f"【Qwen3.8-MTP优化】提高n_ctx从{n_ctx}到32768以支持MTP推测解码")
                    n_ctx = 32768

            llama_kwargs = {
                "model_path": model_path,
                "chat_handler": cls.chat_handler,
                "n_gpu_layers": recommended_gpu_layers if device_mode == "GPU" else 0,
                "n_ctx": n_ctx,
                "n_batch": n_batch,
                "n_ubatch": n_ubatch,
                "verbose": False,
                "n_threads": n_threads,
                "n_threads_batch": n_threads_batch,
                "load_mode": load_mode,
                "offload_kqv": offload_kqv,
                # 上游 0.3.32 建议 ComfyUI 单轮工作流设 0，消除生成结束时的检查点 PCIe I/O 停顿；
                # 多轮对话的滑窗/循环混合注意力模型可调大以启用检查点回滚（前缀复用）
                "ctx_checkpoints": config.get("ctx_checkpoints", 0),
            }

            # 分片 GGUF（Qwen4 等）：外部 PLE n-gram 嵌入表等通过 model_shards 传入
            model_shards = config.get("model_shards") or []
            if model_shards:
                try:
                    llama_sig = inspect.signature(llama_cpp.Llama.__init__)
                    if 'model_shards' in llama_sig.parameters:
                        llama_kwargs["model_shards"] = list(model_shards)
                        print(f"【分片加载】已附加 {len(model_shards)} 个 GGUF 分片：{model_shards}")
                    else:
                        print(f"【分片提示】当前llama-cpp-python不支持model_shards参数（Qwen4/PLE需要 {MIN_LLAMA_CPP_QWEN4_VERSION}+），已忽略")
                except Exception as e:
                    print(f"【分片加载】配置失败: {e}")

            # Qwen3.5/Qwen3.6/Qwen3.8/Qwen4模型需要设置chat_format为qwen以确保消息格式正确
            # 当ChatHandler为None时，使用chat_format参数指定消息格式
            is_qwen35_model = "qwen35" in model.lower() or "qwen3.5" in model.lower()
            is_qwen36_model = "qwen36" in model.lower() or "qwen3.6" in model.lower()
            is_qwen38_model = "qwen38" in model.lower() or "qwen3.8" in model.lower()
            if (is_qwen35_model or is_qwen36_model or is_qwen38_model or is_qwen4) and cls.chat_handler is None:
                try:
                    llama_sig = inspect.signature(llama_cpp.Llama.__init__)
                    if 'chat_format' in llama_sig.parameters:
                        llama_kwargs["chat_format"] = "qwen"
                        print(f"【Qwen3.5/3.6/3.8/Qwen4优化】已设置chat_format=qwen")
                    else:
                        print(f"【Qwen3.5/3.6/3.8/Qwen4优化】当前llama-cpp-python版本不支持chat_format参数")
                except Exception as e:
                    print(f"【Qwen3.5/3.6/3.8优化】设置chat_format失败: {e}")

            # Flash Attention 配置（llama-cpp-python 0.3.46+ 使用 flash_attn_type 参数）
            # llama.cpp 内置 FlashAttention 内核，与 flash_attn/flash_attn_3 等 PyTorch 包无关，
            # 无需安装额外依赖；Auto 不传参，交由上游默认的 LLAMA_FLASH_ATTN_TYPE_AUTO(-1) 按硬件决定
            if device_mode == "GPU":
                attention_type = config.get("attention_type", "Auto")
                try:
                    llama_sig = inspect.signature(llama_cpp.Llama.__init__)
                    if 'flash_attn_type' in llama_sig.parameters:
                        if attention_type == "Flash" and gpu_vendor == "nvidia":
                            # LLAMA_FLASH_ATTN_TYPE_ENABLED = 1
                            llama_kwargs["flash_attn_type"] = 1
                            print(f"【Flash Attention】已启用llama.cpp内置FlashAttention（用户指定Flash模式）")
                        elif attention_type == "Standard":
                            # LLAMA_FLASH_ATTN_TYPE_DISABLED = 0
                            llama_kwargs["flash_attn_type"] = 0
                            print(f"【Flash Attention】已禁用FlashAttention（用户指定Standard模式）")
                except Exception as e:
                    print(f"【Flash Attention】配置失败: {e}")

            # Tensor Split配置（多GPU支持，仅在用户显式指定时生效）
            if tensor_split_str and device_mode == "GPU":
                try:
                    tensor_split = [float(x.strip()) for x in tensor_split_str.split(',')]
                    llama_sig = inspect.signature(llama_cpp.Llama.__init__)
                    if 'tensor_split' in llama_sig.parameters:
                        llama_kwargs["tensor_split"] = tensor_split
                        print(f"【Tensor Split】已设置tensor_split={tensor_split}")
                    else:
                        print(f"【Tensor Split】当前llama-cpp-python版本不支持tensor_split参数，跳过")
                except ValueError:
                    print(f"【Tensor Split】tensor_split格式错误，应为逗号分隔的数字，如：0.5,0.5")

            # MTP (Multi-Token Prediction) 推测解码配置
            # 需要 llama-cpp-python（JamePeng fork）提供的 load_mtp / ctx_type / n_outputs_max 参数，
            # MTP 通过模型内置的多令牌预测头实现推测解码，可将解码吞吐提升约 1.4-1.7 倍。
            # 注意：MTP 上下文与普通上下文是互斥的，因此必须同时设置 ctx_type=LLAMA_CONTEXT_TYPE_MTP
            # 以及 n_outputs_max_per_seq（草稿深度 + 1），仅设置 load_mtp=True 不足以启用加速。
            if is_mtp_model and device_mode == "GPU":
                try:
                    llama_sig = inspect.signature(llama_cpp.Llama.__init__)
                    mtp_configured = False

                    # 1) 加载 MTP 预测头层
                    if 'load_mtp' in llama_sig.parameters:
                        llama_kwargs["load_mtp"] = True
                        mtp_configured = True
                        print(f"【MTP优化】已设置 load_mtp=True（加载MTP预测头）")
                    else:
                        print(f"【MTP优化】当前llama-cpp-python不支持load_mtp参数，跳过MTP")

                    # 2) 设置 MTP 上下文类型（LLAMA_CONTEXT_TYPE_MTP = 1）
                    if mtp_configured and 'ctx_type' in llama_sig.parameters:
                        mtp_ctx_type = _get_llama_enum_value(
                            "llama_context_type", "LLAMA_CONTEXT_TYPE_MTP", 1
                        )
                        llama_kwargs["ctx_type"] = mtp_ctx_type
                        print(f"【MTP优化】已设置 ctx_type={mtp_ctx_type}（LLAMA_CONTEXT_TYPE_MTP）")
                    elif mtp_configured:
                        print(f"【MTP优化】当前llama-cpp-python不支持ctx_type参数，MTP可能无法生效")

                    # 3) 设置多输出物理批次大小以支持多令牌推测解码
                    #    n_outputs_max_per_seq = 草稿深度 + 1（草稿深度2 -> 3）
                    #    n_outputs_max = n_outputs_max_per_seq（单序列推理）
                    if mtp_configured and 'n_outputs_max_per_seq' in llama_sig.parameters:
                        mtp_draft_depth = 2  # 默认草稿深度2，平衡速度与接受率
                        mtp_outputs_per_seq = mtp_draft_depth + 1
                        llama_kwargs["n_outputs_max_per_seq"] = mtp_outputs_per_seq
                        if 'n_outputs_max' in llama_sig.parameters:
                            llama_kwargs["n_outputs_max"] = mtp_outputs_per_seq
                        print(f"【MTP优化】已设置 n_outputs_max_per_seq={mtp_outputs_per_seq}，"
                              f"n_outputs_max={mtp_outputs_per_seq}（草稿深度{mtp_draft_depth}）")
                    elif mtp_configured:
                        print(f"【MTP优化】当前llama-cpp-python不支持n_outputs_max_per_seq参数")

                    # 4) MTP 需为草稿头额外分配显存，启用 KV Cache 量化（Q8_0）以缓解显存压力
                    if mtp_configured and 'type_k' in llama_sig.parameters and 'type_v' in llama_sig.parameters:
                        kv_type = _get_llama_enum_value(
                            "llama_ftype", "LLAMA_FTYPE_MOSTLY_Q8_0", None
                        )
                        if kv_type is not None:
                            llama_kwargs["type_k"] = kv_type
                            llama_kwargs["type_v"] = kv_type
                            print(f"【MTP优化】已设置 type_k/type_v=Q8_0（KV Cache量化，节省显存）")
                        else:
                            print(f"【MTP优化】未找到Q8_0枚举值，跳过KV Cache量化")
                    elif mtp_configured:
                        print(f"【MTP优化】当前llama-cpp-python不支持type_k/type_v参数，跳过KV Cache量化")

                except Exception as e:
                    print(f"【MTP优化】MTP配置失败: {e}，跳过MTP优化")

            # 打印优化参数
            if device_mode == "CPU":
                print(f"【CPU模式】n_threads={n_threads}, n_batch={n_batch}")
            elif gpu_vendor == "amd":
                print(f"【AMD ROCm】GPU层数={recommended_gpu_layers}, n_batch={n_batch}")
            else:
                print(f"【NVIDIA CUDA】GPU层数={recommended_gpu_layers}, n_batch={n_batch}")
            
            # 尝试加载模型，失败时提供降级策略
            try:
                # 直接加载模型
                print(f"【模型加载】正在加载模型...")
                cls.llm = Llama(**llama_kwargs)

                # 确保chat_handler被正确设置到Llama对象
                if hasattr(cls.llm, 'chat_handler'):
                    if cls.chat_handler is not None and cls.llm.chat_handler is None:
                        cls.llm.chat_handler = cls.chat_handler
                        print(f"【模型加载】已设置chat_handler")
                else:
                    print(f"【模型加载】Llama对象不支持chat_handler属性")

                # 显示模型加载详细信息
                handler_name = type(cls.chat_handler).__name__ if cls.chat_handler else 'None'
                mmproj_status = "已启用" if enable_mmproj and mmproj != "None" else "未启用"
                gpu_info = f", GPU层数={recommended_gpu_layers}" if device_mode == "GPU" else ""
                print(f"【模型加载】✅ 成功！路径：{model_path}，格式：{model_ext}，上下文：{n_ctx}，设备：{device_mode}{gpu_info}，ChatHandler：{handler_name}，MMProj：{mmproj_status}，n_batch={n_batch}")

                # 提前初始化 MTMD 上下文，使 is_support_vision/is_support_audio/is_support_video
                # 能力标志在首次推理前即为准确值（Omni 模型原生音频输入判定依赖该标志）
                cls._probe_mtmd_capabilities()

                # MTP 诊断：打印 NextN 隐藏态宽度，便于确认维度是否匹配（0.4.11+）
                if is_mtp_model and device_mode == "GPU" and hasattr(cls.llm, "n_embd_nextn"):
                    try:
                        print(f"【MTP诊断】嵌入宽度={cls.llm.n_embd()}，NextN宽度={cls.llm.n_embd_nextn()}")
                    except Exception as e:
                        print(f"【MTP诊断】读取宽度失败（忽略）: {e}")

                # 禁用模型缓存
                # MODEL_CACHE[cache_key] = cls.llm
                # print(f"【模型缓存】已缓存模型：{model_path}")
            except Exception as e:
                error_msg = str(e)

                # 分析错误类型，提供针对性建议
                if "out of memory" in error_msg.lower() or "oom" in error_msg.lower():
                    print(f"【显存错误】{error_msg}")
                    print(f"【建议】降低n_gpu_layers({recommended_gpu_layers})或n_ctx({n_ctx})，或使用更小模型")
                    print(f"【尝试降级】使用纯CPU模式加载...")
                    llama_kwargs["n_gpu_layers"] = 0

                    try:
                        # 直接加载模型（降级模式）
                        print(f"【模型加载】正在以CPU模式加载...")
                        cls.llm = Llama(**llama_kwargs)

                        # 确保chat_handler被正确设置到Llama对象
                        if hasattr(cls.llm, 'chat_handler'):
                            if cls.chat_handler is not None and cls.llm.chat_handler is None:
                                cls.llm.chat_handler = cls.chat_handler
                                print(f"【模型加载】(CPU) 已设置chat_handler")

                        # 显示CPU模式模型加载详细信息
                        handler_name = type(cls.chat_handler).__name__ if cls.chat_handler else 'None'
                        mmproj_status = "已启用" if enable_mmproj and mmproj != "None" else "未启用"
                        print(f"【模型加载】✅ CPU模式成功！路径：{model_path}，格式：{model_ext}，上下文：{n_ctx}，ChatHandler：{handler_name}，MMProj：{mmproj_status}，n_batch={n_batch}")
                        print(f"【提示】CPU模式推理速度较慢，建议使用更小的模型")

                        cls._probe_mtmd_capabilities()

                        # 禁用模型缓存
                        # MODEL_CACHE[cache_key] = cls.llm
                        # print(f"【模型缓存】已缓存CPU模式模型：{model_path}")
                    except Exception as fallback_e:
                        raise RuntimeError(f"【错误】加载LLM模型失败（包括降级尝试）：{fallback_e}") from fallback_e
                else:
                    # 其他类型错误
                    raise RuntimeError(f"【错误】加载LLM模型失败：{e}") from e
            
            cls.current_config = config
            cls.model_path = model_path
            cls.model_name = model
        except Exception as e:
            print(f"【错误】加载模型失败：{e}")
            raise


# -------------------------- CUDA 优化 --------------------------
def enable_cuda_optimizations():
    if torch.cuda.is_available():
        try:
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
        except:
            pass


# -------------------------- 音频处理函数 --------------------------
def convert_audio_to_wav_bytes(audio: Dict) -> Optional[bytes]:
    try:
        import io
        import wave

        waveform = audio.get("waveform")
        sample_rate = audio.get("sample_rate", 16000)

        if waveform is None:
            return None

        if isinstance(waveform, torch.Tensor):
            if waveform.is_cuda:
                waveform = waveform.detach().contiguous().to("cpu", non_blocking=True)
            waveform = waveform.numpy()
        elif hasattr(waveform, 'numpy'):
            waveform = waveform.numpy()

        if len(waveform.shape) > 1:
            waveform = waveform.squeeze()

        waveform = np.asarray(waveform, dtype=np.float32)
        waveform = np.clip(waveform * 32767, -32768, 32767).astype(np.int16)

        buffer = io.BytesIO()
        with wave.open(buffer, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(waveform.tobytes())

        buffer.seek(0)
        return buffer.read()
    except:
        return None


def stream_audio_processing(audio: Dict, chunk_size: int = 1024) -> Optional[bytes]:
    try:
        import io
        import wave

        waveform = audio.get("waveform")
        sample_rate = audio.get("sample_rate", 16000)

        if waveform is None:
            return None

        if isinstance(waveform, torch.Tensor):
            if waveform.is_cuda:
                waveform = waveform.cpu()
            waveform = waveform.numpy()

        if len(waveform.shape) > 1:
            waveform = waveform.squeeze()

        buffer = io.BytesIO()
        with wave.open(buffer, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)

            total_samples = len(waveform)
            for i in range(0, total_samples, chunk_size):
                chunk = waveform[i:i+chunk_size]
                chunk = np.clip(chunk * 32767, -32768, 32767).astype(np.int16)
                wf.writeframes(chunk.tobytes())

        buffer.seek(0)
        return buffer.read()
    except:
        return None


def convert_audio_to_format(audio: Dict, format: str = "wav") -> Optional[bytes]:
    try:
        import io
        import numpy as np

        waveform = audio.get("waveform")
        sample_rate = audio.get("sample_rate", 16000)

        if waveform is None:
            return None

        if isinstance(waveform, torch.Tensor):
            if waveform.is_cuda:
                waveform = waveform.cpu()
            waveform = waveform.numpy()

        if len(waveform.shape) > 1:
            waveform = waveform.squeeze()

        buffer = io.BytesIO()

        if format.lower() == "wav":
            import wave
            with wave.open(buffer, 'wb') as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                waveform = np.clip(waveform * 32767, -32768, 32767).astype(np.int16)
                wf.writeframes(waveform.tobytes())
        else:
            sf.write(buffer, waveform, sample_rate, format=format.lower())

        buffer.seek(0)
        return buffer.read()
    except:
        return None


def create_audio_data_uri(audio_bytes: bytes, format: str = "wav") -> Optional[str]:
    try:
        audio_base64 = base64.b64encode(audio_bytes).decode('utf-8')
        return f"data:audio/{format};base64,{audio_base64}"
    except:
        return None


# -------------------------- 基础推理引擎 --------------------------
class BaseInferenceEngine:
    def __init__(self, model_info: Dict):
        self.model_info = model_info
        self.model_type = model_info.get("type", "vl")
        self.model_subtype = model_info.get("subtype", "default")
        self.supports_audio = model_info.get("supports_audio", False)
        self.supports_vision = model_info.get("supports_vision", True)
        self._cache_manager = None
        self._memory_threshold = 0.85

    @property
    def cache_manager(self):
        if self._cache_manager is None:
            class SimpleCacheManager:
                def __init__(self):
                    self._image_cache = {}
                    self._audio_cache = {}
                def clear_all(self):
                    self._image_cache.clear()
                    self._audio_cache.clear()
                def cache_image(self, key, value):
                    self._image_cache[key] = value
                def cache_audio(self, key, value):
                    self._audio_cache[key] = value
            self._cache_manager = SimpleCacheManager()
        return self._cache_manager

    @property
    def _image_cache(self):
        return self.cache_manager._image_cache

    @property
    def _audio_cache(self):
        return self.cache_manager._audio_cache

    def build_messages(self, system_prompt: str, user_content: Union[str, List],
                       history: List[Dict] = None) -> List[Dict]:
        messages = []
        if system_prompt and system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt})
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user_content})
        return messages

    def process_images_to_content(self, images: torch.Tensor, max_size: int,
                                  preset_prompt: str = "") -> List[Dict]:
        content = []
        if preset_prompt:
            content.append({"type": "text", "text": preset_prompt})

        if images is not None:
            if len(images.shape) == 3:
                images = images.unsqueeze(0)

            for i in range(images.shape[0]):
                img = images[i].cpu().numpy()
                img_np = scale_image(img, max_size)
                img_base64 = image2base64(img_np)
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{img_base64}"}
                })

        return content

    def _generate_image_cache_key(self, image_tensor: torch.Tensor, max_size: int) -> str:
        import hashlib
        try:
            img_shape = tuple(image_tensor.shape)
            img_mean = image_tensor.mean().item()
            hash_input = f"{img_shape}_{img_mean:.2f}_{max_size}"
            return hashlib.md5(hash_input.encode('utf-8')).hexdigest()
        except:
            import time
            return f"fallback_{int(time.time() * 1000)}_{max_size}"

    def process_audio_to_content(self, audio: Dict, model_subtype: str = "default",
                                 audio_format: str = "wav") -> Optional[Dict]:
        if audio is None:
            return None

        try:
            if model_subtype in ["qwen35", "qwen25_omni"]:
                return None

            audio_bytes = convert_audio_to_format(audio, audio_format)
            if audio_bytes is None:
                return None

            audio_uri = create_audio_data_uri(audio_bytes, audio_format)
            if audio_uri is None:
                return None

            if model_subtype == "minicpm_o":
                audio_content = {"type": "audio", "audio": audio_uri}
            else:
                audio_content = {"type": "audio_url", "audio_url": {"url": audio_uri}}

            return audio_content
        except:
            return None

    def create_chat_completion(self, llm, messages: List[Dict], params: Dict) -> Dict:
        try:
            stop_words = params.get("stop", ["</s>", "<|im_end|>"])
            completion_params = {
                "messages": messages,
                "max_tokens": params.get("max_tokens", 512),
                "temperature": params.get("temperature", 0.7),
                "top_k": params.get("top_k", 40),
                "top_p": params.get("top_p", 0.9),
                "min_p": params.get("min_p", 0.05),
                "repeat_penalty": params.get("repeat_penalty", 1.0),
                "frequency_penalty": params.get("frequency_penalty", 0.0),
                "stream": False,
                "stop": stop_words
            }

            if "seed" in params:
                completion_params["seed"] = params["seed"]

            # 添加推理预算控制参数（支持Qwen3.5-Thinking等模型的thinking模式）
            reasoning_budget = params.get("reasoning_budget", -1)
            if reasoning_budget != -1:
                completion_params["reasoning_budget"] = reasoning_budget
                print(f"【推理预算】设置 reasoning_budget={reasoning_budget}")

            # 推理控制高级参数（llama-cpp-python 0.3.40+）
            # reasoning_start_in_prompt: 在prompt中注入思考开始标记（反推/打标场景推荐）
            _start_in_prompt = params.get("reasoning_start_in_prompt", "")
            if _start_in_prompt:
                completion_params["reasoning_start_in_prompt"] = _start_in_prompt
                print(f"【推理控制】设置 reasoning_start_in_prompt={_start_in_prompt!r}")
            # reasoning_start: 自定义思考开始标记
            _start = params.get("reasoning_start", "")
            if _start:
                completion_params["reasoning_start"] = _start
            # reasoning_end: 自定义思考结束标记
            _end = params.get("reasoning_end", "")
            if _end:
                completion_params["reasoning_end"] = _end
            # reasoning_budget_message: 预算耗尽时的提示语
            _budget_msg = params.get("reasoning_budget_message", "")
            if _budget_msg:
                completion_params["reasoning_budget_message"] = _budget_msg
            # reasoning_start_max_tokens: 思考开始区域最大token数
            _start_max = params.get("reasoning_start_max_tokens", 0)
            if _start_max > 0:
                completion_params["reasoning_start_max_tokens"] = _start_max

            # 添加present_penalty参数（注意：llama-cpp-python使用present_penalty而非presence_penalty）
            if "presence_penalty" in params:
                completion_params["present_penalty"] = params["presence_penalty"]

            # 添加typical_p参数
            if "typical_p" in params:
                completion_params["typical_p"] = params["typical_p"]

            # 添加mirostat参数
            if "mirostat_mode" in params:
                completion_params["mirostat_mode"] = params["mirostat_mode"]
                if "mirostat_eta" in params:
                    completion_params["mirostat_eta"] = params["mirostat_eta"]
                if "mirostat_tau" in params:
                    completion_params["mirostat_tau"] = params["mirostat_tau"]

            # 结构化输出：可选 JSON Schema，转为 LlamaGrammar（GBNF）约束生成
            json_schema_text = str(params.get("json_schema", "") or "").strip()
            if json_schema_text:
                completion_params["grammar"] = llama_cpp.LlamaGrammar.from_json_schema(json_schema_text)
                print(f"【结构化输出】已启用 JSON Schema grammar 约束（{len(json_schema_text)} 字符）")

            # 监听 ComfyUI 中断信号：用户取消时调用 llama.abort() 立即终止本轮生成，
            # 避免最长等待满 timeout 才响应取消（abort 状态由上游在每次请求开始时自动清除）
            abort_stop = threading.Event()

            def _watch_interrupt():
                while not abort_stop.wait(0.1):
                    if mm.processing_interrupted():
                        llm.abort()
                        return

            watcher = threading.Thread(target=_watch_interrupt, daemon=True)
            watcher.start()
            try:
                output = llm.create_chat_completion(**completion_params)
            finally:
                abort_stop.set()
                watcher.join(timeout=1.0)
        except Exception as e:
            print(f"【API调用错误】{e}")
            raise
        mm.throw_exception_if_processing_interrupted()
        return output

    def get_generation_params(self, perf_level: str = "balanced",
                              video_input: bool = False,
                              text_input: bool = True) -> Dict:
        """获取生成参数"""
        if perf_level == "quality":
            return {
                "max_tokens": 2048,
                "temperature": 0.7,
                "top_k": 40,
                "top_p": 0.9,
                "min_p": 0.05,
                "repeat_penalty": 1.0,
                "frequency_penalty": 0.0,
            }
        elif perf_level == "speed":
            return {
                "max_tokens": 512,
                "temperature": 0.8,
                "top_k": 30,
                "top_p": 0.9,
                "min_p": 0.05,
                "repeat_penalty": 1.0,
                "frequency_penalty": 0.0,
            }
        else:
            return {
                "max_tokens": 1024,
                "temperature": 0.7,
                "top_k": 40,
                "top_p": 0.9,
                "min_p": 0.05,
                "repeat_penalty": 1.0,
                "frequency_penalty": 0.0,
            }

    def cleanup(self):
        try:
            self.cache_manager.clear_all()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except:
            pass


class InferenceEngineFactory:
    """推理引擎工厂"""

    @staticmethod
    def create_engine(model_info: Dict) -> BaseInferenceEngine:
        """
        创建推理引擎实例
        
        Args:
            model_info: 模型信息字典，包含模型路径、设备模式等配置
            
        Returns:
            BaseInferenceEngine: 推理引擎实例
        """
        # 可以根据模型类型、设备模式等参数创建不同的推理引擎
        # 目前返回基础推理引擎，未来可扩展为多种引擎实现
        return BaseInferenceEngine(model_info)


def clear_all_caches():
    """清理系统中的所有缓存"""
    print("【缓存清理】开始清理系统缓存...")
    
    # 清理Python内存
    collected = gc.collect()
    print(f"【缓存清理】Python垃圾回收: 清理了 {collected} 个对象")
    
    # 清理PyTorch缓存
    if mm is not None:
        try:
            mm.soft_empty_cache()
            print("【缓存清理】PyTorch缓存清理完成")
        except Exception as e:
            print(f"【缓存清理】PyTorch缓存清理失败: {e}")
    
    # 清理LLM模型缓存
    try:
        LLAMA_CPP_STORAGE.clean(all=True)
        print("【缓存清理】LLM模型缓存清理完成")
    except Exception as e:
        print(f"【缓存清理】LLM模型缓存清理失败: {e}")
    
    print("【缓存清理】系统缓存清理完成")
