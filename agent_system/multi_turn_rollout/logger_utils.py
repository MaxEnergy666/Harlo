# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import os
from pathlib import Path
from logging.handlers import RotatingFileHandler
from typing import Optional
from datetime import datetime

# 全局变量：存储每个日志目录对应的时间戳，确保同一目录下的所有logger使用相同的时间戳文件夹
_log_dir_timestamps = {}


class LevelFilter(logging.Filter):
    """日志级别过滤器，只允许特定级别的日志通过"""
    def __init__(self, min_level, max_level=None):
        super().__init__()
        self.min_level = min_level
        self.max_level = max_level if max_level is not None else logging.CRITICAL
    
    def filter(self, record):
        return self.min_level <= record.levelno <= self.max_level


def setup_level_logger(
    logger_name: str = "rollout_logger",
    log_dir: str = "./logs",
    console_level: int = logging.INFO,
    enable_console: bool = True,
    use_timestamp_subdir: bool = True,
) -> logging.Logger:
    """
    设置分级日志记录器，不同级别的日志保存到不同的文件中。
    
    Parameters:
        logger_name (str): 日志记录器名称，默认为 "rollout_logger"
        log_dir (str): 日志文件保存目录，默认为 "./logs"
        console_level (int): 控制台输出日志级别，默认为 INFO
        enable_console (bool): 是否启用控制台输出，默认为 True
        use_timestamp_subdir (bool): 是否在日志目录下创建时间戳子文件夹，默认为 True
    
    Returns:
        logging.Logger: 配置好的日志记录器
    
    日志文件说明：
        - DEBUG: log_dir/[timestamp]/debug.log
        - INFO: log_dir/[timestamp]/info.log
        - WARNING: log_dir/[timestamp]/warning.log
        - ERROR: log_dir/[timestamp]/error.log
        - CRITICAL: log_dir/[timestamp]/critical.log
        
        如果 use_timestamp_subdir=True，会在 log_dir 下创建格式为 YYYY-MM-DD_HH-MM-SS 的时间戳子文件夹。
        注意：同一日志目录下的所有logger会共享同一个时间戳文件夹，确保同一启动会话的所有日志保存在同一目录中。
    """
    # 创建日志目录
    base_log_path = Path(log_dir)
    base_log_path.mkdir(parents=True, exist_ok=True)
    
    # 如果需要使用时间戳子文件夹，创建时间戳目录
    # 使用全局变量确保同一日志目录下的所有logger共享同一个时间戳文件夹
    if use_timestamp_subdir:
        # 将路径标准化为绝对路径，确保不同形式的路径（如相对路径和绝对路径）能正确匹配
        normalized_log_dir = str(base_log_path.resolve())
        
        # 如果该日志目录还没有时间戳，生成一个新的
        if normalized_log_dir not in _log_dir_timestamps:
            _log_dir_timestamps[normalized_log_dir] = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        
        # 使用已存在的时间戳（或刚生成的时间戳）
        timestamp = _log_dir_timestamps[normalized_log_dir]
        log_path = base_log_path / timestamp
    else:
        log_path = base_log_path
    
    log_path.mkdir(parents=True, exist_ok=True)
    
    # 获取或创建日志记录器
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.DEBUG)  # 记录器本身设置为最低级别，由各个handler控制具体级别
    
    # 清除已有的处理器（避免重复添加）
    logger.handlers.clear()
    
    # 日志格式
    detailed_formatter = logging.Formatter(
        fmt='%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    simple_formatter = logging.Formatter(
        fmt='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # 为每个日志级别创建单独的文件处理器
    # 使用 RotatingFileHandler 限制单个文件大小（10MB），最多保留5个备份
    file_handlers = {
        'DEBUG': RotatingFileHandler(
            filename=str(log_path / 'debug.log'),
            maxBytes=10 * 1024 * 1024,  # 10MB
            backupCount=5,
            encoding='utf-8'
        ),
        'INFO': RotatingFileHandler(
            filename=str(log_path / 'info.log'),
            maxBytes=10 * 1024 * 1024,
            backupCount=5,
            encoding='utf-8'
        ),
        'WARNING': RotatingFileHandler(
            filename=str(log_path / 'warning.log'),
            maxBytes=10 * 1024 * 1024,
            backupCount=5,
            encoding='utf-8'
        ),
        'ERROR': RotatingFileHandler(
            filename=str(log_path / 'error.log'),
            maxBytes=10 * 1024 * 1024,
            backupCount=5,
            encoding='utf-8'
        ),
        'CRITICAL': RotatingFileHandler(
            filename=str(log_path / 'critical.log'),
            maxBytes=10 * 1024 * 1024,
            backupCount=5,
            encoding='utf-8'
        ),
    }
    
    # 配置每个文件处理器
    level_map = {
        'DEBUG': logging.DEBUG,
        'INFO': logging.INFO,
        'WARNING': logging.WARNING,
        'ERROR': logging.ERROR,
        'CRITICAL': logging.CRITICAL,
    }
    
    # DEBUG级别文件：只记录DEBUG级别的日志
    file_handlers['DEBUG'].setLevel(logging.DEBUG)
    file_handlers['DEBUG'].addFilter(LevelFilter(logging.DEBUG, logging.DEBUG))
    file_handlers['DEBUG'].setFormatter(detailed_formatter)
    logger.addHandler(file_handlers['DEBUG'])
    
    # INFO级别文件：记录INFO及以上的日志（INFO, WARNING, ERROR, CRITICAL）
    file_handlers['INFO'].setLevel(logging.INFO)
    file_handlers['INFO'].addFilter(LevelFilter(logging.INFO, logging.CRITICAL))
    file_handlers['INFO'].setFormatter(detailed_formatter)
    logger.addHandler(file_handlers['INFO'])
    
    # WARNING级别文件：记录WARNING及以上的日志（WARNING, ERROR, CRITICAL）
    file_handlers['WARNING'].setLevel(logging.WARNING)
    file_handlers['WARNING'].addFilter(LevelFilter(logging.WARNING, logging.CRITICAL))
    file_handlers['WARNING'].setFormatter(detailed_formatter)
    logger.addHandler(file_handlers['WARNING'])
    
    # ERROR级别文件：记录ERROR及以上的日志（ERROR, CRITICAL）
    file_handlers['ERROR'].setLevel(logging.ERROR)
    file_handlers['ERROR'].addFilter(LevelFilter(logging.ERROR, logging.CRITICAL))
    file_handlers['ERROR'].setFormatter(detailed_formatter)
    logger.addHandler(file_handlers['ERROR'])
    
    # CRITICAL级别文件：只记录CRITICAL级别的日志
    file_handlers['CRITICAL'].setLevel(logging.CRITICAL)
    file_handlers['CRITICAL'].addFilter(LevelFilter(logging.CRITICAL, logging.CRITICAL))
    file_handlers['CRITICAL'].setFormatter(detailed_formatter)
    logger.addHandler(file_handlers['CRITICAL'])
    
    # 控制台处理器（可选）
    if enable_console:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(console_level)
        console_handler.setFormatter(simple_formatter)
        logger.addHandler(console_handler)
    
    # 防止日志传播到根记录器
    logger.propagate = False
    
    return logger


def get_logger(logger_name: str = "rollout_logger", use_timestamp_subdir: bool = True) -> logging.Logger:
    """
    获取已存在的日志记录器，如果不存在则创建一个默认的。
    
    Parameters:
        logger_name (str): 日志记录器名称，默认为 "rollout_logger"
        use_timestamp_subdir (bool): 是否在日志目录下创建时间戳子文件夹，默认为 True
    
    Returns:
        logging.Logger: 日志记录器
    """
    logger = logging.getLogger(logger_name)
    # 如果记录器还没有处理器，创建一个默认的
    if not logger.handlers:
        return setup_level_logger(logger_name=logger_name, use_timestamp_subdir=use_timestamp_subdir)
    return logger