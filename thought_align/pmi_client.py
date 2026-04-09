#!/usr/bin/env python3
"""
PMI 计算客户端

用于与 PMI 服务通信，发送计算请求
"""

import os
import json
import time
from typing import Dict, List, Optional, Tuple
import requests


class PMIClient:
    """PMI 计算客户端"""
    
    def __init__(self, server_url: str = None, timeout: int = 30):
        """
        初始化 PMI 客户端
        
        Args:
            server_url: PMI 服务地址，默认从环境变量 PMI_SERVER_URL 获取
            timeout: 请求超时时间（秒）
        """
        self.server_url = server_url or os.environ.get('PMI_SERVER_URL', 'http://localhost:8080')
        self.timeout = timeout
        
        # 移除末尾的斜杠
        self.server_url = self.server_url.rstrip('/')
        
        print(f"[PMI Client] Initialized with server: {self.server_url}")
    
    def health_check(self) -> bool:
        """
        检查服务健康状态
        
        Returns:
            bool: 服务是否健康
        """
        try:
            response = requests.get(
                f"{self.server_url}/health",
                timeout=self.timeout
            )
            if response.status_code == 200:
                data = response.json()
                return data.get('status') == 'healthy'
            return False
        except Exception as e:
            print(f"[PMI Client] Health check failed: {e}")
            return False
    
    def calculate_pmi(
        self,
        planner_input: str,
        planner_output: str,
        executor_input: str,
        executor_output: str = ""
    ) -> Dict[str, float]:
        """
        计算单条数据的 pMI
        
        Args:
            planner_input: Planner 输入
            planner_output: Planner 输出
            executor_input: Executor 输入
            executor_output: Executor 输出（可选）
            
        Returns:
            {
                'pmi_after': float,
                'pmi_before': float,
                'pmi_diff': float,
                'success': bool
            }
        """
        try:
            payload = {
                'planner_input': planner_input,
                'planner_output': planner_output,
                'executor_input': executor_input,
                'executor_output': executor_output
            }
            
            response = requests.post(
                f"{self.server_url}/calculate_pmi",
                json=payload,
                timeout=self.timeout
            )
            
            if response.status_code == 200:
                result = response.json()
                if result.get('success'):
                    return {
                        'pmi_after': result['pmi_after'],
                        'pmi_before': result['pmi_before'],
                        'pmi_diff': result['pmi_diff'],
                        'success': True
                    }
                else:
                    print(f"[PMI Client] Server returned error: {result.get('error')}")
                    return {'pmi_after': 0.0, 'pmi_before': 0.0, 'pmi_diff': 0.0, 'success': False}
            else:
                print(f"[PMI Client] HTTP error {response.status_code}: {response.text}")
                return {'pmi_after': 0.0, 'pmi_before': 0.0, 'pmi_diff': 0.0, 'success': False}
                
        except Exception as e:
            print(f"[PMI Client] Error calculating pMI: {e}")
            return {'pmi_after': 0.0, 'pmi_before': 0.0, 'pmi_diff': 0.0, 'success': False}
    
    def batch_calculate_pmi(
        self,
        items: List[Dict[str, str]]
    ) -> List[Dict[str, float]]:
        """
        批量计算 pMI
        
        Args:
            items: 列表，每个元素包含 planner_input, planner_output, executor_input, executor_output
            
        Returns:
            结果列表，每个元素包含 pmi_after, pmi_before, pmi_diff, success
        """
        try:
            payload = {'items': items}
            
            response = requests.post(
                f"{self.server_url}/batch_calculate_pmi",
                json=payload,
                timeout=self.timeout * len(items)  # 批量请求增加超时时间
            )
            
            if response.status_code == 200:
                result = response.json()
                if result.get('success'):
                    return result['results']
                else:
                    print(f"[PMI Client] Server returned error: {result.get('error')}")
                    return [{'pmi_after': 0.0, 'pmi_before': 0.0, 'pmi_diff': 0.0, 'success': False}] * len(items)
            else:
                print(f"[PMI Client] HTTP error {response.status_code}: {response.text}")
                return [{'pmi_after': 0.0, 'pmi_before': 0.0, 'pmi_diff': 0.0, 'success': False}] * len(items)
                
        except Exception as e:
            print(f"[PMI Client] Error in batch calculation: {e}")
            return [{'pmi_after': 0.0, 'pmi_before': 0.0, 'pmi_diff': 0.0, 'success': False}] * len(items)


# 全局客户端实例（延迟初始化）
_pmi_client = None


def get_pmi_client() -> PMIClient:
    """获取全局 PMI 客户端实例"""
    global _pmi_client
    if _pmi_client is None:
        _pmi_client = PMIClient()
    return _pmi_client


def reset_pmi_client():
    """重置全局 PMI 客户端实例"""
    global _pmi_client
    _pmi_client = None


# 便捷函数
def compute_alignment_reward(
    planner_input: str,
    planner_output: str,
    executor_input: str,
    executor_output: str = ""
) -> float:
    """
    计算对齐奖励（便捷函数）
    
    使用 pMI diff 值作为对齐奖励，pMI diff 值 * 0.1 作为最终奖励。
    
    Args:
        planner_input: Planner的输入文本
        planner_output: Planner的输出文本
        executor_input: Executor的输入文本
        executor_output: Executor的输出文本
        
    Returns:
        对齐奖励值（pMI diff * 0.1）
    """
    client = get_pmi_client()
    result = client.calculate_pmi(
        planner_input=planner_input,
        planner_output=planner_output,
        executor_input=executor_input,
        executor_output=executor_output
    )
    
    if result['success']:
        pmi_diff = result['pmi_diff']
        reward = pmi_diff * 0.1
        print(f"[PMI Client] pMI diff: {pmi_diff:.6f}, Reward: {reward:.6f}")
        return reward
    else:
        print(f"[PMI Client] Failed to compute reward, returning 0.0")
        return 0.0


if __name__ == "__main__":
    # 测试客户端
    client = PMIClient()
    
    # 健康检查
    if client.health_check():
        print("[Test] Server is healthy")
    else:
        print("[Test] Server is not healthy")
        exit(1)
    
    # 测试单条计算
    result = client.calculate_pmi(
        planner_input="Test planner input",
        planner_output="Test planner output",
        executor_input="Test executor input"
    )
    print(f"[Test] Single calculation result: {result}")
