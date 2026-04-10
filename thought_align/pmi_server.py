#!/usr/bin/env python3
"""
PMI 计算服务

在训练启动前手动启动，加载模型和AE，监听API请求
使用方法: python pmi_server.py --device cuda:1 --port 8080
"""

import sys
from pathlib import Path
from typing import Dict, Any

import torch
from flask import Flask, request, jsonify


MODEL_PATH = "/root/autodl-fs/Qwen2.5-1.5B"

# 训练好的 LMI 模型路径
LMI_MODEL_PATH = "/root/EXPERIMENT.TA.Webshop/thought_align/pmi_model.pt"
STATE_DIR = "/root/EXPERIMENT.TA.Webshop/thought_align/training_states"


# 添加父目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from pmi_calculator import PMICalculator, load_reference_states


app = Flask(__name__)

# 全局计算器实例
calculator = None
reference_states = None


@app.route('/health', methods=['GET'])
def health_check():
    """健康检查接口"""
    return jsonify({
        'status': 'healthy',
        'calculator_loaded': calculator is not None,
        'reference_states_loaded': reference_states is not None
    })


@app.route('/calculate_pmi', methods=['POST'])
def calculate_pmi():
    """
    计算 pMI 接口
    
    请求体:
    {
        "planner_input": "...",
        "planner_output": "...",
        "executor_input": "...",
        "executor_output": "..." (可选)
    }

    返回:
    {
        "pmi_after": float,  // pMI(z_p_plan, z_e_after_plan)
        "pmi_before": 0.0,   // 固定为0，不再计算 z_p_plan 和 z_e_before_plan 的PMI
        "pmi_diff": float,   // pmi_after - pmi_before = pmi_after
        "success": true
    }
    """
    try:
        data = request.get_json()
        
        planner_input = data.get('planner_input', '')
        planner_output = data.get('planner_output', '')
        executor_input = data.get('executor_input', '')
        executor_output = data.get('executor_output', '')
        
        if not all([planner_input, planner_output, executor_input]):
            return jsonify({
                'success': False,
                'error': 'Missing required fields: planner_input, planner_output, executor_input'
            }), 400
        
        # 计算 pMI
        results = calculator.calculate_pmi(
            planner_input=planner_input,
            planner_output=planner_output,
            executor_input=executor_input,
            executor_output=executor_output,
            reference_states=reference_states
        )
        
        return jsonify({
            'success': True,
            'pmi_after': float(results['pmi_after']),
            'pmi_before': float(results['pmi_before']),
            'pmi_diff': float(results['pmi_diff'])
        })
        
    except Exception as e:
        import traceback
        return jsonify({
            'success': False,
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500


@app.route('/batch_calculate_pmi', methods=['POST'])
def batch_calculate_pmi():
    """
    批量计算 pMI 接口
    
    请求体:
    {
        "items": [
            {
                "planner_input": "...",
                "planner_output": "...",
                "executor_input": "...",
                "executor_output": "..."
            },
            ...
        ]
    }

    返回:
    {
        "results": [
            {
                "pmi_after": float,  // pMI(z_p_plan, z_e_after_plan)
                "pmi_before": 0.0,   // 固定为0，不再计算 z_p_plan 和 z_e_before_plan 的PMI
                "pmi_diff": float,   // pmi_after - pmi_before = pmi_after
                "success": true
            },
            ...
        ],
        "success": true
    }
    """
    try:
        data = request.get_json()
        items = data.get('items', [])
        
        if not items:
            return jsonify({
                'success': False,
                'error': 'No items provided'
            }), 400
        
        results = []
        for item in items:
            try:
                result = calculator.calculate_pmi(
                    planner_input=item.get('planner_input', ''),
                    planner_output=item.get('planner_output', ''),
                    executor_input=item.get('executor_input', ''),
                    executor_output=item.get('executor_output', ''),
                    reference_states=reference_states
                )
                results.append({
                    'success': True,
                    'pmi_after': float(result['pmi_after']),
                    'pmi_before': float(result['pmi_before']),
                    'pmi_diff': float(result['pmi_diff'])
                })
            except Exception as e:
                results.append({
                    'success': False,
                    'error': str(e)
                })
        
        return jsonify({
            'success': True,
            'results': results
        })
        
    except Exception as e:
        import traceback
        return jsonify({
            'success': False,
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500


def initialize_service(device: str, model_path: str = None, lmi_model_path: str = None, states_dir: str = None):
    """初始化服务"""
    global calculator, reference_states
    
    print(f"[PMI Server] Initializing on device: {device}")
    print(f"[PMI Server] Loading models...")
    
    # 初始化计算器
    calculator = PMICalculator(
        model_path=model_path,
        lmi_model_path=lmi_model_path,
        device=device
    )
    
    # 加载参考状态
    if states_dir:
        reference_states = load_reference_states(states_dir)
    else:
        reference_states = load_reference_states("/root/EXPERIMENT.TA.Webshop/thought_align/training_states")
    
    print(f"[PMI Server] Models loaded successfully!")
    print(f"[PMI Server] Ready to serve requests.")


def main():
    # 固定参数配置
    device = 'cuda:0'
    port = 8080
    host = '0.0.0.0'
    model_path = MODEL_PATH
    lmi_model_path = LMI_MODEL_PATH
    states_dir = STATE_DIR

    initialize_service(
        device=device, 
        model_path=model_path,
        lmi_model_path=lmi_model_path,
        states_dir=states_dir
    )
    
    # 启动服务
    print(f"[PMI Server] Starting server on {host}:{port}")
    app.run(host=host, port=port, threaded=True)


if __name__ == '__main__':
    main()
