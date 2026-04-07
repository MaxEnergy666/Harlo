import os
import json
import time
from typing import List, Dict, Any
from pathlib import Path

class PlanExecLogger:
    """独立的双agent交互日志管理器"""
    
    def __init__(self, logs_dir: str = "logs"):
        self.logs_dir = Path(logs_dir)
        self.current_batch_dir = None
        self.current_batch_id = None
        self.batch_files = {}  # {env_id: file_path}
        
    def start_new_batch(self, batch_id: str):
        """开始新的批次，创建批次文件夹"""
        self.current_batch_id = batch_id
        
        # Generate timestamp-based folder name
        timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        self.current_batch_dir = self.logs_dir / f"batch_{timestamp}"
        self.current_batch_dir.mkdir(parents=True, exist_ok=True)
        self.batch_files = {}
        print(f"📁 Created batch directory: {self.current_batch_dir}")
        
    def log_planner_step(self, batch_id: str, env_id: int, action: str, step_info: Dict[str, Any], input_text: str = ""):
        """记录planner步骤"""
        if self.current_batch_id != batch_id:
            self.start_new_batch(batch_id)
            
        file_path = self._get_env_file_path(env_id)
        
        log_entry = {
            "timestamp": time.time(),
            "agent_type": "planner",
            "step": step_info.get('step', 0),
            "input_text": input_text,
            "action": action,
            "environment_id": env_id,
            "batch_id": batch_id
        }
        
        self._append_to_file(file_path, log_entry)
        
    def log_executor_step(self, batch_id: str, env_id: int, action: str, step_info: Dict[str, Any], input_text: str = ""):
        """记录executor步骤"""
        if self.current_batch_id != batch_id:
            self.start_new_batch(batch_id)
            
        file_path = self._get_env_file_path(env_id)
        
        log_entry = {
            "timestamp": time.time(),
            "agent_type": "executor",
            "step": step_info.get('step', 0),
            "input_text": input_text,
            "action": action,
            "environment_id": env_id,
            "batch_id": batch_id
        }
        
        self._append_to_file(file_path, log_entry)
        
    def log_step(self, batch_id: str, env_id: int, agent_type: str, action: str, step_info: Dict[str, Any], input_text: str = ""):
        """通用步骤记录方法"""
        if agent_type == "planner":
            self.log_planner_step(batch_id, env_id, action, step_info, input_text)
        elif agent_type == "executor":
            self.log_executor_step(batch_id, env_id, action, step_info, input_text)
        else:
            # 通用记录
            if self.current_batch_id != batch_id:
                self.start_new_batch(batch_id)
                
            file_path = self._get_env_file_path(env_id)
            
            log_entry = {
                "timestamp": time.time(),
                "agent_type": agent_type,
                "step": step_info.get('step', 0),
                "action": action,
                "input_text": input_text,
                "environment_id": env_id,
                "batch_id": batch_id
            }
            
            self._append_to_file(file_path, log_entry)
    
    def _get_env_file_path(self, env_id: int) -> str:
        """获取环境日志文件路径"""
        if env_id not in self.batch_files:
            file_path = self.current_batch_dir / f"env_{env_id}_log.jsonl"
            self.batch_files[env_id] = file_path
        return self.batch_files[env_id]
    
    def _append_to_file(self, file_path: str, log_entry: Dict[str, Any]):
        """追加日志到文件"""
        with open(file_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + '\n')
    
    def save_batch_summary(self, batch_id: str, summary_info: Dict[str, Any]):
        """保存批次总结信息"""
        if self.current_batch_id != batch_id:
            self.start_new_batch(batch_id)
            
        summary_file = self.current_batch_dir / "batch_summary.json"
        summary_data = {
            "batch_id": batch_id,
            "timestamp": time.time(),
            "summary": summary_info
        }
        
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary_data, f, indent=2, ensure_ascii=False)
    
    def log_credit_assignment(self, batch_id: str, env_id: int, credit_details: List[Dict[str, Any]], episode_reward: float):
        """
        记录信用分配详情（基于 action 长度差）
        
        Args:
            batch_id: 批次ID
            env_id: 环境ID
            credit_details: 每个步骤的信用分配详情，包含 step, agent_type, group, credit_bonus, action_length
            episode_reward: 原始 episode 奖励
        """
        if self.current_batch_id != batch_id:
            self.start_new_batch(batch_id)
        
        file_path = self.current_batch_dir / f"env_{env_id}_credit_assignment.jsonl"
        
        log_entry = {
            "timestamp": time.time(),
            "batch_id": batch_id,
            "environment_id": env_id,
            "episode_reward": episode_reward,
            "total_steps": len(credit_details),
            "credit_details": credit_details
        }
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(log_entry, f, indent=2, ensure_ascii=False)
        
        # 同时打印到控制台
        print(f"\n💰 [Credit Assignment] Env {env_id}:")
        print(f"   Original Episode Reward: {episode_reward}")
        print(f"   Total Steps: {len(credit_details)}")
        print(f"   {'Step':<6} {'Agent':<10} {'Group':<6} {'InLen':<8} {'OutLen':<8} {'Credit':<8} {'Total':<8}")
        print(f"   {'-'*60}")
        for detail in credit_details:
            total = episode_reward + detail['credit_bonus']
            input_len = detail.get('input_length', 'N/A')
            output_len = detail.get('output_length', 'N/A')
            in_str = str(input_len) if input_len is not None else 'N/A'
            out_str = str(output_len) if output_len is not None else 'N/A'
            print(f"   {detail['step']:<6} {detail['agent_type']:<10} {detail['group']:<6} {in_str:<8} {out_str:<8} +{detail['credit_bonus']:<7} {total:<8.2f}")
        
        # 打印每组的详细对比
        if credit_details:
            print(f"\n   [Group Details]")
            current_group = -1
            for detail in credit_details:
                if detail['agent_type'] == 'planner':
                    current_group = detail['group']
                    print(f"   Group {current_group}: input_diff={detail.get('input_diff', 0)}, output_diff={detail.get('output_diff', 0)}")
                    print(f"     Planner:  input={detail.get('planner_input_len', 0)}, output={detail.get('planner_output_len', 0)}")
                elif detail['agent_type'] == 'executor' and detail['group'] == current_group:
                    print(f"     Executor: input={detail.get('executor_input_len', 0)}, output={detail.get('executor_output_len', 0)}")
        
    
    def get_batch_logs(self, batch_id: str, env_id: int) -> List[Dict[str, Any]]:
        """获取指定批次和环境的日志"""
        batch_dir = self.logs_dir / f"batch_{batch_id}"
        if not batch_dir.exists():
            return []
            
        log_file = batch_dir / f"env_{env_id}_log.jsonl"
        if not log_file.exists():
            return []
            
        logs = []
        with open(log_file, 'r', encoding='utf-8') as f:
            for line in f:
                logs.append(json.loads(line.strip()))
        return logs
    
    def list_batches(self) -> List[str]:
        """列出所有批次"""
        if not self.logs_dir.exists():
            return []
            
        batch_dirs = [d.name for d in self.logs_dir.iterdir() if d.is_dir() and d.name.startswith('batch_')]
        return sorted(batch_dirs)
    
    def cleanup_old_batches(self, keep_recent: int = 10):
        """清理旧的批次，保留最近的N个批次"""
        batches = self.list_batches()
        if len(batches) <= keep_recent:
            return
            
        batches_to_delete = batches[:-keep_recent]
        for batch_dir in batches_to_delete:
            batch_path = self.logs_dir / batch_dir
            if batch_path.exists():
                import shutil
                shutil.rmtree(batch_path)
                print(f"🗑️ Deleted old batch: {batch_dir}")

# 全局日志管理器实例
_plan_exec_logger = None

def get_plan_exec_logger() -> PlanExecLogger:
    """获取全局日志管理器实例"""
    global _plan_exec_logger
    if _plan_exec_logger is None:
        _plan_exec_logger = PlanExecLogger()
    return _plan_exec_logger

def reset_plan_exec_logger():
    """重置全局日志管理器"""
    global _plan_exec_logger
    _plan_exec_logger = None