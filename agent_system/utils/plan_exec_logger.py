import os
import json
import time
from typing import List, Dict, Any
from pathlib import Path
import numpy as np

class PlanExecLogger:
    """独立的双agent交互日志管理器"""
    
    def __init__(self, logs_dir: str = "logs"):
        self.logs_dir = Path(logs_dir)
        self.current_batch_dir = None
        self.current_batch_id = None
        self.batch_files = {}  # {env_id: file_path}
        self.use_planner_plan = True  # 是否使用planner的plan，用于ablation study
        
    def start_new_batch(self, batch_id: str, use_planner_plan: bool = True):
        """开始新的批次，创建批次文件夹
        
        Args:
            batch_id: 批次ID
            use_planner_plan: 是否使用planner的plan（用于ablation study区分两次rollout）
        """
        self.current_batch_id = batch_id
        self.use_planner_plan = use_planner_plan
        
        # Generate timestamp-based folder name with ablation indicator
        timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        plan_suffix = "_with_plan" if use_planner_plan else "_without_plan"
        self.current_batch_dir = self.logs_dir / f"batch_{timestamp}{plan_suffix}"
        self.current_batch_dir.mkdir(parents=True, exist_ok=True)
        self.batch_files = {}
        print(f"📁 Created batch directory: {self.current_batch_dir} (use_planner_plan={use_planner_plan})")
        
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
            "batch_id": batch_id,
            "use_planner_plan": self.use_planner_plan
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
            "batch_id": batch_id,
            "use_planner_plan": self.use_planner_plan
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
                "batch_id": batch_id,
                "use_planner_plan": self.use_planner_plan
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
        记录信用分配详情（基于 pMI diff）
        
        Args:
            batch_id: 批次ID
            env_id: 环境ID
            credit_details: 每个步骤的信用分配详情，包含 step, agent_type, group, credit_bonus, pmi_after, pmi_before, pmi_diff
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
        print(f"   {'Step':<6} {'Agent':<10} {'pMI_After':<12} {'pMI_Before':<12} {'pMI_Diff':<12} {'Credit':<8} {'Total':<8}")
        print(f"   {'-'*72}")
        for detail in credit_details:
            total = episode_reward + detail['credit_bonus']
            pmi_after = detail.get('pmi_after', 0.0)
            pmi_before = detail.get('pmi_before', 0.0)
            pmi_diff = detail.get('pmi_diff', 0.0)
            credit_bonus = detail['credit_bonus']
            credit_sign = '+' if credit_bonus >= 0 else ''
            print(f"   {detail['step']:<6} {detail['agent_type']:<10} {pmi_after:<12.6f} {pmi_before:<12.6f} {pmi_diff:<12.6f} {credit_sign}{credit_bonus:<7.6f} {total:<8.2f}")
        
    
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
    
    def log_correlation_stats(self, batch_id: str, correlations: np.ndarray, correlation_mask: np.ndarray, 
                              success_labels: np.ndarray, threshold: float = 0.1):
        """
        记录每个 batch 的各个 executor step 的相关系数值
        
        Args:
            batch_id: 批次ID
            correlations: 每个 step 的相关系数数组，shape: [num_steps]
            correlation_mask: 每个 step 是否通过相关性阈值，shape: [batch_size, num_steps]
            success_labels: 每个 episode 的成功标签，shape: [batch_size]
            threshold: 相关性阈值
        """
        if self.current_batch_id != batch_id:
            self.start_new_batch(batch_id)
        
        # 构建每个 step 的详细信息
        step_stats = []
        for step_idx in range(len(correlations)):
            corr = correlations[step_idx]
            # 计算该 step 通过 mask 的比例
            pass_rate = np.mean(correlation_mask[:, step_idx]) if correlation_mask.shape[0] > 0 else 0.0
            
            step_stats.append({
                'step_idx': step_idx,
                'correlation': float(corr),
                'abs_correlation': float(abs(corr)),
                'is_positive': bool(corr > 0),
                'is_correlated': bool(abs(corr) >= threshold),
                'will_get_bonus': bool(corr >= threshold),  # 只有正相关才给 bonus
                'pass_rate': float(pass_rate),  # 有多少比例的 episode 会通过该 step
            })
        
        # 统计信息
        summary = {
            'num_steps': len(correlations),
            'num_positive': sum(1 for s in step_stats if s['is_positive']),
            'num_negative': sum(1 for s in step_stats if not s['is_positive']),
            'num_correlated': sum(1 for s in step_stats if s['is_correlated']),
            'num_will_get_bonus': sum(1 for s in step_stats if s['will_get_bonus']),
            'max_correlation': float(np.max(correlations)) if len(correlations) > 0 else 0.0,
            'min_correlation': float(np.min(correlations)) if len(correlations) > 0 else 0.0,
            'mean_abs_correlation': float(np.mean(np.abs(correlations))) if len(correlations) > 0 else 0.0,
            'success_rate': float(np.mean(success_labels)) if len(success_labels) > 0 else 0.0,
        }
        
        log_data = {
            'timestamp': time.time(),
            'batch_id': batch_id,
            'threshold': threshold,
            'summary': summary,
            'step_correlations': step_stats,
        }
        
        # 保存到文件
        file_path = self.current_batch_dir / "correlation_stats.json"
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(log_data, f, indent=2, ensure_ascii=False)
        
        # 同时打印到控制台
        print(f"\n📊 [Correlation Stats] Batch: {batch_id}")
        print(f"   Threshold: {threshold}")
        print(f"   Success Rate: {summary['success_rate']:.2%}")
        print(f"   Steps: {summary['num_steps']} | Positive: {summary['num_positive']} | "
              f"Negative: {summary['num_negative']} | Will Get Bonus: {summary['num_will_get_bonus']}")
        print(f"   Correlation Range: [{summary['min_correlation']:+.4f}, {summary['max_correlation']:+.4f}] "
              f"(Mean Abs: {summary['mean_abs_correlation']:.4f})")
        print(f"   {'Step':<6} {'Correlation':<12} {'Status':<20} {'Pass Rate':<10}")
        print(f"   {'-'*50}")
        for stat in step_stats:
            if stat['will_get_bonus']:
                status = "✓ BONUS"
            elif stat['is_correlated']:
                status = "✗ NEGATIVE"
            else:
                status = "✗ NOT CORRELATED"
            print(f"   {stat['step_idx']:<6} {stat['correlation']:>+10.4f}   {status:<20} {stat['pass_rate']:>8.2%}")
        print()
    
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