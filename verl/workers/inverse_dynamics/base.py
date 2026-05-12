# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
"""
Base class for inverse dynamics model - predicts actions from state transitions using SFT.
"""

from abc import ABC, abstractmethod

import torch

from verl import DataProto

__all__ = ["BaseInverseDynamics"]


class BaseInverseDynamics(ABC):
    """
    Base class for inverse dynamics model.
    
    The inverse dynamics model is trained using supervised fine-tuning (SFT) to predict
    actions given state transitions. It can be used for:
    1. Data augmentation - generating additional training data
    2. Action prediction - predicting optimal actions from state pairs
    3. Model-based planning - understanding state-action relationships
    """
    
    def __init__(self, config):
        super().__init__()
        self.config = config

    @abstractmethod
    def update_policy_sft(self, data: DataProto) -> dict:
        """
        Update the inverse dynamics model using SFT.
        
        Args:
            data: DataProto containing input_ids, attention_mask, labels for SFT training.
            
        Returns:
            dict: Training metrics including loss, grad_norm, etc.
        """
        pass

