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
"""
Constrained decoding utilities for restricting model outputs to valid actions.

This module provides:
1. Trie data structure for efficient prefix matching
2. prefix_allowed_tokens_fn factory for HuggingFace generate()
3. LogitsProcessor for vLLM/SGLang constrained decoding
"""

import torch
from typing import List, Dict, Set, Callable, Optional, Union
from transformers import PreTrainedTokenizer, LogitsProcessor
import logging

logger = logging.getLogger(__name__)


class TokenTrie:
    """
    Trie data structure for efficient prefix-based token constraint.
    
    Given a set of valid action strings, this Trie helps determine
    which tokens are valid continuations at each decoding step.
    """
    
    def __init__(self):
        self.children: Dict[int, 'TokenTrie'] = {}
        self.is_end: bool = False
    
    def insert(self, token_ids: List[int]):
        """Insert a sequence of token IDs into the Trie."""
        node = self
        for token_id in token_ids:
            if token_id not in node.children:
                node.children[token_id] = TokenTrie()
            node = node.children[token_id]
        node.is_end = True
    
    def get_allowed_tokens(self, prefix: List[int]) -> Set[int]:
        """
        Given a prefix of tokens already generated, return the set of
        token IDs that are valid next tokens.
        
        Args:
            prefix: List of token IDs generated so far (for this action)
            
        Returns:
            Set of valid next token IDs
        """
        node = self
        for token_id in prefix:
            if token_id in node.children:
                node = node.children[token_id]
            else:
                # Prefix doesn't match any valid action
                return set()
        
        # Return all valid next tokens from this node
        return set(node.children.keys())
    
    def has_prefix(self, prefix: List[int]) -> bool:
        """Check if the given prefix exists in the Trie."""
        node = self
        for token_id in prefix:
            if token_id not in node.children:
                return False
            node = node.children[token_id]
        return True
    
    def is_complete(self, token_ids: List[int]) -> bool:
        """Check if the given token sequence is a complete valid action."""
        node = self
        for token_id in token_ids:
            if token_id not in node.children:
                return False
            node = node.children[token_id]
        return node.is_end


def get_all_eos_token_ids(tokenizer: PreTrainedTokenizer) -> List[int]:
    """
    Get all possible EOS/stop token IDs for a tokenizer.
    
    For chat models like Qwen, this includes both <|endoftext|> and <|im_end|>.
    
    Args:
        tokenizer: The tokenizer
        
    Returns:
        List of all EOS token IDs
    """
    eos_ids = set()
    
    # Standard EOS token
    if tokenizer.eos_token_id is not None:
        eos_ids.add(tokenizer.eos_token_id)
    
    # Check for additional stop tokens (common in chat models)
    # Qwen uses <|im_end|> as the chat end token
    additional_stop_tokens = ["<|im_end|>", "<|eot_id|>", "</s>", "<|end|>"]
    for token in additional_stop_tokens:
        token_id = tokenizer.convert_tokens_to_ids(token)
        # convert_tokens_to_ids returns unk_token_id if token not found
        if token_id is not None and token_id != tokenizer.unk_token_id:
            eos_ids.add(token_id)
    
    # Also check generation_config if available
    if hasattr(tokenizer, 'eos_token_id') and tokenizer.eos_token_id:
        eos_ids.add(tokenizer.eos_token_id)
    
    return list(eos_ids)


def build_action_tries(
    admissible_actions: List[List[str]],
    tokenizer: PreTrainedTokenizer,
    add_eos: bool = False,  # Changed default to False - don't add EOS to Trie
) -> List[TokenTrie]:
    """
    Build a list of Tries, one for each batch item.
    
    Args:
        admissible_actions: List of lists of valid action strings, one list per batch item
        tokenizer: Tokenizer to convert action strings to token IDs
        add_eos: Whether to append EOS token to each action (default False)
        
    Returns:
        List of TokenTrie objects, one per batch item
    """
    tries = []
    eos_token_ids = get_all_eos_token_ids(tokenizer) if add_eos else []
    
    for actions in admissible_actions:
        trie = TokenTrie()
        for action in actions:
            if not action or action == "help":
                continue
            # Tokenize the action
            token_ids = tokenizer.encode(action, add_special_tokens=False)
            
            if add_eos and eos_token_ids:
                # Add each EOS token variant as a valid ending
                for eos_id in eos_token_ids:
                    trie.insert(token_ids + [eos_id])
            else:
                # Just add the action tokens without EOS
                trie.insert(token_ids)
        tries.append(trie)
    
    return tries


def create_prefix_allowed_tokens_fn(
    tries: List[TokenTrie],
    tokenizer: PreTrainedTokenizer,
    prompt_lengths: List[int],
    fallback_to_eos: bool = True,
    primary_eos_token_id: Optional[int] = None,
) -> Callable[[int, torch.Tensor], List[int]]:
    """
    Create a prefix_allowed_tokens_fn for HuggingFace model.generate().
    
    This function is called at each decoding step to determine which tokens
    are valid next tokens for each batch item.
    
    Args:
        tries: List of TokenTrie objects, one per batch item
        tokenizer: Tokenizer for token operations
        prompt_lengths: Length of the prompt for each batch item (to extract generated tokens)
        fallback_to_eos: If no valid token is available, allow EOS token as fallback
        primary_eos_token_id: The primary EOS token ID that HuggingFace uses for stopping
        
    Returns:
        A function compatible with HuggingFace's prefix_allowed_tokens_fn parameter
    """
    # Get all possible EOS tokens (for chat models like Qwen, includes <|im_end|>)
    all_eos_token_ids_set = set(get_all_eos_token_ids(tokenizer))
    if not all_eos_token_ids_set and tokenizer.eos_token_id is not None:
        all_eos_token_ids_set.add(tokenizer.eos_token_id)
    
    # The primary EOS token that will cause HuggingFace to stop generation
    hf_eos_token_id = primary_eos_token_id if primary_eos_token_id is not None else tokenizer.eos_token_id
    
    def prefix_allowed_tokens_fn(batch_id: int, input_ids: torch.Tensor) -> List[int]:
        """
        Determine allowed tokens for the next generation step.
        
        Args:
            batch_id: Index in the batch
            input_ids: All input token IDs including prompt and generated tokens so far
            
        Returns:
            List of allowed token IDs for the next step
        """
        # Handle batch_id indexing (in case of repeat/beam search)
        trie_idx = batch_id % len(tries) if tries else 0
        prompt_len_idx = batch_id % len(prompt_lengths) if prompt_lengths else 0
        
        # Get the generated tokens (excluding prompt)
        prompt_len = prompt_lengths[prompt_len_idx] if prompt_lengths else 0
        generated_ids = input_ids[prompt_len:].tolist()
        
        # Check if any EOS token has already been generated
        # If so, only return the HuggingFace EOS token to ensure generation stops
        has_eos = any(t in all_eos_token_ids_set for t in generated_ids)
        if has_eos:
            # Already generated an EOS, return only HF's EOS to force stop
            return [hf_eos_token_id] if hf_eos_token_id is not None else []
        
        # Get the Trie for this batch item
        if not tries:
            # No constraints, allow HF EOS
            return [hf_eos_token_id] if hf_eos_token_id is not None else []
        
        trie = tries[trie_idx]
        
        # Get allowed next tokens from Trie
        allowed_tokens = trie.get_allowed_tokens(generated_ids)
        
        if allowed_tokens:
            return list(allowed_tokens)
        
        # If no valid tokens from Trie, check if we have a complete action
        if trie.is_complete(generated_ids):
            # Action is complete, return only HF's EOS to ensure generation stops
            return [hf_eos_token_id] if hf_eos_token_id is not None else []
        
        # Fallback: allow HF EOS token to terminate generation
        if fallback_to_eos and hf_eos_token_id is not None:
            logger.warning(
                f"No valid tokens for batch_id={batch_id}, generated so far: "
                f"{tokenizer.decode(generated_ids)!r}. Falling back to EOS."
            )
            return [hf_eos_token_id]
        
        # Last resort: return empty list (will cause generation to fail)
        return []
    
    return prefix_allowed_tokens_fn


class ConstrainedActionLogitsProcessor(LogitsProcessor):
    """
    LogitsProcessor for constrained action decoding.
    
    This is compatible with both HuggingFace and vLLM (via logits_processor parameter).
    It masks out logits for tokens that are not valid next tokens according to the Trie.
    """
    
    def __init__(
        self,
        tries: List[TokenTrie],
        tokenizer: PreTrainedTokenizer,
        prompt_lengths: List[int],
        eos_token_id: Optional[int] = None,
        primary_eos_token_id: Optional[int] = None,
    ):
        """
        Initialize the logits processor.
        
        Args:
            tries: List of TokenTrie objects, one per batch item
            tokenizer: Tokenizer for decoding (used for debugging)
            prompt_lengths: Length of the prompt for each batch item
            eos_token_id: EOS token ID for fallback (deprecated)
            primary_eos_token_id: The primary EOS token that the framework uses for stopping
        """
        self.tries = tries
        self.tokenizer = tokenizer
        self.prompt_lengths = prompt_lengths
        # Get all possible EOS tokens for detection
        self.all_eos_token_ids_set = set(get_all_eos_token_ids(tokenizer))
        if not self.all_eos_token_ids_set and eos_token_id is not None:
            self.all_eos_token_ids_set.add(eos_token_id)
        elif not self.all_eos_token_ids_set and tokenizer.eos_token_id is not None:
            self.all_eos_token_ids_set.add(tokenizer.eos_token_id)
        
        # Primary EOS token for stopping
        self.primary_eos_token_id = primary_eos_token_id if primary_eos_token_id is not None else (
            eos_token_id if eos_token_id is not None else tokenizer.eos_token_id
        )
    
    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
    ) -> torch.FloatTensor:
        """
        Modify logits to enforce action constraints.
        
        Args:
            input_ids: Shape (batch_size, seq_len) - all input IDs including prompt and generated
            scores: Shape (batch_size, vocab_size) - logits for next token
            
        Returns:
            Modified scores with invalid tokens masked to -inf
        """
        batch_size = input_ids.shape[0]
        vocab_size = scores.shape[-1]
        
        # Create mask: 1 for allowed tokens, 0 for forbidden
        mask = torch.zeros(batch_size, vocab_size, dtype=torch.bool, device=scores.device)
        
        for batch_id in range(batch_size):
            # Handle case where prompt_lengths might be shorter than batch_size
            # (e.g., when n > 1 in generation, batch is expanded)
            prompt_len_idx = batch_id % len(self.prompt_lengths) if self.prompt_lengths else 0
            prompt_len = self.prompt_lengths[prompt_len_idx] if self.prompt_lengths else 0
            
            # Similarly for tries
            trie_idx = batch_id % len(self.tries) if self.tries else 0
            
            # Get generated tokens so far
            generated_ids = input_ids[batch_id, prompt_len:].tolist()
            
            # Check if any EOS token has already been generated
            has_eos = any(t in self.all_eos_token_ids_set for t in generated_ids)
            if has_eos:
                # Already generated an EOS, only allow primary EOS to force stop
                if self.primary_eos_token_id is not None and 0 <= self.primary_eos_token_id < vocab_size:
                    mask[batch_id, self.primary_eos_token_id] = True
                continue
            
            if not self.tries:
                # No constraints, allow primary EOS
                if self.primary_eos_token_id is not None and 0 <= self.primary_eos_token_id < vocab_size:
                    mask[batch_id, self.primary_eos_token_id] = True
                continue
            
            trie = self.tries[trie_idx]
            
            # Get allowed tokens from Trie
            allowed_tokens = trie.get_allowed_tokens(generated_ids)
            
            if allowed_tokens:
                for token_id in allowed_tokens:
                    if 0 <= token_id < vocab_size:
                        mask[batch_id, token_id] = True
            elif trie.is_complete(generated_ids):
                # Action is complete, only allow primary EOS to ensure stopping
                if self.primary_eos_token_id is not None and 0 <= self.primary_eos_token_id < vocab_size:
                    mask[batch_id, self.primary_eos_token_id] = True
            else:
                # Fallback: allow only primary EOS to terminate
                if self.primary_eos_token_id is not None and 0 <= self.primary_eos_token_id < vocab_size:
                    mask[batch_id, self.primary_eos_token_id] = True
        
        # Apply mask: set forbidden tokens to -inf
        scores = scores.masked_fill(~mask, float('-inf'))
        
        return scores


def prepare_constrained_generation_kwargs(
    admissible_actions: List[List[str]],
    tokenizer: PreTrainedTokenizer,
    prompt_lengths: List[int],
    use_logits_processor: bool = False,
) -> Dict:
    """
    Prepare kwargs for constrained generation.
    
    This function creates the appropriate constraint mechanism based on the
    use_logits_processor flag.
    
    Args:
        admissible_actions: List of lists of valid action strings per batch item
        tokenizer: Tokenizer for encoding actions
        prompt_lengths: Length of prompt for each batch item
        use_logits_processor: If True, use LogitsProcessor; else use prefix_allowed_tokens_fn
        
    Returns:
        Dict of kwargs to pass to model.generate()
    """
    # Build Tries for all batch items (without EOS tokens in Trie)
    tries = build_action_tries(admissible_actions, tokenizer, add_eos=False)
    
    if use_logits_processor:
        processor = ConstrainedActionLogitsProcessor(
            tries=tries,
            tokenizer=tokenizer,
            prompt_lengths=prompt_lengths,
        )
        return {"logits_processor": [processor]}
    else:
        fn = create_prefix_allowed_tokens_fn(
            tries=tries,
            tokenizer=tokenizer,
            prompt_lengths=prompt_lengths,
            fallback_to_eos=True,
        )
        return {"prefix_allowed_tokens_fn": fn}


def normalize_admissible_actions(admissible_actions: List) -> List[List[str]]:
    """
    Normalize admissible_actions to List[List[str]] format.
    
    Handles various input formats:
    - List[List[str]]: Already correct format
    - List[str]: Single comma-separated string per batch item
    - Other formats
    
    Args:
        admissible_actions: Raw admissible actions from environment
        
    Returns:
        Normalized List[List[str]]
    """
    normalized = []
    for actions in admissible_actions:
        if isinstance(actions, str):
            # Comma-separated string
            actions = [a.strip() for a in actions.split(",") if a.strip()]
        elif not isinstance(actions, (list, tuple)):
            actions = [str(actions)] if actions else []
        
        # Filter out empty and help actions
        actions = [a for a in actions if a and a != "help"]
        normalized.append(actions)
    
    return normalized

