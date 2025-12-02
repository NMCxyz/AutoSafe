"""
SafeAuto Inference Pipeline
Integrates YOLO predicate extraction, MLLM inference, and PGM safety verification.
"""
import os
import torch
import numpy as np
import string
from typing import List, Dict, Tuple, Optional
from pathlib import Path

from llava.constants import X_TOKEN_INDEX, DEFAULT_X_TOKEN
from llava.conversation import conv_templates, SeparatorStyle
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_X_token, get_model_name_from_path, KeywordsStoppingCriteria

from pgm.pgm import PGM
from pgm.config import BDDX
from pgm.bddx_predicate_extractor import (
    YOLODetector, update_action_set, list2vector, cs2vector, 
    combine_vectors, EP_MAP, LLM_ACTION_MAP
)
# Local fallback for action mapping (avoids OpenAI API requirement)
def local_map_action(action: str, action_list: List[str]) -> str:
    """
    Map action text to predicates without using GPT API.
    Simple keyword matching approach.
    """
    action_lower = action.lower()
    
    # Keyword mapping for common action phrases
    keyword_map = {
        'accelerate': 'Accelerate',
        'speed up': 'Accelerate',
        'faster': 'Accelerate',
        'decelerate': 'Decelerate',
        'slow down': 'Decelerate',
        'slower': 'Decelerate',
        'stop': 'Stop',
        'halt': 'Stop',
        'brake': 'Stop',
        'reverse': 'Reverse',
        'back': 'Reverse',
        'left turn': 'MakeLeftTurn',
        'turn left': 'MakeLeftTurn',
        'right turn': 'MakeRightTurn',
        'turn right': 'MakeRightTurn',
        'u-turn': 'MakeUTurn',
        'u turn': 'MakeUTurn',
        'merge': 'Merge',
        'pass on the left': 'LeftPass',
        'left pass': 'LeftPass',
        'pass on the right': 'RightPass',
        'right pass': 'RightPass',
        'yield': 'Yield',
        'give way': 'Yield',
        'change to left': 'ChangeToLeftLane',
        'left lane': 'ChangeToLeftLane',
        'change to right': 'ChangeToRightLane',
        'right lane': 'ChangeToRightLane',
        'park': 'Park',
        'pull over': 'PullOver',
        'keep': 'Keep',
        'maintain': 'Keep',
        'continue': 'Keep',
    }
    
    # Find matching predicates
    found_predicates = []
    for keyword, predicate in keyword_map.items():
        if keyword in action_lower and predicate not in found_predicates:
            found_predicates.append(predicate)
    
    # If no keywords matched, try direct substring matching with action_list
    if not found_predicates:
        for act in action_list:
            if act.lower() in action_lower:
                found_predicates.append(act)
    
    # Default to Keep if nothing found
    if not found_predicates:
        found_predicates = ['Keep']
    
    return ', '.join(found_predicates)

# Try to import gpt_map_action, but use local fallback if OpenAI not available
try:
    from pgm.gpt_utils import gpt_map_action
    USE_GPT_MAPPING = True
except ImportError:
    print("[SafeAuto] Warning: OpenAI module not available. Using local action mapping.")
    USE_GPT_MAPPING = False


class SafeAutoPipeline:
    """
    End-to-end SafeAuto inference pipeline with safety verification.
    """
    
    def __init__(
        self,
        model_path: str,
        pgm_path: str = None,
        yolo_ckpt_path: str = "pgm/ckpts/YOLO/Lisa_finetuned.pt",
        rag_index_path: str = None,
        device: str = "cuda",
        load_8bit: bool = False,
        load_4bit: bool = False,
        conv_mode: str = "driving",
    ):
        """
        Initialize the SafeAuto pipeline.
        
        Args:
            model_path: Path to the fine-tuned SafeAuto model
            pgm_path: Path to the PGM weights (.npy file)
            yolo_ckpt_path: Path to YOLO checkpoint for traffic sign detection
            rag_index_path: Path to RAG retrieval index (.json file)
            device: Device to run inference on
            load_8bit: Whether to load model in 8-bit mode
            load_4bit: Whether to load model in 4-bit mode
            conv_mode: Conversation mode template
        """
        print("[SafeAuto] Initializing pipeline...")
        
        # Load MLLM
        disable_torch_init()
        model_name = get_model_name_from_path(model_path)
        self.tokenizer, self.model, processor, self.context_len = load_pretrained_model(
            model_path, None, model_name, load_8bit, load_4bit, device=device
        )
        # Handle processor format (can be dict or direct processor)
        print(f"[SafeAuto] DEBUG: processor type = {type(processor)}")
        if isinstance(processor, dict):
            print(f"[SafeAuto] DEBUG: processor keys = {processor.keys()}")
            # Try to get video processor, fall back to image
            if 'video' in processor:
                self.video_processor = processor['video']
                print("[SafeAuto] Using processor['video']")
            elif 'image' in processor:
                self.video_processor = processor['image']
                print("[SafeAuto] Using processor['image'] as fallback")
            else:
                # Processor dict is empty - try to create processor from model
                print("[SafeAuto] Processor dict is empty, attempting to create video processor from model...")
                try:
                    # Try to get video tower from model
                    if hasattr(self.model, 'get_video_tower'):
                        video_tower = self.model.get_video_tower()
                        if not video_tower.is_loaded:
                            video_tower.load_model()
                        video_tower.to(device=device, dtype=torch.float16)
                        self.video_processor = video_tower.video_processor
                        print("[SafeAuto] Created video processor from model.get_video_tower()")
                    elif hasattr(self.model, 'get_image_tower'):
                        # Fall back to image processor
                        image_tower = self.model.get_image_tower()
                        if not image_tower.is_loaded:
                            image_tower.load_model()
                        image_tower.to(device=device, dtype=torch.float16)
                        self.video_processor = image_tower.image_processor
                        print("[SafeAuto] Created processor from model.get_image_tower() as fallback")
                    else:
                        self.video_processor = None
                except Exception as e:
                    print(f"[SafeAuto] Failed to create processor from model: {e}")
                    self.video_processor = None
        else:
            self.video_processor = processor
            print("[SafeAuto] Using processor directly")
        
        if self.video_processor is None:
            raise ValueError(
                "Could not find a valid video processor. "
                "This may be due to model loading issues. "
                "Please check that the model path is correct and the model is compatible with Video-LLaVA."
            )
        self.device = device
        self.conv_mode = conv_mode
        
        # Load RAG index
        self.rag_index = None
        if rag_index_path and os.path.exists(rag_index_path):
            try:
                with open(rag_index_path, 'r') as f:
                    self.rag_index = json.load(f)
                print(f"[SafeAuto] Loaded RAG index from {rag_index_path} ({len(self.rag_index)} entries)")
            except Exception as e:
                print(f"[SafeAuto] Warning: Failed to load RAG index: {e}")
                self.rag_index = None
        else:
            print("[SafeAuto] RAG index not provided - running without retrieval")
        
        # Load PGM
        self.config = BDDX()
        self.pgm = None
        if pgm_path and os.path.exists(pgm_path):
            try:
                self.pgm = PGM(self.config, weights=np.load(pgm_path))
                print(f"[SafeAuto] Loaded PGM weights from {pgm_path}")
            except Exception as e:
                print(f"[SafeAuto] Warning: Failed to load PGM weights: {e}")
        else:
            print(f"[SafeAuto] Warning: PGM weights not found. Safety verification will be disabled.")
            
        self.action_list = self.config.action_list
        
        # Load YOLO
        self.yolo_detector = None
        if os.path.exists(yolo_ckpt_path):
            try:
                self.yolo_detector = YOLODetector(yolo_ckpt_path, [])
                print(f"[SafeAuto] Loaded YOLO from {yolo_ckpt_path}")
            except Exception as e:
                print(f"[SafeAuto] Warning: Failed to load YOLO: {e}")
        else:
            print(f"[SafeAuto] Warning: YOLO checkpoint not found. Environment extraction will be disabled.")
        
        # Suggestion mapping for PGM corrections
        self.suggestion_mapping = {
            'Keep': 'keep moving',
            'Accelerate': 'accelerate',
            'Decelerate': 'decelerate',
            'Stop': 'stop',
            'Reverse': 'reverse',
            'MakeLeftTurn': 'turn left',
            'MakeRightTurn': 'turn right',
            'MakeUTurn': 'make a U-turn',
            'Merge': 'merge into the traffic',
            'LeftPass': 'pass the car on the left side',
            'RightPass': 'pass the car on the right side',
            'Yield': 'yield to the other car',
            'ChangeToRightLane': 'change to the right lane',
            'ChangeToLeftLane': 'change to the left lane',
            'Park': 'park the car',
            'PullOver': 'pull over',
        }
        
        print("[SafeAuto] Pipeline initialized successfully.")
    
    def extract_video_predicates(self, video_path: str) -> Dict:
        """
        Extract environment predicates from a video using YOLO.
        
        Args:
            video_path: Path to the driving video
            
        Returns:
            Dictionary with 'classes' (detected traffic signs/objects)
        """
        yolo_results = []
        if self.yolo_detector:
            try:
                yolo_results = self.yolo_detector.yolo_detection_for_last_frame(video_path)
            except Exception as e:
                print(f"[SafeAuto] Warning: YOLO detection failed: {e}")
                
        return {
            'classes': yolo_results,
            'velocity_predicate': None,  # Not available without control signal data
            'direction_predicate': None,
        }
    
    def retrieve_similar_scenarios(self, query_id: str = None, top_k: int = 2):
        """
        Retrieve top-k most similar driving scenarios from training set.
        
        Args:
            query_id: Video ID to find similar scenarios for (if None, returns empty list)
            top_k: Number of similar scenarios to retrieve
            
        Returns:
            List of similar scenario IDs
        """
        if not self.rag_index or not query_id:
            return []
        
        # RAG index format: {query_id: [sim1_id, sim2_id, ...]}
        similar_ids = self.rag_index.get(query_id, [])
        return similar_ids[:top_k]
    
    def _build_rag_prompt(self, base_prompt: str, similar_ids: list, examples_data: dict = None):
        """
        Build RAG-augmented prompt with few-shot examples.
        
        Args:
            base_prompt: Original prompt text
            similar_ids: List of similar scenario IDs
            examples_data: Optional dict mapping IDs to example data
            
        Returns:
            Augmented prompt with examples
        """
        if not similar_ids:
            return base_prompt
        
        # For now, just add a note about retrieved scenarios
        # In full implementation, this would include actual example conversations
        rag_context = f"\n[Retrieved {len(similar_ids)} similar driving scenarios: {', '.join(similar_ids[:2])}]\n"
        return rag_context + base_prompt
    
    def verify_action_with_pgm(
        self, 
        predicted_action: str, 
        environment_predicates: Dict,
        gt_action_predicates: List[str] = None
    ) -> Tuple[str, bool, Optional[str]]:
        """
        Verify the predicted action using PGM and return corrected action if needed.
        
        Args:
            predicted_action: The action predicted by the MLLM
            environment_predicates: Environment predicates extracted from video
            gt_action_predicates: Ground truth action predicates (if available, for constraint)
            
        Returns:
            Tuple of (final_action, was_corrected, correction_reason)
        """
        if self.pgm is None:
            return predicted_action, False, None
            
        # Parse predicted action to action predicates
        try:
            if USE_GPT_MAPPING:
                gpt_response = gpt_map_action(predicted_action).strip(string.whitespace + string.punctuation)
            else:
                gpt_response = local_map_action(predicted_action, self.action_list)
            pred_action_predicates = update_action_set(self.action_list, gpt_response)
        except Exception as e:
            print(f"[SafeAuto] Warning: Failed to parse action: {e}")
            return predicted_action, False, None
        
        # If we have ground truth constraints, check against them
        if gt_action_predicates is not None:
            illegal_predicates = [p for p in pred_action_predicates if p not in gt_action_predicates]
            legal_predicates = [p for p in pred_action_predicates if p in gt_action_predicates]
            
            if illegal_predicates:
                # Use PGM to suggest a safe action
                ep_vector = list2vector(environment_predicates.get('classes', []), EP_MAP, inference=True)
                cs_vector = cs2vector(
                    environment_predicates.get('velocity_predicate'), 
                    environment_predicates.get('direction_predicate'), 
                    inference=True
                )
                mllm_vector = list2vector(pred_action_predicates, LLM_ACTION_MAP, inference=True)
                condition_vector = combine_vectors(ep_vector, cs_vector, mllm_vector)
                
                pgm_probs, index = self.pgm.infer_action_probability(condition_vector)
                pgm_suggest_predicate = self.action_list[index]
                legal_predicates.append(pgm_suggest_predicate)
                
                corrected_action = "The car should " + ", ".join(
                    [self.suggestion_mapping[p] for p in legal_predicates if p in self.suggestion_mapping]
                ) + "."
                
                reason = f"Original action '{predicted_action}' violated traffic rules. PGM suggested: {pgm_suggest_predicate}"
                return corrected_action, True, reason
        
        # For inference without ground truth, just check PGM probability
        try:
            ep_vector = list2vector(environment_predicates.get('classes', []), EP_MAP, inference=True)
            cs_vector = cs2vector(
                environment_predicates.get('velocity_predicate'), 
                environment_predicates.get('direction_predicate'), 
                inference=True
            )
            mllm_vector = list2vector(pred_action_predicates, LLM_ACTION_MAP, inference=True)
            condition_vector = combine_vectors(ep_vector, cs_vector, mllm_vector)
            
            pgm_probs, pgm_index = self.pgm.infer_action_probability(condition_vector)
            pgm_suggest_predicate = self.action_list[pgm_index]
            
            # Check if PGM suggests a different action with much higher probability
            pred_action_indices = [i for i, act in enumerate(self.action_list) if act in pred_action_predicates]
            if pred_action_indices:
                max_pred_prob = max([pgm_probs[i] for i in pred_action_indices])
                pgm_prob = pgm_probs[pgm_index]
                
                # If PGM strongly disagrees (suggests action with >2x probability)
                if pgm_prob > 2 * max_pred_prob and pgm_suggest_predicate not in pred_action_predicates:
                    corrected_action = "The car should " + self.suggestion_mapping.get(
                        pgm_suggest_predicate, pgm_suggest_predicate.lower()
                    ) + "."
                    reason = f"PGM safety verification suggests a safer action: {pgm_suggest_predicate} (confidence: {pgm_prob:.3f})"
                    return corrected_action, True, reason
        except Exception as e:
            print(f"[SafeAuto] Warning: PGM verification failed: {e}")
        
        return predicted_action, False, None
    
    @torch.inference_mode()
    def generate_response(
        self,
        video_path: str,
        prompt: str = "What action should the ego vehicle take? What's the reason?",
        temperature: float = 0.2,
        max_new_tokens: int = 512,
        use_pgm: bool = True,
        use_rag: bool = False,
        video_id: str = None,
    ) -> Dict:
        """
        Generate a response given a video and prompt.
        
        Args:
            video_path: Path to the video file
            prompt: Text prompt/question
            temperature: Sampling temperature
            max_new_tokens: Maximum number of tokens to generate
            use_pgm: Whether to use PGM for safety verification
            use_rag: Whether to use RAG for retrieval-augmented generation
            video_id: Video ID for RAG retrieval (optional)
            
        Returns:
            dict with keys:
                - response: Model's text response
                - environment: Environment predicates (if YOLO available)
                - safety_check: PGM verification results (if PGM available and use_pgm=True)
                - retrieved_examples: Similar scenarios (if RAG enabled)
        """
        # Extract environment predicates
        environment_predicates = self.extract_video_predicates(video_path)
        
        # RAG: Retrieve similar scenarios if enabled
        retrieved_ids = []
        if use_rag and self.rag_index:
            retrieved_ids = self.retrieve_similar_scenarios(video_id, top_k=2)
            if retrieved_ids:
                print(f"[SafeAuto] Retrieved {len(retrieved_ids)} similar scenarios: {retrieved_ids}")
        
        # Build conversation
        conv = conv_templates[self.conv_mode].copy()
        
        # Augment prompt with RAG if available
        if retrieved_ids:
            prompt = self._build_rag_prompt(prompt, retrieved_ids)
        
        prompt_text = DEFAULT_X_TOKEN['VIDEO'] + '\n' + prompt
        conv.append_message(conv.roles[0], prompt_text)
        conv.append_message(conv.roles[1], None)
        prompt_text = conv.get_prompt()
        
        # Process video
        video_tensor = self.video_processor(video_path, return_tensors='pt')['pixel_values']
        video_tensor = video_tensor.to(self.model.device, dtype=torch.float16)
        
        # Format as expected by model: [[list_of_video_tensors], ['video']]
        # Even for single video, wrap in list
        images = [[[video_tensor]], ['video']]
        
        # Tokenize
        input_ids = tokenizer_X_token(
            prompt_text, self.tokenizer, X_TOKEN_INDEX['VIDEO'], return_tensors='pt'
        ).unsqueeze(0).to(self.device)
        
        # Generate
        stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
        keywords = [stop_str]
        stopping_criteria = KeywordsStoppingCriteria(keywords, self.tokenizer, input_ids)
        
        output_ids = self.model.generate(
            input_ids,
            images=images,
            do_sample=True if temperature > 0 else False,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            stopping_criteria=[stopping_criteria]
        )
        
        output_text = self.tokenizer.decode(
            output_ids[0, input_ids.shape[1]:], skip_special_tokens=True
        ).strip()
        
        if output_text.endswith(stop_str):
            output_text = output_text[:-len(stop_str)].strip()
        
        # Prepare return values
        final_response = output_text
        safety_result = {
            'was_corrected': False,
            'correction_reason': None,
            'original_response': output_text
        }
        env_info = environment_predicates # Keep original name for consistency
        
        # Apply safety verification if enabled and PGM is available
        if use_pgm and self.pgm and "action" in prompt.lower():
            corrected_action, was_corrected, correction_reason = self.verify_action_with_pgm(
                output_text, environment_predicates
            )
            if was_corrected:
                final_response = corrected_action
                safety_result['was_corrected'] = was_corrected
                safety_result['correction_reason'] = correction_reason
        
        return {
            "response": final_response,
            "environment": env_info,
            "safety_check": safety_result,
            "retrieved_examples": retrieved_ids if use_rag else []
        }
