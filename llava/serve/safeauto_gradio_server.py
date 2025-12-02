"""
SafeAuto Gradio Web Server
Web interface for SafeAuto with PGM safety verification.
"""
import os
import argparse
import gradio as gr
import torch
from pathlib import Path

from llava.serve.safeauto_inference import SafeAutoPipeline


def create_gradio_interface(pipeline: SafeAutoPipeline):
    """
    Create the Gradio interface for SafeAuto.
    
    Args:
        pipeline: Initialized SafeAutoPipeline instance
        
    Returns:
        Gradio Blocks interface
    """
    
    def process_video(video_path, text_prompt, enable_safety, enable_rag, video_id):
        """
        Process a video with the given prompt and safety settings.
        
        Args:
            video_path: Path to uploaded video
            text_prompt: User's text prompt/question
            enable_safety: Whether to enable PGM safety verification
            enable_rag: Whether to enable RAG retrieval
            video_id: Optional video ID for RAG retrieval
            
        Returns:
            Tuple of (response, environment_info, safety_info, rag_info)
        """
        if not video_path:
            return "Please upload a video first.", "", "", ""
        
        if not text_prompt:
            text_prompt = "What action should I take?"
        
        try:
            # Generate response with the pipeline
            result = pipeline.generate_response(
                video_path=video_path,
                prompt=text_prompt,
                use_pgm=enable_safety,
                use_rag=enable_rag,
                video_id=video_id if video_id else None,
                temperature=0.2,
                max_new_tokens=512,
            )
            
            # Format response
            response = result['response']
            
            # Format environment info
            env_predicates = result.get('environment', {})
            detected_objects = env_predicates.get('classes', [])
            if detected_objects:
                env_info = f"**Detected Environment Elements:**\n" + "\n".join([f"- {obj}" for obj in detected_objects])
            else:
                env_info = "No environment elements detected (YOLO may not be available)"
            
            # Format safety info
            safety_info = ""
            safety_check = result.get('safety_check', {})
            if enable_safety:
                if safety_check.get('was_corrected'):
                    safety_info = f"⚠️ **Safety Correction Applied**\n\n"
                    safety_info += f"**Original Response:** {safety_check['original_response']}\n\n"
                    safety_info += f"**Correction Reason:** {safety_check['correction_reason']}\n\n"
                    safety_info += f"**Corrected Response:** {result['response']}"
                else:
                    safety_info = "✅ **No Safety Issues Detected**\n\nThe predicted action is safe according to PGM verification."
            else:
                safety_info = "Safety verification is disabled. Enable it to check for traffic rule violations."
            
            # Format RAG info
            rag_info = ""
            if enable_rag:
                retrieved = result.get('retrieved_examples', [])
                if retrieved:
                    rag_info = f"🔍 **Retrieved {len(retrieved)} Similar Scenarios:**\n\n"
                    for idx, vid_id in enumerate(retrieved, 1):
                        rag_info += f"{idx}. `{vid_id}`\n"
                else:
                    rag_info = "No similar scenarios retrieved (RAG index may not be available or video ID not provided)"
            else:
                rag_info = "RAG retrieval is disabled. Enable it to see similar driving scenarios."
            
            return response, env_info, safety_info, rag_info
            
        except Exception as e:
            error_msg = f"Error processing video: {str(e)}"
            print(f"[SafeAuto] {error_msg}")
            import traceback
            traceback.print_exc()
            return error_msg, "", "", ""
    
    # Create Gradio interface
    with gr.Blocks(title="SafeAuto: Safe Autonomous Driving") as demo:
        gr.Markdown("""
        # 🛡️ SafeAuto: Safe Autonomous Driving with PGM Safety Verification
        
        Upload a driving video and ask questions about the scenario. 
        Enable PGM Safety Verification to check if predicted actions comply with traffic rules.
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                video_input = gr.Video(
                    label="Upload Driving Video",
                    format="mp4"
                )
                text_input = gr.Textbox(
                    label="Your Question/Prompt",
                    placeholder="What action should I take?",
                    value="What action should I take?",
                    lines=3
                )
                enable_safety_checkbox = gr.Checkbox(
                    label="Enable PGM Safety Verification",
                    value=True,
                    info="Use probabilistic graphical model to verify traffic rule compliance"
                )
                enable_rag_checkbox = gr.Checkbox(
                    label="Enable Retrieval (RAG)",
                    value=False,
                    info="Find similar scenarios from training set (slower but more accurate)"
                )
                video_id_input = gr.Textbox(
                    label="Video ID (for RAG)",
                    placeholder="Optional: e.g., 02d478d1-e6811391_03238.mp4",
                    value="",
                    lines=1,
                    info="Required for RAG retrieval"
                )
                
                submit_btn = gr.Button("🔄 Generate Response", variant="primary")
                clear_btn = gr.Button("🗑️ Clear", variant="secondary")
            
            with gr.Column(scale=1):
                response_output = gr.Textbox(
                    label="Response",
                    lines=5,
                    interactive=False
                )
                env_output = gr.Markdown(
                    label="Environment Information"
                )
                safety_output = gr.Markdown(
                    label="Safety Verification Status"
                )
                rag_output = gr.Markdown(
                    label="Retrieved Similar Scenarios"
                )
        
        gr.Markdown("""
        ---
        ### 📖 Usage Tips:
        - **Video**: Upload a dashcam or driving scenario video (MP4, AVI, MOV, etc.)
        - **Prompt**: Ask questions like "What action should I take?", "Describe the driving scenario", etc.
        - **Safety Verification**: When enabled, PGM will check if the predicted action violates traffic rules
        - **Environment Detection**: YOLO will detect traffic signs and objects in the video
        
        ### ⚙️ System Status:
        """)
        
        status_info = []
        status_info.append(f"- **Model**: {pipeline.model.__class__.__name__}")
        status_info.append(f"- **PGM**: {'✅ Loaded' if pipeline.pgm else '❌ Not available'}")
        status_info.append(f"- **YOLO**: {'✅ Loaded' if pipeline.yolo_detector else '❌ Not available'}")
        status_info.append(f"- **RAG Index**: {'✅ Loaded' if pipeline.rag_index else '❌ Not available'}")
        status_info.append(f"- **Device**: {pipeline.device}")
        
        gr.Markdown("\n".join(status_info))
        
        # Event handlers
        submit_btn.click(
            fn=process_video,
            inputs=[video_input, text_input, enable_safety_checkbox, enable_rag_checkbox, video_id_input],
            outputs=[response_output, env_output, safety_output, rag_output]
        )
        
        clear_btn.click(
            fn=lambda: (None, "What action should I take?", True, False, "", "", "", "", ""),
            inputs=[],
            outputs=[video_input, text_input, enable_safety_checkbox, enable_rag_checkbox, video_id_input, response_output, env_output, safety_output, rag_output]
        )
    
    return demo


def main():
    parser = argparse.ArgumentParser(description="SafeAuto Gradio Web Server")
    
    # Model arguments
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Path to the SafeAuto model (e.g., ./checkpoints/SafeAuto-BDDX)"
    )
    parser.add_argument(
        "--pgm-path",
        type=str,
        default="pgm/ckpts/pgm/bddx_weights.npy",
        help="Path to PGM weights file"
    )
    parser.add_argument(
        "--yolo-path",
        type=str,
        default="pgm/ckpts/YOLO/Lisa_finetuned.pt",
        help="Path to YOLO checkpoint"
    )
    parser.add_argument(
        "--rag-path",
        type=str,
        default="retrieval/rag_json/bddx_rag_top2.json",
        help="Path to RAG retrieval index JSON file"
    )
    
    # Server arguments
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to run inference on (cuda/cpu)"
    )
    parser.add_argument(
        "--load-8bit",
        action="store_true",
        help="Load model in 8-bit mode"
    )
    parser.add_argument(
        "--load-4bit",
        action="store_true",
        help="Load model in 4-bit mode"
    )
    parser.add_argument(
        "--conv-mode",
        type=str,
        default="driving",
        help="Conversation mode template"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Port to run the server on"
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public Gradio link"
    )
    parser.add_argument(
        "--server-name",
        type=str,
        default="0.0.0.0",
        help="Server host address"
    )
    
    args = parser.parse_args()
    
    # Validate model path
    if not os.path.exists(args.model_path):
        print(f"Error: Model path does not exist: {args.model_path}")
        print("\nPlease ensure you have downloaded the model. You can either:")
        print("1. Use the pretrained SafeAuto model:")
        print("   cd checkpoints && git clone https://huggingface.co/javyduck/SafeAuto-BDDX")
        print("2. Use the base Video-LLaVA model:")
        print("   bash scripts/download_base.sh")
        return
    
    # Initialize pipeline
    print("\n" + "="*80)
    print("Initializing SafeAuto Pipeline...")
    print("="*80 + "\n")
    
    pipeline = SafeAutoPipeline(
        model_path=args.model_path,
        pgm_path=args.pgm_path if os.path.exists(args.pgm_path) else None,
        yolo_ckpt_path=args.yolo_path if os.path.exists(args.yolo_path) else None,
        rag_index_path=args.rag_path if os.path.exists(args.rag_path) else None,
        device=args.device,
        load_8bit=args.load_8bit,
        load_4bit=args.load_4bit,
        conv_mode=args.conv_mode,
    )
    
    print("\n" + "="*80)
    print("Creating Gradio Interface...")
    print("="*80 + "\n")
    
    # Create and launch Gradio interface
    demo = create_gradio_interface(pipeline)
    
    print("\n" + "="*80)
    print("Starting Gradio Server...")
    print("="*80 + "\n")
    
    demo.launch(
        server_name=args.server_name,
        server_port=args.port,
        share=args.share,
        show_error=True,
    )


if __name__ == "__main__":
    main()
