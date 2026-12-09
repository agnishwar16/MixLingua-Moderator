import os
import sys
from pathlib import Path
from dotenv import load_dotenv

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# Load environment variables
load_dotenv()

import gradio as gr
import pandas as pd
import torch
from transformers import pipeline
from groq import Groq

try:
    import spaces
except ImportError:
    class _DummySpaces:
        @staticmethod
        def GPU(fn=None, **_kwargs):
            return fn if fn is not None else (lambda f: f)
    spaces = _DummySpaces()

# Model paths
BASE_DIR = Path(__file__).resolve().parent.parent
PRIMARY_MODEL_PATH = BASE_DIR / "models" / "hingbert_hate_model"
PATCHED_MODEL_PATH = BASE_DIR / "models" / "hingbert_patched"
CUSTOM_PATCH_CSV = BASE_DIR / "data" / "custom_patch.csv"

# Global pipeline loaders (lazy loaded for fast startup)
_gatekeeper = None
_captioner = None

def get_gatekeeper():
    global _gatekeeper
    if _gatekeeper is None:
        env_model = os.getenv("HINGBERT_MODEL_ID", "").strip()
        if env_model:
            model_to_load = env_model
        elif PRIMARY_MODEL_PATH.exists():
            model_to_load = str(PRIMARY_MODEL_PATH)
        elif PATCHED_MODEL_PATH.exists():
            model_to_load = str(PATCHED_MODEL_PATH)
        else:
            model_to_load = "l3cube-pune/hing-bert"
        
        _gatekeeper = pipeline(
            "text-classification",
            model=model_to_load,
            tokenizer=model_to_load,
            top_k=None,
            device=0 if torch.cuda.is_available() else -1
        )
    return _gatekeeper

def get_captioner():
    global _captioner
    if _captioner is None:
        _captioner = pipeline(
            "image-to-text",
            model="nlpconnect/vit-gpt2-image-captioning",
            framework="pt",
            device=0 if torch.cuda.is_available() else -1
        )
    return _captioner

@spaces.GPU
def moderate_hinglish_text(text, api_key_input, selected_model):
    if not text or not text.strip():
        return "Please enter text to analyze.", {}, "", "", ""

    text = text.strip()
    gatekeeper = get_gatekeeper()
    
    # 1. Gatekeeper evaluation
    results = gatekeeper(text)[0]
    
    # Extract probabilities
    scores = {res['label']: res['score'] for res in results}
    prob_clean = scores.get('LABEL_0', 0.0)
    prob_toxic = scores.get('LABEL_1', 0.0)

    label_confidences = {
        "Clean / Non-Toxic": round(prob_clean, 4),
        "Toxic / Hate Speech": round(prob_toxic, 4)
    }

    is_toxic = prob_toxic >= 0.5
    gatekeeper_verdict = (
        "⚠️ Flagged as Toxic / Hate Speech" if is_toxic else "✅ Passed: Clean Text"
    )

    if not is_toxic:
        return (
            gatekeeper_verdict,
            label_confidences,
            f"Original message approved: \"{text}\"",
            "N/A (No rewrite needed for clean input)",
            "✅ Verified Clean"
        )

    # 2. LLM Intervention
    api_key = api_key_input.strip() if api_key_input and api_key_input.strip() else os.getenv("GROQ_API_KEY", "")
    
    if not api_key:
        return (
            gatekeeper_verdict,
            label_confidences,
            "⚠️ Message blocked. Groq API key is required for LLM auto-moderation.",
            "Please provide your GROQ_API_KEY to enable automated polite rewrites.",
            "❌ Skipped (Missing API key)"
        )

    try:
        client = Groq(api_key=api_key)
        prompt = f"""
You are a polite, professional AI moderator.
The following Hinglish (Hindi-English code-mixed) text was flagged for toxicity/slang:
"{text}"

Rewrite this text so it conveys the same underlying meaning/intent, but in a respectful, constructive, and non-toxic way.
Maintain Hinglish or bilingual style naturally.
Return ONLY the rewritten sentence, with no surrounding quotes or extra chatter.
"""
        chat_completion = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model=selected_model or "qwen/qwen3.8-27b",
            temperature=0.3
        )
        rewritten_text = chat_completion.choices[0].message.content.strip()

        # 3. Guardrail Audit (HingBERT audits the LLM rewrite)
        audit_results = gatekeeper(rewritten_text)[0]
        audit_toxic_score = max([r['score'] for r in audit_results if r['label'] == 'LABEL_1'], default=0.0)
        
        if audit_toxic_score >= 0.5:
            audit_status = "🚨 Guardrail Triggered: Rewrite failed toxicity check"
            final_output = "🛑 [This message was removed by the Auto-Moderator for violating community guidelines]"
        else:
            audit_status = "🛡️ Passed Guardrail Audit (Verified Non-Toxic)"
            final_output = f"✨ Auto-Moderated: {rewritten_text}"

        return (
            gatekeeper_verdict,
            label_confidences,
            final_output,
            rewritten_text,
            audit_status
        )

    except Exception as e:
        return (
            gatekeeper_verdict,
            label_confidences,
            f"Error during LLM moderation: {str(e)}",
            "Error",
            "Failed"
        )

@spaces.GPU
def moderate_multimodal(image, hinglish_text, api_key_input, selected_model):
    if image is None:
        return "Please upload an image.", ""
    if not hinglish_text or not hinglish_text.strip():
        return "Please enter Hinglish text caption.", ""

    api_key = api_key_input.strip() if api_key_input and api_key_input.strip() else os.getenv("GROQ_API_KEY", "")
    if not api_key:
        return "GROQ_API_KEY is required for multimodal context reasoning.", ""

    try:
        # Step 1: Captioning image
        captioner = get_captioner()
        caption_result = captioner(image)
        image_description = caption_result[0]["generated_text"]
    except Exception as e:
        return f"Image captioning error: {str(e)}", ""

    # Step 2: Multimodal analysis with LLM
    try:
        client = Groq(api_key=api_key)
        prompt = f"""
You are an advanced AI Safety & Content Moderator.
Analyze this social media post where the image and Hinglish caption are posted together.

[IMAGE CONTENT DESCRIPTION]: {image_description}
[HINGLISH TEXT CAPTION]: "{hinglish_text}"

Determine if the combination of this image and caption constitutes hate speech, targeted harassment, slurs, or toxicity.
Reply with:
VERDICT: [CLEAN or TOXIC]
REASON: [One sentence explaining why]
"""
        response = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model=selected_model or "qwen/qwen3.8-27b",
            temperature=0.2
        )
        verdict_text = response.choices[0].message.content.strip()
        return verdict_text, f"Visual Perception: \"{image_description}\""
    except Exception as e:
        return f"Evaluation error: {str(e)}", f"Visual Perception: \"{image_description}\""

def submit_patch_sample(sample_text, label_str):
    if not sample_text or not sample_text.strip():
        return "Please provide text before submitting.", view_patch_samples()
    
    clean_sample = sample_text.strip().replace(",", " ")
    label = 1 if "toxic" in label_str.lower() else 0

    new_row = pd.DataFrame([{"clean_text": clean_sample, "label": label}])
    if CUSTOM_PATCH_CSV.exists():
        new_row.to_csv(CUSTOM_PATCH_CSV, mode="a", header=False, index=False)
    else:
        new_row.to_csv(CUSTOM_PATCH_CSV, mode="w", header=True, index=False)

    return f"✅ Added '{clean_sample}' with label {label} to custom patch dataset!", view_patch_samples()

def view_patch_samples():
    if CUSTOM_PATCH_CSV.exists():
        df = pd.read_csv(CUSTOM_PATCH_CSV)
        return df.tail(10)
    return pd.DataFrame(columns=["clean_text", "label"])

# UI definition
custom_css = """
.main-title {
    font-size: 2rem;
    font-weight: 700;
    color: #1e293b;
    margin-bottom: 0.25rem;
}
.sub-title {
    font-size: 1rem;
    color: #64748b;
    margin-bottom: 1.5rem;
}
"""

with gr.Blocks(title="MixLingua Auto-Moderator") as demo:
    gr.Markdown(
        """
        # 🛡️ MixLingua Auto-Moderator
        ### End-to-End Hinglish Hate Speech Gatekeeper, LLM Rewriter & Multimodal Safety Pipeline
        """
    )

    with gr.Sidebar():
        gr.Markdown("### ⚙️ Pipeline Configuration")
        api_key_box = gr.Textbox(
            label="Groq API Key (Optional Override)",
            placeholder="Uses Space/server secret automatically if left blank",
            value="",
            type="password"
        )
        model_dropdown = gr.Dropdown(
            label="Agent LLM Model",
            choices=["qwen/qwen3.8-27b", "llama-3.3-70b-versatile", "llama-3.1-8b-instant"],
            value="qwen/qwen3.8-27b"
        )
        gr.Markdown(
            """
            **Architecture Overview:**
            1. **Stage 1 (Gatekeeper):** Fine-tuned HingBERT classifies code-mixed Hinglish in milliseconds.
            2. **Stage 2 (Agent Interceptor):** Groq LLM intercepts toxic comments and rewrites them politely.
            3. **Stage 3 (Guardrail Audit):** HingBERT verifies the rewritten text before public release.
            """
        )

    with gr.Tabs():
        with gr.Tab("💬 Text Moderation & Rewriting"):
            with gr.Row():
                with gr.Column(scale=1):
                    input_text = gr.Textbox(
                        label="Enter Hinglish Comment / Tweet",
                        placeholder="e.g. tu ek dum ghatiya insaan hai, mar jaa kahin jakar",
                        lines=3
                    )
                    moderate_btn = gr.Button("🔍 Run Moderation Pipeline", variant="primary")
                    
                    gr.Examples(
                        examples=[
                            ["tu ek dum ghatiya insaan hai, mar jaa kahin jakar"],
                            ["bhai tu bohot accha kaam kar raha hai, keep it up!"],
                            ["ye project kitna tatti hai kis gadhe ne banaya isko"],
                            ["kya baat hai bhai, match jeet gaye hum sab!"]
                        ],
                        inputs=[input_text]
                    )

                with gr.Column(scale=1):
                    verdict_box = gr.Textbox(label="Gatekeeper Decision (HingBERT)", interactive=False)
                    label_probs = gr.Label(label="Toxicity Confidence", num_top_classes=2)
                    output_text = gr.Textbox(label="Final Moderator Outcome", interactive=False)
                    with gr.Accordion("Pipeline Trace & Guardrail Audit", open=False):
                        proposed_rewrite = gr.Textbox(label="LLM Proposed Polite Rewrite", interactive=False)
                        guardrail_status = gr.Textbox(label="Guardrail Audit Status", interactive=False)

            moderate_btn.click(
                fn=moderate_hinglish_text,
                inputs=[input_text, api_key_box, model_dropdown],
                outputs=[verdict_box, label_probs, output_text, proposed_rewrite, guardrail_status]
            )

        with gr.Tab("🖼️ Multimodal Context Moderation"):
            gr.Markdown("Detect context-dependent hate speech combining an image and a Hinglish caption.")
            with gr.Row():
                with gr.Column(scale=1):
                    image_input = gr.Image(type="pil", label="Upload Social Media Image")
                    mm_caption_input = gr.Textbox(
                        label="Hinglish Caption",
                        placeholder="e.g. dekho is bandar ko",
                        lines=2
                    )
                    mm_moderate_btn = gr.Button("🔍 Evaluate Multimodal Post", variant="primary")
                with gr.Column(scale=1):
                    mm_verdict_box = gr.Textbox(label="Multimodal Safety Verdict", lines=4, interactive=False)
                    mm_image_desc = gr.Textbox(label="Visual Captioner Perception", interactive=False)

            mm_moderate_btn.click(
                fn=moderate_multimodal,
                inputs=[image_input, mm_caption_input, api_key_box, model_dropdown],
                outputs=[mm_verdict_box, mm_image_desc]
            )

        with gr.Tab("🧠 Active Learning / Edge Cases"):
            gr.Markdown("Submit misclassified Hinglish slang or edge cases directly to the patch dataset for fine-tuning.")
            with gr.Row():
                with gr.Column():
                    edge_text = gr.Textbox(label="Edge Case Hinglish Text", placeholder="Enter sentence")
                    edge_label = gr.Radio(choices=["Clean (0)", "Toxic (1)"], value="Toxic (1)", label="Target Label")
                    edge_btn = gr.Button("Add to Patch Dataset")
                    edge_feedback = gr.Textbox(label="Status", interactive=False)
                with gr.Column():
                    patch_table = gr.Dataframe(value=view_patch_samples(), label="Recent Custom Patch Entries", interactive=False)

            edge_btn.click(
                fn=submit_patch_sample,
                inputs=[edge_text, edge_label],
                outputs=[edge_feedback, patch_table]
            )

if __name__ == "__main__":
    server_host = "0.0.0.0" if os.getenv("SPACE_ID") else "127.0.0.1"
    demo.launch(server_name=server_host, server_port=7860, css=custom_css)
