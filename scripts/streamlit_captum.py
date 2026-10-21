import os
os.environ["BNB_CUDA_VERSION"] = "130"

import torch
import pandas as pd
import streamlit as st
import plotly.express as px
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from captum.attr import LayerIntegratedGradients

st.set_page_config(page_title="ChemDFM Attribution Explainer", layout="wide")
st.title("ChemDFM SMILES Odor Attribution")
st.write("Enter a SMILES string below to generate the interactive chart.")

@st.cache_resource
def load_ai_environment():
    base_dir = r"C:\Users\igorh\OneDrive\Documents\SOFIA\aromaLLM"
    model_save_dir = os.path.join(base_dir, "chemdfm_finetuned")

    tokenizer = AutoTokenizer.from_pretrained(model_save_dir, trust_remote_code=True)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    max_memory = {0: "6.5GiB", "cpu": "24GiB"}

    base_model = AutoModelForCausalLM.from_pretrained(
        "OpenDFM/ChemDFM-v1.5-8B",
        quantization_config=bnb_config,
        device_map="auto",
        max_memory=max_memory,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16
    )

    model = PeftModel.from_pretrained(base_model, model_save_dir)
    model.eval()

    def forward_func(input_ids, attention_mask):
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.logits[:, -1, :]

    embedding_layer = model.base_model.model.model.embed_tokens
    lig = LayerIntegratedGradients(forward_func, embedding_layer)
    
    return tokenizer, model, lig

with st.spinner("Loading models into VRAM..."):
    tokenizer, model, lig = load_ai_environment()

def analyze_smiles_attribution(smiles_string, n_steps=20):
    smiles_string = smiles_string.strip()
    
    # 1. Build the full prompt in the background
    prefix = "\nHuman: Output ONLY a comma-separated list of odor descriptors for this SMILES, with no introductory text: "
    suffix = " \nAssistant:"
    formatted_prompt = f"{prefix}{smiles_string}{suffix}"
    
    inputs = tokenizer(formatted_prompt, return_tensors="pt", clean_up_tokenization_spaces=False).to("cuda")
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]

    with torch.no_grad():
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=50,
            do_sample=False,
            repetition_penalty=1.2,
            pad_token_id=tokenizer.eos_token_id
        )
        new_token_ids = output_ids[0][input_ids.shape[-1]:]
        raw_prediction = tokenizer.decode(new_token_ids, skip_special_tokens=True).strip()

        if ":" in raw_prediction:
            raw_prediction = raw_prediction.split(":", 1)[-1].strip()
            
        items = [item.strip() for item in raw_prediction.split(",")]
        unique_items = []
        for item in items:
            clean_item = item.replace(".", "").strip()
            if clean_item and clean_item.lower() not in [u.lower() for u in unique_items]:
                unique_items.append(clean_item)
                
        full_prediction = ", ".join(unique_items)
        if not full_prediction:
            full_prediction = raw_prediction

        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[:, -1, :]
        predicted_token_id = torch.argmax(logits, dim=-1).item()

    # Calculate Attributions
    attributions, delta = lig.attribute(
        inputs=input_ids,
        additional_forward_args=(attention_mask,),
        target=predicted_token_id,
        n_steps=n_steps,
        return_convergence_delta=True
    )

    attributions_sum = attributions.sum(dim=-1).squeeze(0)
    attributions_normalized = attributions_sum / torch.norm(attributions_sum)

    tokens = tokenizer.convert_ids_to_tokens(input_ids[0])
    scores = attributions_normalized.cpu().tolist()
    clean_tokens = [t.replace('Ġ', ' ').strip() for t in tokens]
    
    # --- Create FULL Prompt Dataframe ---
    full_token_labels = [f"{i}: {t}" for i, t in enumerate(clean_tokens)]
    df_full = pd.DataFrame({
        "ID": list(range(len(full_token_labels))),
        "Token": full_token_labels,
        "Attribution Score": scores
    })
    
    # --- Slice out ONLY the SMILES tokens ---
    prefix_ids = tokenizer(prefix, return_tensors="pt")["input_ids"][0]
    start_idx = len(prefix_ids)
    
    suffix_ids = tokenizer(suffix, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    end_idx = len(clean_tokens) - len(suffix_ids)
    
    if start_idx >= end_idx:
        start_idx = 0
        end_idx = len(clean_tokens)
        
    smiles_tokens = clean_tokens[start_idx:end_idx]
    smiles_scores = scores[start_idx:end_idx]
    
    smiles_token_labels = [f"{i}: {t}" for i, t in enumerate(smiles_tokens)]
    
    df_smiles = pd.DataFrame({
        "ID": list(range(len(smiles_token_labels))),
        "Token": smiles_token_labels,
        "Attribution Score": smiles_scores
    })
    
    return df_smiles, df_full, delta.item(), full_prediction

# --- UI Layout ---
user_smiles = st.text_input("Enter SMILES", value="CC(=O)OC1=CC=CC=C1C(=O)O")
user_true_odors = st.text_input("Enter True Odors (Optional - Will appear on chart but model cannot see this)", value="")

# Persistent memory keys
if "df_smiles" not in st.session_state:
    st.session_state.df_smiles = None
if "df_full" not in st.session_state:
    st.session_state.df_full = None
if "predicted_token" not in st.session_state:
    st.session_state.predicted_token = None
if "delta" not in st.session_state:
    st.session_state.delta = None

if st.button("Analyze"):
    with st.spinner("Calculating gradients..."):
        try:
            df_smiles, df_full, delta, predicted_token = analyze_smiles_attribution(user_smiles)
            
            # Save all components into session state so they survive the toggle clicks
            st.session_state.df_smiles = df_smiles
            st.session_state.df_full = df_full
            st.session_state.predicted_token = predicted_token
            st.session_state.delta = delta
            
        except Exception as e:
            st.error(f"An error occurred: {e}")

# If we have analyzed data, draw the UI elements stably outside the button scope
if st.session_state.df_smiles is not None:
    st.markdown("---")
    
    # Delta score scale component (Guaranteed to stay locked on screen now)
    col1, col2 = st.columns(2)
    with col1:
        st.metric(label="Convergence Delta", value=f"{st.session_state.delta:.4f}")
    with col2:
        if st.session_state.delta < 0.05:
            st.success("Status: Excellent (High Trust)")
        elif st.session_state.delta < 0.1:
            st.warning("Status: Acceptable (Moderate Trust)")
        else:
            st.error("Status: Poor (Increase n_steps)")
            
    # Chart Selection Toggle (Default is SMILES Only)
    view_mode = st.radio("Chart View Target:", ["SMILES Only", "Complete Prompt Input"], horizontal=True)
    
    active_df = st.session_state.df_smiles if view_mode == "SMILES Only" else st.session_state.df_full
    
    # Render Plotly bar chart
    fig = px.bar(active_df, x="Token", y="Attribution Score", 
                 title="ChemDFM Token Attribution Scores",
                 color="Attribution Score", 
                 color_continuous_scale="RdBu_r")
    
    fig.update_layout(
        xaxis_tickangle=-45,
        xaxis=dict(
            tickmode='array', 
            tickvals=active_df['Token'], 
            ticktext=active_df['Token'],
            categoryorder='array',               # Force the x-axis to keep the exact dataframe order
            categoryarray=active_df['Token']
        ),
        margin=dict(b=180)                       # Add bottom margin space for the annotation text
    )
    
    # Prepare annotation text
    annotation_text = f"<b>Predicted Odors:</b> {st.session_state.predicted_token}"
    if user_true_odors.strip():
        annotation_text += f"<br><b>True Odors:</b> {user_true_odors.strip()}"
    
    # Add odors annotation at the bottom
    fig.add_annotation(
        text=annotation_text,
        xref="paper", yref="paper",
        x=0.5, y=-0.4,
        xanchor="center", yanchor="top",
        showarrow=False,
        font=dict(size=14)
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("### Odor Labels")
    st.info(f"**Predicted:** {st.session_state.predicted_token}")
    if user_true_odors.strip():
        st.success(f"**True:** {user_true_odors.strip()}")
    
    # Save Image Button dynamically responds to whatever chart layout is active
    try:
        img_bytes = fig.to_image(format="png")
        file_suffix = view_mode.replace(" ", "_").lower()
        st.download_button(
            label=f"Save {view_mode} Image",
            data=img_bytes,
            file_name=f"attribution_plot_{file_suffix}.png",
            mime="image/png"
        )
    except ValueError:
        st.error("Save failed. Please ensure 'kaleido' is installed (run `pip install kaleido`).")