"""
Paste-in block for your ChemDFM Streamlit app.

Put odor_counterfactuals.py next to your app file, then apply the four
sections below in order. Section markers tell you exactly where each goes.
"""

# =============================================================================
# SECTION 1 — add near your other imports
# =============================================================================
from odor_counterfactuals import (
    propose_edits, parse_descriptors, draw_pair, draw_grid,
    draw_molecule_attribution, map_token_scores_to_atoms, top_attributed_atoms,
)


# =============================================================================
# SECTION 2 — add once, right after the `with st.spinner("Loading models...")`
#             block, so `tokenizer` and `model` already exist
# =============================================================================
@st.cache_data(show_spinner=False)
def predict_odors(smiles_string: str) -> str:
    """Thin predictor reusing your generation settings, so the counterfactual
    loop and the attribution chart agree on what the model says."""
    prefix = ("\nHuman: Output ONLY a comma-separated list of odor descriptors "
              "for this SMILES, with no introductory text: ")
    suffix = " \nAssistant:"
    inputs = tokenizer(f"{prefix}{smiles_string}{suffix}",
                       return_tensors="pt",
                       clean_up_tokenization_spaces=False).to("cuda")
    with torch.no_grad():
        out = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=50,
            do_sample=False,
            repetition_penalty=1.2,
            pad_token_id=tokenizer.eos_token_id,
        )
    text = tokenizer.decode(out[0][inputs["input_ids"].shape[-1]:],
                            skip_special_tokens=True).strip()
    return text.split(":", 1)[-1].strip() if ":" in text else text


# =============================================================================
# SECTION 3 — inside `if st.button("Analyze"):`, add one line in the try block
#             so the analysed SMILES is pinned. Without this, editing the text
#             box after analysing makes the chart and the edits disagree.
# =============================================================================
#     st.session_state.df_smiles = df_smiles
#     st.session_state.df_full = df_full
#     st.session_state.predicted_token = predicted_token
#     st.session_state.delta = delta
st.session_state.analyzed_smiles = user_smiles.strip()      # <-- ADD THIS LINE


# =============================================================================
# SECTION 4 — append at the bottom, INSIDE the existing
#             `if st.session_state.df_smiles is not None:` block
#             (keep the same one-level indentation as the chart code)
# =============================================================================

# ---- 4a. the molecule itself, shaded by attribution -------------------------
st.markdown("---")
st.markdown("### Structure")

parent_smiles = st.session_state.get("analyzed_smiles", user_smiles.strip())
df_s = st.session_state.df_smiles
tokens = [t.split(": ", 1)[-1] for t in df_s["Token"]]
atom_scores = map_token_scores_to_atoms(
    parent_smiles, tokens, df_s["Attribution Score"].tolist())

struct_col, legend_col = st.columns([3, 1])
with struct_col:
    try:
        struct_png = draw_molecule_attribution(
            parent_smiles, atom_scores, legend=parent_smiles)
        st.image(struct_png, use_container_width=True)
        st.download_button("Save structure image", data=struct_png,
                           file_name="structure_attribution.png",
                           mime="image/png")
    except ValueError as e:
        st.warning(f"Could not render structure: {e}")
with legend_col:
    st.caption("Atom shading uses the same RdBu_r scale as the chart: "
               "red = pushes the prediction, blue = pulls against it.")
    if atom_scores:
        st.caption(f"Most-attributed atoms: {top_attributed_atoms(atom_scores, 5)}")

# ---- 4b. counterfactual editor ---------------------------------------------
st.markdown("---")
st.markdown("## Counterfactual editor")
st.caption("Propose structural edits and re-run the model on each analog.")

parent_odors = parse_descriptors(st.session_state.predicted_token)

col_a, col_b = st.columns(2)
with col_a:
    to_remove = st.multiselect("Odor(s) to remove", sorted(parent_odors))
with col_b:
    to_keep = st.multiselect("Odor(s) to keep", sorted(parent_odors),
                             default=sorted(parent_odors - set(to_remove)))

focus = st.checkbox(
    "Only edit the atoms the attribution chart flagged", value=False,
    help="Restricts transforms to the top-attributed atoms shown above.")
budget = st.slider("Max analogs to evaluate", 4, 40, 12,
                   help="Each analog costs one generation pass.")

if st.button("Propose edits") and to_remove:
    restrict = top_attributed_atoms(atom_scores, k=5) if focus else None
    if restrict:
        st.caption(f"Focusing on atom indices {restrict}")
    with st.spinner("Enumerating analogs and re-querying the model..."):
        try:
            _, rows = propose_edits(
                parent_smiles, predict_odors,
                remove=set(to_remove), keep=set(to_keep) or None,
                max_total=budget, restrict_to_atoms=restrict,
            )
            st.session_state.cf_rows = rows
        except Exception as e:
            st.error(f"Counterfactual search failed: {e}")

# ---- 4c. results: table, best pair, and the full candidate grid -------------
if st.session_state.get("cf_rows"):
    rows = st.session_state.cf_rows
    hits = [r for r in rows if r["target_removed"]]
    if hits:
        st.success(f"{len(hits)} of {len(rows)} analogs dropped the target odor.")
    else:
        st.warning(f"None of the {len(rows)} analogs dropped it. "
                   "Try a larger budget, or untick the atom focus.")

    st.dataframe(
        pd.DataFrame(rows)[["transform", "smiles", "formula", "predicted",
                            "target_removed", "lost", "gained", "score"]],
        use_container_width=True,
    )

    # best candidate, parent vs analog, edit highlighted
    st.markdown("### Best candidate")
    best = rows[0]
    p_png, c_png = draw_pair(parent_smiles, best["smiles"],
                             parent_legend="parent",
                             child_legend=best["transform"])
    left, right = st.columns(2)
    with left:
        st.image(p_png, caption=f"Parent — {', '.join(sorted(parent_odors))}")
    with right:
        st.image(c_png, caption=f"{best['transform']} — {best['predicted']}")
    st.info(f"**Edit:** {best['transform']}  \n"
            f"**Lost:** {best['lost']}  **Gained:** {best['gained']}")
    st.download_button("Save best-candidate image", data=c_png,
                       file_name="best_candidate.png", mime="image/png")

    # every candidate at a glance
    st.markdown("### All proposed changes")
    show = rows[:12]
    grid_png = draw_grid(
        [r["smiles"] for r in show],
        [f"{r['transform']} | {r['predicted'][:40]}" for r in show],
        mols_per_row=3,
    )
    st.image(grid_png, use_container_width=True)
    st.download_button("Save candidate grid", data=grid_png,
                       file_name="candidate_grid.png", mime="image/png")