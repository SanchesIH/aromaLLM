"""
odor_counterfactuals.py
-----------------------
RDKit-based structural perturbation ("counterfactual") engine for the
ChemDFM odor-attribution app.

Idea: a counterfactual search. We mutate the parent molecule with a library of
small, chemically sensible transforms, re-query the fine-tuned model on each
analog, and keep the analogs whose predicted descriptor set drops the odor you
want gone while retaining the odors you want kept.

Public API
----------
enumerate_analogs(smiles, ...)        -> list[dict] of candidate analogs
score_analog(pred_set, remove, keep)  -> dict with pass/fail + similarity
draw_pair(parent_smiles, child_smiles)-> PNG bytes, changed atoms highlighted
draw_grid(smiles_list, legends)       -> PNG bytes
parse_descriptors(text)               -> normalized set of descriptor strings
"""

from __future__ import annotations

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Draw, rdFMCS
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")


# ---------------------------------------------------------------------------
# 1. Transform library
# ---------------------------------------------------------------------------
# Each entry: (human-readable name, reaction SMARTS, rationale tag)
# These are the kinds of edits that classically move odor character:
# oxidation state of the carbonyl, ester vs. acid, chain length, aromatic
# substitution, and sulfur (thiols dominate an odor profile when present).

TRANSFORMS: list[tuple[str, str, str]] = [
    # --- ester / acid interconversion (fruity <-> sour/acidic) ---
    # Hydrolysis deliberately writes BOTH fragments; the splitter below turns
    # them into two separate candidates (e.g. aspirin -> salicylic acid).
    ("ester hydrolysis",              "[CX3:1](=[OX1:2])[OX2:3][#6:4]>>[C:1](=[O:2])[OX2H1].[OX2H1:3][#6:4]", "deacylation"),
    ("acid -> methyl ester",          "[CX3:1](=[OX1:2])[OX2H1]>>[C:1](=[O:2])OC",         "esterification"),
    ("acid -> ethyl ester",           "[CX3:1](=[OX1:2])[OX2H1]>>[C:1](=[O:2])OCC",        "esterification"),

    # --- carbonyl oxidation state (green/aldehydic <-> alcoholic) ---
    # Both require carbon neighbours so they can't hit an acid or an ester.
    ("aldehyde -> primary alcohol",   "[#6:3][CX3H1:1]=[OX1]>>[#6:3][CX4:1][OX2H1]",       "reduction"),
    ("primary alcohol -> aldehyde",   "[#6:3][CX4H2:1][OX2H1]>>[#6:3][CX3:1]=[OX1]",       "oxidation"),
    ("ketone -> secondary alcohol",   "[#6:3][CX3:1](=[OX1])[#6:2]>>[#6:3][CX4:1]([OX2H1])[#6:2]", "reduction"),

    # --- phenol / ether (phenolic/medicinal <-> sweet/anisic) ---
    ("phenol -> methyl ether",        "[c:1][OX2H1]>>[c:1]OC",                             "O-methylation"),
    ("methyl ether -> phenol",        "[c:1][OX2][CH3]>>[c:1][OX2H1]",                      "O-demethylation"),

    # --- aromatic substitution (adds/removes a ring decoration) ---
    ("aromatic H -> methyl",          "[cH:1]>>[c:1]C",                                    "ring methylation"),
    ("aromatic H -> hydroxyl",        "[cH:1]>>[c:1]O",                                    "ring hydroxylation"),
    ("aromatic H -> methoxy",         "[cH:1]>>[c:1]OC",                                   "ring methoxylation"),

    # --- chain length (homologation shifts fatty/fruity character) ---
    ("methyl -> ethyl (homologate)",  "[CX4H3:1][#6:2]>>[CX4H2:1]([CH3])[#6:2]",           "homologation"),
    ("remove a methyl",               "[CH3][#6:1]>>[#6:1]",                               "demethylation"),

    # --- unsaturation (green/waxy character) ---
    ("saturate C=C",                  "[CX3:1]=[CX3:2]>>[CX4:1][CX4:2]",                   "hydrogenation"),

    # --- sulfur: usually dominates the percept, so good for removal tasks ---
    ("thiol -> alcohol",              "[#6:1][SX2H1]>>[#6:1][OX2H1]",                      "S/O swap"),
    ("alcohol -> thiol",             "[CX4:1][OX2H1]>>[C:1][SX2H1]",                       "O/S swap"),
    ("thioether -> ether",            "[#6:1][SX2:2][#6:3]>>[#6:1][OX2:2][#6:3]",          "S/O swap"),

    # --- nitrogen / halogen decorations ---
    ("aromatic H -> amine",           "[cH:1]>>[c:1]N",                                    "ring amination"),
    ("aromatic H -> chloro",          "[cH:1]>>[c:1]Cl",                                   "halogenation"),
    ("nitrile -> amide",              "[#6:1][CX2]#[NX1]>>[#6:1]C(=O)N",                   "hydration"),
]


def _prepared_reactions():
    out = []
    for name, smarts, tag in TRANSFORMS:
        rxn = AllChem.ReactionFromSmarts(smarts)
        if rxn is None:
            continue
        rxn.Initialize()
        out.append((name, rxn, tag))
    return out


_REACTIONS = _prepared_reactions()


# ---------------------------------------------------------------------------
# 2. Analog enumeration
# ---------------------------------------------------------------------------

def _sanitize(mol):
    try:
        Chem.SanitizeMol(mol)
        return mol
    except Exception:
        return None


def _split_fragments(mol, min_heavy: int = 4):
    """A transform may cut the molecule in two (hydrolysis). Return every
    fragment big enough to be an odorant in its own right."""
    pieces = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    return [p for p in pieces if p.GetNumHeavyAtoms() >= min_heavy]


def enumerate_analogs(
    smiles: str,
    max_per_transform: int = 3,
    max_total: int = 40,
    heavy_atom_delta: int = 4,
    restrict_to_atoms: list[int] | None = None,
):
    """Apply every transform to `smiles` and return unique, valid analogs.

    restrict_to_atoms: if given, only keep products whose reacting atoms were
    inside this atom index list (use it to focus edits on the region your
    attribution chart flagged).
    """
    parent = Chem.MolFromSmiles(smiles)
    if parent is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles!r}")

    parent_canon = Chem.MolToSmiles(parent)
    parent_heavy = parent.GetNumHeavyAtoms()
    seen = {parent_canon}
    analogs = []

    for name, rxn, tag in _REACTIONS:
        if restrict_to_atoms is not None:
            matches = parent.GetSubstructMatches(rxn.GetReactantTemplate(0))
            if not any(set(m) & set(restrict_to_atoms) for m in matches):
                continue

        try:
            products = rxn.RunReactants((parent,))
        except Exception:
            continue

        kept = 0
        for product_tuple in products:
            if kept >= max_per_transform:
                break
            candidates = []
            for product in product_tuple:   # a transform may emit >1 product
                raw = _sanitize(product)
                if raw is not None:
                    candidates.extend(_split_fragments(raw))
            for child in candidates:
                canon = Chem.MolToSmiles(child)
                if canon in seen:
                    continue
                if abs(child.GetNumHeavyAtoms() - parent_heavy) > heavy_atom_delta:
                    continue
                seen.add(canon)
                kept += 1
                analogs.append(
                    {
                        "smiles": canon,
                        "transform": name,
                        "tag": tag,
                        "heavy_atoms": child.GetNumHeavyAtoms(),
                        "formula": rdMolDescriptors.CalcMolFormula(child),
                    }
                )
                if len(analogs) >= max_total:
                    return analogs
    return analogs


# ---------------------------------------------------------------------------
# 3. Descriptor handling and scoring
# ---------------------------------------------------------------------------

def parse_descriptors(text: str) -> set[str]:
    """Turn a model output string into a normalized descriptor set."""
    if not text:
        return set()
    if ":" in text:
        text = text.split(":", 1)[-1]
    out = set()
    for piece in text.replace(";", ",").replace("\n", ",").split(","):
        token = piece.strip().strip(".").lower()
        if token:
            out.add(token)
    return out


def score_analog(parent_set: set[str], child_set: set[str],
                 remove: set[str], keep: set[str] | None = None) -> dict:
    """How well does this analog achieve 'drop `remove`, hold on to `keep`'?

    keep defaults to (parent descriptors - remove).
    Returns a dict you can drop straight into a DataFrame.
    """
    remove = {r.strip().lower() for r in remove if r.strip()}
    keep = keep if keep is not None else (parent_set - remove)

    removed_ok = not (child_set & remove)
    retained = child_set & keep
    lost = keep - child_set
    gained = child_set - parent_set

    retention = len(retained) / len(keep) if keep else 1.0
    # headline score: must drop the target, then reward retention, penalize noise
    score = (1.0 if removed_ok else 0.0) * (retention - 0.1 * len(gained))

    return {
        "target_removed": removed_ok,
        "retained": ", ".join(sorted(retained)) or "-",
        "lost": ", ".join(sorted(lost)) or "-",
        "gained": ", ".join(sorted(gained)) or "-",
        "retention": round(retention, 3),
        "score": round(score, 3),
    }


# ---------------------------------------------------------------------------
# 4. Drawing: parent vs. analog with the changed atoms highlighted
# ---------------------------------------------------------------------------

_RED = (0.95, 0.35, 0.35)
_BLUE = (0.35, 0.55, 0.95)


def _changed_atoms(parent, child):
    """Atoms NOT in the maximum common substructure = what the edit touched."""
    mcs = rdFMCS.FindMCS(
        [parent, child],
        ringMatchesRingOnly=True,
        completeRingsOnly=False,
        timeout=5,
    )
    if not mcs.smartsString:
        return list(range(parent.GetNumAtoms())), list(range(child.GetNumAtoms()))
    patt = Chem.MolFromSmarts(mcs.smartsString)
    pm = parent.GetSubstructMatch(patt)
    cm = child.GetSubstructMatch(patt)
    p_changed = [a.GetIdx() for a in parent.GetAtoms() if a.GetIdx() not in pm]
    c_changed = [a.GetIdx() for a in child.GetAtoms() if a.GetIdx() not in cm]
    return p_changed, c_changed


def _draw_one(mol, highlight, color, legend, size=(380, 300)):
    mol = Chem.Mol(mol)
    AllChem.Compute2DCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DCairo(*size)
    opts = drawer.drawOptions()
    opts.addStereoAnnotation = True
    opts.legendFontSize = 18
    bonds = [
        b.GetIdx()
        for b in mol.GetBonds()
        if b.GetBeginAtomIdx() in highlight and b.GetEndAtomIdx() in highlight
    ]
    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer,
        mol,
        legend=legend,
        highlightAtoms=highlight,
        highlightBonds=bonds,
        highlightAtomColors={i: color for i in highlight},
        highlightBondColors={i: color for i in bonds},
    )
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def draw_pair(parent_smiles: str, child_smiles: str,
              parent_legend: str = "parent", child_legend: str = "analog",
              size=(380, 300)):
    """Return (parent_png_bytes, child_png_bytes) with the edit highlighted."""
    parent = Chem.MolFromSmiles(parent_smiles)
    child = Chem.MolFromSmiles(child_smiles)
    if parent is None or child is None:
        raise ValueError("bad SMILES passed to draw_pair")
    p_hl, c_hl = _changed_atoms(parent, child)
    return (
        _draw_one(parent, p_hl, _RED, parent_legend, size),
        _draw_one(child, c_hl, _BLUE, child_legend, size),
    )


def _score_to_color(score: float, vmax: float):
    """RdBu_r-style: positive -> red, negative -> blue, pale when weak."""
    if vmax <= 0:
        return (1.0, 1.0, 1.0)
    t = max(-1.0, min(1.0, score / vmax))
    if t >= 0:                       # white -> red
        return (1.0, 1.0 - 0.65 * t, 1.0 - 0.65 * t)
    return (1.0 + 0.65 * t, 1.0 + 0.65 * t, 1.0)


def draw_molecule_attribution(smiles: str, atom_scores: dict[int, float],
                              legend: str = "", size=(520, 420)):
    """Draw the parent structure with each atom shaded by its attribution.

    Pair it with map_token_scores_to_atoms() to carry the Captum scores from
    the token chart onto the actual skeleton.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles!r}")
    AllChem.Compute2DCoords(mol)

    vmax = max((abs(v) for v in atom_scores.values()), default=0.0)
    highlight = [a for a in atom_scores if a < mol.GetNumAtoms()]
    colors = {a: _score_to_color(atom_scores[a], vmax) for a in highlight}

    drawer = rdMolDraw2D.MolDraw2DCairo(*size)
    opts = drawer.drawOptions()
    opts.legendFontSize = 18
    opts.highlightRadius = 0.42
    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer, mol, legend=legend,
        highlightAtoms=highlight, highlightAtomColors=colors,
        highlightBonds=[],
    )
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def draw_grid(smiles_list, legends=None, mols_per_row=3, size=(300, 240)):
    """Plain grid image (PNG bytes) for a shortlist of analogs."""
    mols = [Chem.MolFromSmiles(s) for s in smiles_list]
    mols = [m for m in mols if m is not None]
    for m in mols:
        AllChem.Compute2DCoords(m)
    img = Draw.MolsToGridImage(
        mols,
        molsPerRow=mols_per_row,
        subImgSize=size,
        legends=legends or [""] * len(mols),
        useSVG=False,
        returnPNG=True,
    )
    return img.data if hasattr(img, "data") else img


# ---------------------------------------------------------------------------
# 5. Bridge: attribution tokens -> atom indices
# ---------------------------------------------------------------------------
# RDKit numbers atoms in SMILES-parse order, so a plain walk over the string
# gives char-position -> atom-index. That lets you push the attribution scores
# from your Captum chart onto atoms, and then aim the edits there.

_TWO_LETTER = {"Cl", "Br", "Si", "Se", "As", "Te"}


def smiles_char_to_atom(smiles: str) -> dict[int, int]:
    """Map each character position of an atom token to its RDKit atom index."""
    mapping, atom_idx, i, n = {}, 0, 0, len(smiles)
    while i < n:
        ch = smiles[i]
        if ch == "[":                                  # bracket atom
            j = smiles.find("]", i)
            j = n - 1 if j == -1 else j
            for k in range(i, j + 1):
                mapping[k] = atom_idx
            atom_idx += 1
            i = j + 1
        elif smiles[i:i + 2] in _TWO_LETTER:
            mapping[i] = mapping[i + 1] = atom_idx
            atom_idx += 1
            i += 2
        elif ch.isalpha() and ch not in "HD":          # organic subset
            mapping[i] = atom_idx
            atom_idx += 1
            i += 1
        else:                                          # digits, bonds, branches
            i += 1
    return mapping


def map_token_scores_to_atoms(smiles: str, tokens, scores, mode: str = "max"):
    """Aggregate per-token attribution onto atoms.

    tokens/scores: the SMILES-only slice you already build for the chart
    (clean_tokens / smiles_scores). Alignment is a greedy walk, so it tolerates
    whatever sub-word splitting the ChemDFM tokenizer produced.
    """
    char2atom = smiles_char_to_atom(smiles)
    per_atom: dict[int, list[float]] = {}
    cursor = 0
    for tok, score in zip(tokens, scores):
        tok = tok.strip()
        if not tok:
            continue
        start = smiles.find(tok, cursor)
        if start == -1:
            start = smiles.find(tok)            # fall back to first occurrence
            if start == -1:
                continue
        end = start + len(tok)
        cursor = end
        for pos in range(start, end):
            atom = char2atom.get(pos)
            if atom is not None:
                per_atom.setdefault(atom, []).append(float(score))
    agg = max if mode == "max" else (lambda v: sum(v) / len(v))
    return {a: agg(v) if mode != "max" else max(v, key=abs)
            for a, v in per_atom.items()}


def top_attributed_atoms(atom_scores: dict[int, float], k: int = 4) -> list[int]:
    """The k atoms the model leans on hardest — feed to restrict_to_atoms."""
    return [a for a, _ in sorted(atom_scores.items(),
                                 key=lambda kv: abs(kv[1]), reverse=True)[:k]]


# ---------------------------------------------------------------------------
# 6. Orchestration: the counterfactual search
# ---------------------------------------------------------------------------

def propose_edits(
    smiles: str,
    predict_fn,
    remove: set[str] | list[str],
    keep: set[str] | list[str] | None = None,
    max_total: int = 24,
    restrict_to_atoms: list[int] | None = None,
):
    """Full loop: enumerate -> predict -> score -> rank.

    predict_fn(smiles) must return the model's raw descriptor string.
    Returns (parent_descriptor_set, rows) with rows sorted best-first.
    """
    parent_set = parse_descriptors(predict_fn(smiles))
    remove = set(remove) if not isinstance(remove, set) else remove
    keep = set(keep) if keep is not None else None

    rows = []
    for analog in enumerate_analogs(
        smiles, max_total=max_total, restrict_to_atoms=restrict_to_atoms
    ):
        raw = predict_fn(analog["smiles"])
        child_set = parse_descriptors(raw)
        row = {**analog, "predicted": ", ".join(sorted(child_set))}
        row.update(score_analog(parent_set, child_set, remove, keep))
        rows.append(row)

    rows.sort(key=lambda r: (r["target_removed"], r["score"]), reverse=True)
    return parent_set, rows