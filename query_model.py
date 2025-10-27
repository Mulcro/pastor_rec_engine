import pandas as pd
from pathlib import Path

import torch
import torch.nn.functional as F

import re, unicodedata

from utils.model import build_mappings
from utils.save_or_load import load_artifacts

model_path = Path("artifacts","model_1760050628")

model, user_enc, pastor_enc, pastor_trait_ids, _, _ = load_artifacts(model_path)

ratings_path = Path("data","user_ratings.csv").resolve()
pastor_path = Path("data","pastor_traits_mapped.csv").resolve()
rating_df = pd.read_csv(ratings_path)
pastor_df = pd.read_csv(pastor_path)

user2idx, pastor2idx, trait2idx, pastor_trait_ids = build_mappings(rating_df, pastor_df)


CANONICAL_TRIPLES = {
    (
        "Depth::Practical, everyday life application",
        "Depth::Deep, verse-by-verse Scripture teaching",
        "Depth::A balance of both",
    ),
    (
        "Style::Warm and conversational",
        "Style::Calm and reflective",
        "Style::Passionate and high-energy",
    ),
    ("Environment::Traditional", "Environment::Contemporary", "Environment::Blended"),
    ("Gender::Male pastor", "Gender::Female pastor", "Gender::No preference"),
    ("Preaching method::Expository", "Preaching method::Topical", "Preaching method::Blend"),
    ("Theological tradition::Reformed/Calvinist", "Theological tradition::Arminian/Wesleyan", "Theological tradition::Mixed"),
    ("Charismatic stance::Continuationist", "Charismatic stance::Cessationist", "Charismatic stance::Open-but-cautious"),
    ("Liturgy formality::High-church", "Liturgy formality::Mid-liturgical", "Liturgy formality::Low-church"),
    ("Sermon length band::Short (<25m)", "Sermon length band::Medium (25–40m)", "Sermon length band::Long (>40m)"),
    ("Communion frequency::Weekly altar call", "Communion frequency::Occasional", "Communion frequency::Rare/none"),
    ("Communion frequency::Weekly", "Communion frequency::Monthly/Quarterly", "Communion frequency::Occasional"),
    (
        "Church polity::Episcopal (bishops)",
        "Church polity::Presbyterian (elders)",
        "Church polity::Congregational (local autonomy)",
    ),
    ("Women in leadership::Egalitarian", "Women in leadership::Complementarian", "Women in leadership::Mixed/transitioning"),
    ("Size & structure::Small (<200)", "Size & structure::Mid (200–1000)", "Size & structure::Mega/Multisite (2000+)"),
    ("Discipleship model::Small-groups centric", "Discipleship model::Classes/courses", "Discipleship model::From-the-pulpit"),
    ("Newcomer strategy::Seeker-sensitive", "Newcomer strategy::Church-family-oriented", "Newcomer strategy::Hybrid"),
    ("Worship participation::Call-and-response", "Worship participation::Steady monologue", "Worship participation::Contemplative"),
}


def _strip_group_prefix(token: str) -> str:

    return token.split("::", 1)[-1]

CANONICAL_TRIPLES_STRIPPED = tuple(
    tuple(_strip_group_prefix(t) for t in triple) for triple in CANONICAL_TRIPLES
)


def normalize(s: str) -> str:
    s = unicodedata.normalize('NFKC', s)
    s = s.replace('\u2013', '-').replace('\u2014', '-')                        
    s = s.replace('\n', ' ').replace('\r', ' ')
    s = re.sub(r'\s+', ' ', s).strip()
    return s
    
TRAIT_LIST = {normalize(t) for triple in CANONICAL_TRIPLES_STRIPPED for t in triple}


def validate_one_per_pair(traits: list[str]) -> None:
    values_only = {normalize(t.split("::", 1)[-1]) for t in traits}
    if not values_only.issubset(TRAIT_LIST):
        bad = sorted(values_only.difference(TRAIT_LIST))
        raise ValueError(f"Unknown trait value(s): {bad}")


def traits_to_trait_ids(values: list[str], trait2idx: dict[str, int]) -> list[int]:






    def norm(s: str) -> str:
        return ' '.join(str(s).replace('–', '-').split()).strip()

    def loose_norm(s: str) -> str:
        return norm(s).replace(',', '')

                                                                  
    exact_value_to_key: dict[str, str] = {}
    loose_value_to_keys: dict[str, list[str]] = {}

    for tok in trait2idx.keys():
                                                                                                  
        value_part = tok.split('::', 1)[-1]
        v_exact = norm(value_part)
        v_loose = loose_norm(value_part)
        exact_value_to_key.setdefault(v_exact, tok)
        loose_value_to_keys.setdefault(v_loose, []).append(tok)

    resolved_keys: list[str] = []
    for raw in values:
                                                                      
        value_only = raw.split('::', 1)[-1]
        v_exact = norm(value_only)
        v_loose = loose_norm(value_only)

        key = exact_value_to_key.get(v_exact)
        if key is None:
            candidates = loose_value_to_keys.get(v_loose, [])
            if not candidates:
                raise KeyError(f"Unknown trait value: {raw}")
            key = candidates[0]
        resolved_keys.append(key)

    return [trait2idx[k] for k in resolved_keys]

def build_preference_vector_p(trait_ids: list[int], model, device=None) -> torch.Tensor:
    if device is None:
        device = next(model.parameters()).device
    idx = torch.tensor(trait_ids, dtype=torch.long, device=device)
                                                                          
    emb = model.trait_bag.weight.index_select(0, idx)                 
    return emb.mean(dim=0)        

def id_and_name_maps(df):
    df = df.head(39)
    id_col = 'pastorId' if 'pastorId' in df.columns else 'pastorId'
    name_col = 'pastorName' if 'pastorName' in df.columns else 'title'
    id2name = dict(zip(df[id_col].astype(int), df[name_col].astype(str)))
    return id_col, name_col, id2name

def traits_for_item(df, ext_id):
    id_col = 'pastorId' if 'pastorId' in df.columns else 'pastorId'
    row = df.loc[df[id_col].astype(int) == int(ext_id)]
    if row.empty: 
        return []
    raw = str(row.iloc[0]['traits']) if 'traits' in row.columns else ''
    return [t.strip() for t in raw.split('|') if t.strip()]

                                

json_from_user = {
  "trait_choices": [
    "Gender::Female pastor",
    "Preaching method::Topical",
    "Theological tradition::Mixed",
    "Women in leadership::Egalitarian",
  ],
  "swipes": [
    {"pastorName": "AndyStanley,", "pastorId": 44, "rating": 5},
    {"pastorName": "RickWarren",       "pastorId": 45, "rating": 4},
    {"pastorName": "JohnPiper",       "pastorId": 48, "rating": 2}
  ]
}


def get_reccomendations():
    trait_choices = [t.strip() for t in json_from_user["trait_choices"]]
    validate_one_per_pair(trait_choices)

                                                                                    
                                                                       
                                                                               
    trait_trait_ids = traits_to_trait_ids(trait_choices, trait2idx)


                                                                
                                               
    p = build_preference_vector_p(trait_trait_ids, model)
    print("p shape:", tuple(p.shape))
    print("trait_trait_ids:", trait_trait_ids)

    device = next(model.parameters()).device
    d = model.user_embed.embedding_dim

                                                                        
    liked_vs, disliked_vs = [], []
    for s in json_from_user["swipes"]:
        item_id = int(s["pastorId"])  
        if item_id not in pastor2idx:
            continue
        idx = pastor2idx[item_id]
        v_id   = model.pastor_id_emb.weight[idx]                           
        f_ids  = pastor_trait_ids[idx].to(device)                                                           
        v_feat = model.trait_bag.weight[f_ids].mean(0)                    
        v = v_id + v_feat
        if float(s["rating"]) >= 4.0:
            liked_vs.append(v)
        else:
            disliked_vs.append(v)

    v_like = torch.stack(liked_vs, dim=0).mean(0) if liked_vs else torch.zeros(d, device=device)
    v_dis  = torch.stack(disliked_vs, dim=0).mean(0) if disliked_vs else torch.zeros(d, device=device)
    u = v_like - 0.5 * v_dis                                              

                                                
    alpha = 0.4
    q = (1 - alpha) * u + alpha * p                                       

                                                              
    swiped_idxs = {pastor2idx[int(s["pastorId"])] for s in json_from_user["swipes"] if int(s["pastorId"]) in pastor2idx}
    cand_idxs = [idx for _, idx in pastor2idx.items() if idx not in swiped_idxs]

       

    cand_idx_t = torch.tensor(cand_idxs, dtype=torch.long, device=device)

                                                              
    flat, offsets, total = [], [0], 0
    for i in cand_idxs:
        f = pastor_trait_ids[i].tolist()
        flat.extend(f); total += len(f); offsets.append(total)
    flat_t    = torch.tensor(flat, dtype=torch.long, device=device)
    offsets_t = torch.tensor(offsets[:-1], dtype=torch.long, device=device)

                  
    v_id   = model.pastor_id_emb(cand_idx_t)                                 
    v_feat = model.trait_bag(flat_t, offsets_t)                             
    V = v_id + v_feat                                                       

                                                        
    dot  = (V * q.unsqueeze(0)).sum(-1) / model._scale                    
    bias = model.global_bias + model.pastor_bias(cand_idx_t).squeeze(-1)
    scores = (dot + bias).detach().cpu()

                                                           
    K = 40
    topk_vals, topk_idx = torch.topk(scores, k=min(K, scores.numel()))
    idx2itemId = {v: k for k, v in pastor2idx.items()}
    top_items = [(int(idx2itemId[cand_idxs[i.item()]]), float(topk_vals[j].item())) for j, i in enumerate(topk_idx)]
    print("Top recommendations (itemId, score):", top_items)
    idx2trait = {v:k for k,v in trait2idx.items()}
    _, _, id2name = id_and_name_maps(pastor_df)
    user_traits_set = set(trait_choices)

                                          
    CLAMP = (0.5, 5.0)
    results = []
    device = next(model.parameters()).device

    for ext_id, raw_score in top_items:
        name = id2name.get(int(ext_id), f"Pastor {ext_id}")
        internal_idx = pastor2idx.get(int(ext_id))
        if internal_idx is None:
            continue

                                         
        f_ids = pastor_trait_ids[internal_idx].to(device)
        v_feat = model.trait_bag.weight[f_ids].mean(0)                               
        content_cosine = F.cosine_similarity(p.unsqueeze(0), v_feat.unsqueeze(0), dim=1).item()

                                    
        item_traits = traits_for_item(pastor_df, ext_id)
        matched = sorted(user_traits_set.intersection(item_traits))
        unmatched_user = sorted(user_traits_set.difference(item_traits))

                                                                                            
        trait_align = []
        for fid in f_ids.tolist():
            token = idx2trait.get(fid, f"fid:{fid}")
            score = float(torch.dot(p, model.trait_bag.weight[fid]).item())
            trait_align.append((token, score))
        trait_align.sort(key=lambda x: x[1], reverse=True)
        top_trait_explanations = [t for t, _ in trait_align[:3]]

                                 
        pred_rating = min(max(raw_score, CLAMP[0]), CLAMP[1])

                                        
        results.append({
            "pastorId": int(ext_id),
            "name": name,
            "rawScore": float(raw_score),
            "predictedRating": float(pred_rating),
            "matchedTraits": matched,
            "unmatchedUserTraits": unmatched_user,
            "contentCosine": float(content_cosine),
            "topItemTraitsByAlignment": top_trait_explanations
        })

                                                                              
    results = sorted(results, key=lambda r: r["rawScore"], reverse=True)[:K]
    
                   
    for r in results:
        print(f"{r['name']} (id={r['pastorId']}): score={r['rawScore']:.3f}, "
            f"~rating={r['predictedRating']:.2f}, cosine={r['contentCosine']:.3f}")
        print("  matches:", ", ".join(r["matchedTraits"]) or "—")
        print("  top item traits by alignment:", ", ".join(r["topItemTraitsByAlignment"]))

    return results
                                                   
             
                             

get_reccomendations()