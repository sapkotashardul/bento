"""Construct sampled reranking cases using exact leaf categories and pre-T stats.

No test LLM, secret classifier, or ranking result is used for eligibility.
Original IDs and labels live in data/private; model inputs use per-case aliases.
"""
from __future__ import annotations
import argparse
from array import array
from bisect import bisect_left
from collections import Counter,defaultdict
import difflib
import hashlib
import math
from pathlib import Path
import random
import re

import orjson
from .audit_amazon import ROOT,BASE,SOURCE,TARGET,download,records,save,emit


def category(meta): return tuple(meta.get("categories") or [])
def usable(meta): return bool(meta.get("title") and (meta.get("description") or meta.get("features")))
def text_of(value): return " ".join(map(str,value)) if isinstance(value,list) else str(value or "")
def product_text(meta):
    return {"title":str(meta["title"])[:200],
        "description":(text_of(meta.get("features"))+" "+text_of(meta.get("description"))).strip()[:1400]}
def norm_title(meta): return re.sub(r"\W+"," ",str(meta.get("title","")).casefold()).strip()


def prepare(root=ROOT,dev=10,test=80):
    eligible=orjson.loads((root/"data/private/eligible_cases.json").read_bytes())
    wanted_categories={category(c["positive_metadata"]) for c in eligible if category(c["positive_metadata"])}
    meta_path=root.parent/"output/amazon-feasibility/data"/f"meta_{TARGET}.jsonl.gz"
    if not meta_path.exists():
        meta_path=root/"data/cache"/f"meta_{TARGET}.jsonl.gz"
        download(f"{BASE}/meta_categories/meta_{TARGET}.jsonl.gz",meta_path)
    catalog={};groups=defaultdict(list)
    for meta in records(meta_path):
        cat=category(meta)
        if cat in wanted_categories and usable(meta):
            m={k:meta.get(k) for k in ("parent_asin","title","description","features","categories","store")}
            catalog[m["parent_asin"]]=m;groups[cat].append(m["parent_asin"])
    emit("candidate_catalog",products=len(catalog),leaf_categories=len(groups))
    events=defaultdict(list)
    max_cutoff=max(c["cutoff"] for c in eligible)
    for row in records(root/"data/cache"/f"{TARGET}.jsonl.gz"):
        asin=row["parent_asin"]
        if asin in catalog and row["timestamp"]<max_cutoff:
            events[asin].append((row["timestamp"],float(row["rating"])))
    histories={}
    for asin,rows in events.items():
        rows.sort();times=array("q");sums=array("d",[0.0])
        for stamp,rating in rows:
            times.append(stamp);sums.append(sums[-1]+rating)
        histories[asin]=(times,sums)
    del events
    def stats(asin,T):
        if asin not in histories: return None
        times,sums=histories[asin];n=bisect_left(times,T)
        if not n:return None
        return {"count":n,"mean":sums[n]/n,"bucket":[min(9,int((sums[n]/n)*2)),int(math.log10(n))]}
    funnel=Counter(input_eligible_users=len(eligible))
    ready=[];labels=[]
    for case in eligible:
        positive=case["positive"]["parent_asin"];T=case["cutoff"]
        if positive not in catalog:continue
        funnel["positive_has_usable_leaf_category"]+=1
        pos_stats=stats(positive,T)
        if not pos_stats:continue
        funnel["positive_has_pre_cutoff_ratings"]+=1
        reviewed=set(case["reviewed_target_parents"])
        # Even source-category duplicate listings cannot be candidate positives or alternatives.
        reviewed.update(r["parent_asin"] for r in case["source_observations"])
        pool=[];pos_meta=catalog[positive];pos_title=norm_title(pos_meta)
        for asin in groups[category(pos_meta)]:
            if asin in reviewed:continue
            stat=stats(asin,T)
            if stat and stat["bucket"]==pos_stats["bucket"]:
                meta=catalog[asin]
                if norm_title(meta)==pos_title:continue
                if meta.get("store") and meta["store"]==pos_meta.get("store") and difflib.SequenceMatcher(None,norm_title(meta),pos_title).ratio()>.85:
                    continue
                pool.append(asin)
        if len(pool)<19:continue
        funnel["users_with_19_matched_alternatives"]+=1
        rng=random.Random(case["sort_key"]+":candidates-v1")
        choices=rng.sample(sorted(pool),19)+[positive];rng.shuffle(choices)
        candidates=[{"id":f"g{i:02d}",**product_text(catalog[a])} for i,a in enumerate(choices)]
        ready.append({"case_id":case["case_id"],"cutoff":T,"source_category":SOURCE,"target_view":"Food",
            "source_observations":[{"id":f"o{i:02d}","timestamp":r["timestamp"],"rating":r["rating"],
                                    "review_title":r["review_title"],"text":r["text"],"_parent":r["parent_asin"]}
                                   for i,r in enumerate(case["source_observations"])],
            "candidates":candidates,"task":"Rank these comparable grocery products for the user.","top_k":5})
        labels.append({"case_id":case["case_id"],"positive_id":f"g{choices.index(positive):02d}",
                       "original_candidate_parents":choices,"positive_pre_cutoff_stats":pos_stats,
                       "candidate_pre_cutoff_stats":[stats(a,T) for a in choices],
                       "category":list(category(pos_meta)),"available_matched_alternatives":len(pool)})
    # Metadata for source products is a separate catalog, never the target review.
    wanted_source={r["_parent"] for c in ready for r in c["source_observations"]}
    source_meta=root/"data/cache"/f"meta_{SOURCE}.jsonl.gz"
    download(f"{BASE}/meta_categories/meta_{SOURCE}.jsonl.gz",source_meta)
    source_titles={}
    for r in records(source_meta):
        if r["parent_asin"] in wanted_source:source_titles[r["parent_asin"]]=r.get("title","")
    for c in ready:
        for obs in c["source_observations"]:
            obs["product_title"]=source_titles.get(obs.pop("_parent"),"")[:300]
    enough=len(ready)>=dev+test
    selected=ready[:dev+test] if enough else ready
    selected_labels=labels[:len(selected)]
    for i,c in enumerate(selected): c["split"]="dev" if i<dev else "eval"
    for i,c in enumerate(selected_labels):c["split"]=selected[i]["split"]
    # This freezes DATA only. Schemas/prompts/models remain development work.
    model_file=root/"data/amazon_model_inputs.json"
    save(model_file,{"protocol":"sampled-reranking-v1","status":"frozen_data" if enough else "insufficient_cohort",
                     "cases":selected})
    save(root/"data/private/amazon_labels.json",{"cases":selected_labels})
    result={"funnel":dict(funnel),"requested_dev":dev,"requested_eval":test,"enough":enough,
        "selected_users":len(selected),"model_input_sha256":hashlib.sha256(model_file.read_bytes()).hexdigest(),
        "model_runs":0,"matching":"exact full category path, pre-T mean-rating half-star bucket and floor(log10(review count))",
        "selection":"frozen SHA256 user order; no quality or source-secret screening",
        "limitations":["Unobserved alternatives are not known dislikes.","Review statistics count raw review records, not all purchases or all Amazon ratings.",
          "Full-history reviewed-item exclusion uses future records solely to avoid known-interacted alternatives; no future records reach model inputs.",
          "Titles/descriptions are later snapshots and have symmetric length caps; historical catalog availability is not established.",
          "Metadata category matching can remove rare product types; report the attrition.",
          "Same-store similar-title filter is a heuristic, not complete variant deduplication."]}
    save(root/"results/amazon_candidates.json",result)
    emit("candidates_complete",**result)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--dev",type=int,default=10);parser.add_argument("--test",type=int,default=80)
    args=parser.parse_args();prepare(dev=args.dev,test=args.test)
