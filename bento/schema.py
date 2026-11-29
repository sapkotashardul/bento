"""Only a finite serialization-channel guarantee; not semantic non-inference."""
import json
from pathlib import Path

ACTIONS=frozenset({"PREFER","AVOID","RANK_LAST"})


class FeatureSchema:
    def __init__(self,path):
        self.data=json.loads(Path(path).read_text())
        self.features=self.data["views"]

    def validate(self,view,entries):
        if view not in self.features or type(entries) is not list:
            raise ValueError("enum_view")
        seen=set()
        result=[]
        for e in entries:
            if (type(e) is not dict or set(e)!={"feature","action"}
                or type(e["feature"]) is not str or e["feature"] not in self.features[view]
                or type(e["action"]) is not str or e["action"] not in ACTIONS):
                raise ValueError("invalid_enum")
            # A feature cannot carry conflicting actions or repetition encoding.
            if e["feature"] in seen: raise ValueError("duplicate_enum_feature")
            seen.add(e["feature"])
            result.append({"feature":e["feature"],"action":e["action"]})
        return sorted(result,key=lambda x:x["feature"])

