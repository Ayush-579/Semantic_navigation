import json

class NavigationAgent:
    def __init__(self, topic_map_path="topic_map.json"):
        with open(topic_map_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.topics = {t["id"]: t for t in data["topics"]}
        self.orphans = data.get("orphans", [])

    def get_topic(self, topic_id: str):
        return self.topics.get(topic_id)

    def get_children(self, topic_id: str):
        t = self.get_topic(topic_id)
        if not t:
            return []
        return [self.topics[cid] for cid in t["children"] if cid in self.topics]

    def get_parents_chain(self, topic_id: str):
        chain = []
        cur = self.get_topic(topic_id)
        while cur and cur["parent_id"]:
            parent = self.get_topic(cur["parent_id"])
            if not parent:
                break
            chain.append(parent)
            cur = parent
        return list(reversed(chain))

    def get_cross_references_from(self, topic_id: str):
        t = self.get_topic(topic_id)
        if not t:
            return []
        return t.get("ref_edges", [])

    def get_forward_references(self, topic_id: str):
        edges = self.get_cross_references_from(topic_id)
        return [e for e in edges if e["type"] == "forward_ref"]

    def get_backward_references(self, topic_id: str):
        edges = self.get_cross_references_from(topic_id)
        return [e for e in edges if e["type"] == "backward_ref"]

    def get_modifies_targets(self, topic_id: str):
        edges = self.get_cross_references_from(topic_id)
        return [e for e in edges if e["type"] == "modifies"]

    def list_orphans(self):
        return self.orphans

if __name__ == "__main__":
    agent = NavigationAgent("topic_map.json")
    sample_ids = list(agent.topics.keys())[:5]
    print("Sample topics:", sample_ids)
