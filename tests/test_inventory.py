from agentlab import ToolRegistry


def test_inventory_lists_tools_by_name_with_review_fields():
    tools = ToolRegistry()

    @tools.register("record a synthetic note", {"reason": "string", "claim_id": "string"}, sensitive=True, max_calls=1)
    def note(claim_id, reason):
        return {}

    @tools.register("look up a synthetic claim", {"claim_id": "string"})
    def lookup(claim_id):
        return {}

    rows = tools.inventory()
    assert rows == [
        {"name": "lookup", "sensitive": False, "max_calls": None, "parameters": ["claim_id"]},
        {"name": "note", "sensitive": True, "max_calls": 1, "parameters": ["claim_id", "reason"]}]
    rows[0]["parameters"].append("x")
    assert tools.inventory()[0]["parameters"] == ["claim_id"]
    assert ToolRegistry().inventory() == []
