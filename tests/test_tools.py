import pytest

from agentlab.tools import ToolRegistry


@pytest.fixture
def registry():
    reg = ToolRegistry()

    @reg.register("add two numbers", {"a": "number", "b": "number"})
    def add(a, b):
        return a + b

    @reg.register("fail loudly", {})
    def boom():
        raise RuntimeError("kaput")

    return reg


def test_register_and_call(registry):
    assert registry.call("add", {"a": 2, "b": 3}) == "5"


def test_duplicate_name_rejected(registry):
    with pytest.raises(ValueError):
        registry.register("another adder", {"a": "number"}, name="add")(lambda a: a)


def test_unknown_tool_returns_error_text(registry):
    assert "unknown tool" in registry.call("multiply", {"a": 1})


def test_missing_argument_reported(registry):
    assert "missing arguments" in registry.call("add", {"a": 1})


def test_unexpected_argument_reported(registry):
    assert "unexpected arguments" in registry.call("add", {"a": 1, "b": 2, "c": 3})


def test_non_dict_arguments_rejected(registry):
    assert "must be an object" in registry.call("add", [1, 2])


def test_tool_exception_becomes_observation(registry):
    assert "kaput" in registry.call("boom", {})


def test_describe_lists_tools(registry):
    text = registry.describe()
    assert "add(a: number, b: number): add two numbers" in text
    assert "boom" in text


def test_declared_types_are_enforced_before_the_tool_runs():
    from agentlab.tools import type_errors
    reg = ToolRegistry()
    ran = []

    @reg.register("pay", {"amount": "number", "note": "string", "n": "integer", "ok": "boolean", "x": "any"})
    def pay(amount, note, n, ok, x):
        ran.append(amount)
        return "done"

    good = {"amount": 9.5, "note": "a", "n": 2, "ok": True, "x": object()}
    assert reg.call("pay", good) == "done" and ran == [9.5]
    out = reg.call("pay", {**good, "amount": "900", "n": 2.5})
    assert out.startswith("error: bad argument types:") and "amount must be number, got str" in out
    assert "n must be integer, got float" in out and ran == [9.5]            # tool did not run
    assert reg.call("pay", {**good, "amount": True}).startswith("error: bad argument types")   # bool is not a number
    assert reg.call("pay", {**good, "amount": float("nan")}).startswith("error: bad argument types")
    assert type_errors({"a": "weird"}, {"a": 1}) == []                       # unknown type names are not checked
    assert reg.call("pay", {"amount": 1}).startswith("error: missing arguments")   # missing still reported first


def test_nonfinite_numbers_are_rejected_before_invoking_the_synthetic_tool():
    from agentlab.tools import ToolRegistry
    registry = ToolRegistry()
    seen = []

    @registry.register('record a synthetic estimate', {'amount': 'number'})
    def estimate(amount):
        seen.append(amount)
        return amount

    for amount in (float('inf'), -float('inf'), float('nan')):
        assert 'amount must be number' in registry.call('estimate', {'amount': amount})
    assert seen == []
    registry.call('estimate', {'amount': 25.75})
    assert seen == [25.75]


def test_tool_refuses_nontext_argument_names_without_using_call_budget():
    from agentlab.tools import ToolRegistry
    registry = ToolRegistry()

    @registry.register('look up a synthetic claim', {'claim': 'string'}, max_calls=1)
    def lookup(claim):
        return f'found {claim}'

    assert registry.call('lookup', {'claim': 'S-1', 1: 'unexpected', 'also': 'unexpected'}) == (
        'error: action_input argument names must be strings')
    assert registry.call('lookup', {'claim': 'S-1'}) == 'found S-1'
    assert 'budget' in registry.call('lookup', {'claim': 'S-2'})


@pytest.mark.parametrize('invalid', [-1, 1.5, '2', True, float('inf')])
def test_registry_rejects_invalid_tool_budgets_and_honors_zero(invalid):
    registry = ToolRegistry()
    with pytest.raises(ValueError, match='max_calls'):
        registry.register('synthetic claim lookup', max_calls=invalid)
    tool = registry.register('disabled synthetic claim lookup', name='lookup', max_calls=0)(lambda: 'must not run')
    assert callable(tool) and 'budget of 0' in registry.call('lookup', {})


def test_tool_registration_rejects_unsupported_schemas_and_copies_valid_ones():
    import pytest

    registry = ToolRegistry()
    for schema in ([], {'amount': 'nubmer'}, {3: 'number'}, {'bad name': 'string'}, {'x': []}):
        with pytest.raises(ValueError):
            registry.register('synthetic estimate', schema)
    schema = {'amount': 'number'}
    registry.register('synthetic estimate', schema, name='estimate')(lambda amount: amount)
    schema['amount'] = 'any'
    with pytest.raises(TypeError):
        registry.get('estimate').parameters['amount'] = 'any'
    assert 'amount must be number' in registry.call('estimate', {'amount': '10'})
    assert registry.call('estimate', {'amount': 10}) == '10'
