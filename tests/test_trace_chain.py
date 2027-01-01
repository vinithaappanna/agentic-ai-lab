from agentlab.trace import chain_head, trace_unchanged

TRACE = '{"type": "step", "index": 0, "blocked": true}\n{"type": "step", "index": 1}\n{"type": "summary"}\n'


def test_unchanged_trace_matches_and_blank_lines_do_not_matter():
    head = chain_head(TRACE)
    assert len(head) == 64 and trace_unchanged(TRACE, head)
    assert trace_unchanged(TRACE.replace("\n", "\n\n"), head)
    assert trace_unchanged(TRACE.replace("\n", "\r\n"), head)


def test_edit_drop_add_and_reorder_are_detected():
    head = chain_head(TRACE)
    lines = TRACE.splitlines()
    for changed in (TRACE.replace("true", "false"), "\n".join(lines[:-1]), "\n".join(lines[1:]),
                    TRACE + '{"type": "step"}\n', "\n".join([lines[1], lines[0], lines[2]])):
        assert not trace_unchanged(changed, head)


def test_empty_trace_or_head_is_never_accepted():
    assert chain_head("") == ""
    assert not trace_unchanged("", "")
    assert not trace_unchanged(TRACE, "")
    assert not trace_unchanged(TRACE, None)
