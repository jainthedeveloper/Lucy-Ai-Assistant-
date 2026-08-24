import json

import lucy


def _read_page_like_result(num_elements: int, text_chars: int) -> dict:
    """Mirrors what tools.browser.BrowserTools.read_page actually returns after the
    fix: elements before text, both capped."""
    elements = [
        {"ref": f"e{i}", "tag": "button", "type": None, "name": None, "text": f"Button {i}"}
        for i in range(1, num_elements + 1)
    ]
    return {
        "status": "executed",
        "title": "Example Page",
        "url": "https://example.com/page",
        "elements": elements,
        "text": "x" * text_chars,
    }


def test_read_page_elements_survive_serialization_and_truncation():
    """The whole point of ordering elements before text: a full element map must
    still be intact after the tool result is serialized and truncated. Sized from the
    real constants so lowering either cap re-checks this rather than silently
    reintroducing the bug where refs got cut off and the model had to guess."""
    import tools.browser as browser

    n = browser.READ_PAGE_MAX_ELEMENTS
    result = _read_page_like_result(num_elements=n, text_chars=browser.READ_PAGE_MAX_TEXT_CHARS)
    content = lucy.tool_result_to_message_content(result)

    assert len(content) <= lucy.TOOL_RESULT_MAX_CHARS
    for i in range(1, n + 1):
        assert f'"e{i}"' in content, f"ref e{i} did not survive truncation"


def test_truncation_cuts_into_text_not_elements_when_page_is_large():
    # A page with far more text than the 2500-char cap browser.py applies still must
    # not cost the model its refs -- elements coming first means the cut lands in
    # text, never in elements, regardless of exactly where max_chars falls.
    result = _read_page_like_result(num_elements=60, text_chars=2500)
    full = json.dumps(result)

    # Each element also has its own "text" key, so a naive substring search for the
    # outer "text" key would match inside the elements array instead. Compute the cut
    # point precisely: serializing the dict without the outer "text" key gives the
    # exact prefix of `full` up to (not including) where that key would be inserted,
    # since dict/json key order is deterministic.
    without_outer_text = {k: v for k, v in result.items() if k != "text"}
    prefix_json = json.dumps(without_outer_text)
    cut_point = len(prefix_json) - 1  # drop the closing "}" -- this is where ', "text": ...' begins in `full`
    assert full[:cut_point] == prefix_json[:-1]  # sanity: prefixes really do match

    max_chars = cut_point + 50  # just past elements, well short of the full 2500-char text field
    content = lucy.tool_result_to_message_content(result, max_chars=max_chars)

    elements_json = json.dumps(result["elements"])
    assert elements_json in content  # the whole elements array survived
    assert len(content) == max_chars
    assert content != full  # text really was cut off, not just short
