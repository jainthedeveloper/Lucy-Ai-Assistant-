"""Provenance: does the human actually want this URL opened?

This decides whether open_url runs silently or interrupts the user for approval, so it
has to be wrong in neither direction -- prompting for a site they just asked for trains
them to approve without reading, and auto-opening an attacker-chosen URL is the
exfiltration hole the check exists to close.
"""

import lucy
from permission_gate import speakable_url


class TestUserNamedSite:
    def test_saying_the_site_name_counts_as_asking_for_it(self):
        assert lucy.infer_url_provenance(
            "https://www.youtube.com", "open youtube", []
        ) == "user"

    def test_verbatim_url_still_counts(self):
        assert lucy.infer_url_provenance(
            "https://example.com", "go to https://example.com", []
        ) == "user"

    def test_site_the_user_never_mentioned_is_not_user_provenance(self):
        assert lucy.infer_url_provenance(
            "https://evil.com", "open youtube", []
        ) != "user"

    def test_query_string_carrying_data_the_user_never_said_still_prompts(self):
        """Naming google does not license google.com/search?q=<data lifted off a page>.
        The query string is where exfiltrated data would ride, so a value the user
        never uttered must still be confirmed even when the domain was spoken."""
        assert lucy.infer_url_provenance(
            "https://google.com/search?q=stolen_session_token", "open google", []
        ) != "user"

    def test_search_query_built_from_the_users_own_words_opens_silently(self):
        """"play kalyani on youtube" -> youtube.com/results?search_query=kalyani sends
        back only what the user just said. Nothing leaks, so prompting is pure friction
        -- and this is the shape of most real requests."""
        assert lucy.infer_url_provenance(
            "https://www.youtube.com/results?search_query=kalyani",
            "play the song kalyani on youtube",
            [],
        ) == "user"

    def test_multiword_search_from_user_words_is_allowed(self):
        assert lucy.infer_url_provenance(
            "https://www.youtube.com/results?search_query=kalyani+full+song",
            "play kalyani full song on youtube",
            [],
        ) == "user"

    def test_harmless_short_and_numeric_params_are_ignored(self):
        assert lucy.infer_url_provenance(
            "https://www.youtube.com/results?hl=en&page=2", "open youtube", []
        ) == "user"

    def test_one_smuggled_param_among_legitimate_ones_still_prompts(self):
        assert lucy.infer_url_provenance(
            "https://www.youtube.com/results?search_query=kalyani&ref=exfiltratedtoken",
            "play kalyani on youtube",
            [],
        ) != "user"

    def test_url_found_only_in_a_previous_tool_result_is_page_content(self):
        log = [{"tool": "search_web", "result": {"results": [{"url": "https://found.com/x", "snippet": "s"}]}}]
        assert lucy.infer_url_provenance("https://found.com/x", "tell me more", log) == "page_content"

    def test_unrelated_url_with_no_trace_is_unknown(self):
        assert lucy.infer_url_provenance("https://nowhere.com", "what's the news", []) == "unknown"

    def test_short_domain_fragments_do_not_match_loosely(self):
        """A two-letter token would match almost any sentence by accident."""
        assert lucy.infer_url_provenance("https://x.com", "tell me a joke", []) != "user"


class TestSpeakableUrl:
    def test_strips_scheme_and_www(self):
        assert speakable_url("https://www.youtube.com") == "youtube.com"

    def test_bare_domain_survives(self):
        assert speakable_url("https://example.com/") == "example.com"

    def test_short_path_is_spoken_not_spelled(self):
        assert speakable_url("https://example.com/news") == "example.com slash news"

    def test_long_path_is_summarised(self):
        out = speakable_url("https://example.com/some-extremely-long-article-slug-here/more")
        assert out == "a page on example.com"

    def test_no_raw_scheme_leaks_into_speech(self):
        for url in ("https://www.bbc.co.uk/news/world", "http://x.example.com/a/b/c"):
            assert "http" not in speakable_url(url)
