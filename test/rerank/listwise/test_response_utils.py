import unicodedata
import unittest

from rank_llm.rerank.listwise.response_utils import clean_ranking_response


class TestCleanRankingResponse(unittest.TestCase):
    def test_digit_comma_characters_keep_their_value(self):
        # U+1F101 DIGIT ZERO COMMA .. U+1F10A DIGIT NINE COMMA
        symbols = [chr(code) for code in range(0x1F101, 0x1F10B)]

        cleaned = clean_ranking_response(" > ".join(symbols)).split()

        self.assertEqual(cleaned, [str(unicodedata.digit(s)) for s in symbols])

    def test_digit_full_stop_is_zero(self):
        self.assertEqual(clean_ranking_response("[1\U0001f100]"), "10")


if __name__ == "__main__":
    unittest.main()
