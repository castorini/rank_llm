import os
import unittest
from contextlib import chdir
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from dacite import from_dict

from rank_llm.data import Request
from rank_llm.retrieve import (
    INDICES,
    PyseriniRetriever,
    RetrievalMethod,
    Retriever,
    pyserini_retriever,
)

valid_inputs = [
    ("dl19", RetrievalMethod.BM25),
    ("dl19", RetrievalMethod.BM25_RM3),
    ("dl20", RetrievalMethod.SPLADE_P_P_ENSEMBLE_DISTIL),
    ("dl20", RetrievalMethod.SPLADE_V3),
    ("dl20", RetrievalMethod.D_BERT_KD_TASB),
    ("dl20", RetrievalMethod.OPEN_AI_ADA2),
    ("dl23", RetrievalMethod.BM25),
    ("dl23", RetrievalMethod.BM25_RM3),
]

failure_inputs = [
    ("dl18", RetrievalMethod.SPLADE_P_P_ENSEMBLE_DISTIL),  # dataset error
    ("dl19", RetrievalMethod.UNSPECIFIED),  # retrieval method error
    ("dl16", RetrievalMethod.UNSPECIFIED),  # dataset and retrieval method error
]


# Mocking Hits object
class MockHit:
    def __init__(self, docid, rank, score, qid):
        self.docid = docid
        self.rank = rank
        self.score = score
        self.qid = qid


class TestPyseriniRetriever(unittest.TestCase):
    def setUp(self):
        module = "rank_llm.retrieve.pyserini_retriever"
        self.enterContext(patch(f"{module}.LuceneSearcher", new=MagicMock()))
        self.enterContext(patch(f"{module}.LuceneImpactSearcher", new=MagicMock()))
        self.enterContext(patch(f"{module}.FaissSearcher", new=MagicMock()))
        self.enterContext(patch(f"{module}.QueryEncoder", new=MagicMock()))
        self.enterContext(patch(f"{module}.LuceneIndexReader", new=MagicMock()))
        self.enterContext(patch(f"{module}.get_topics", return_value={}))
        self.enterContext(patch(f"{module}.get_qrels", return_value={}))

    def test_valid_inputs(self):
        for dataset, retrieval_method in valid_inputs:
            retriever = PyseriniRetriever(dataset, retrieval_method)
            self.assertEqual(retriever._dataset, dataset)
            self.assertEqual(retriever._retrieval_method, retrieval_method)
            self.assertIsNotNone(retriever._searcher)
            key = retrieval_method.value
            if key == "bm25_rm3":
                key = "bm25"
            self.assertEqual(retriever._get_index(), INDICES[key][dataset])

    @patch("rank_llm.retrieve.retriever.download_cached_hits", side_effect=FileNotFoundError)
    def test_bright_splade_v3_retrieval_and_cache(self, download):
        dataset = "bright-earth-science"
        pyserini_retriever.get_topics.return_value = {"q1": {"title": "How do tides work?"}}
        pyserini_retriever.get_qrels.return_value = {"q1": {"d1": 1}}
        impact = pyserini_retriever.LuceneImpactSearcher.from_prebuilt_index
        impact.return_value.search.return_value = [MockHit("d1", 1, 0.5, "q1")]
        reader = pyserini_retriever.LuceneIndexReader.from_prebuilt_index
        reader.return_value.doc.return_value.raw.return_value = '{"contents": "Tides"}'

        with TemporaryDirectory() as tmp, chdir(tmp), patch.dict(os.environ, RANK_LLM_CACHE=""):
            first = Retriever.from_dataset_with_prebuilt_index(dataset, RetrievalMethod.SPLADE_V3)
            cached = Retriever.from_dataset_with_prebuilt_index(dataset, RetrievalMethod.SPLADE_V3)

        self.assertEqual(first[0].candidates[0].doc, {"contents": "Tides"})
        self.assertEqual(cached, first)
        download.assert_called_once()
        impact.assert_called_once()
        self.assertEqual(impact.call_args.args[0], "bright-earth-science.splade-v3")
        reader.assert_called_once_with(dataset)
        pyserini_retriever.get_topics.assert_called_once_with(dataset)
        pyserini_retriever.get_qrels.assert_called_once_with(dataset)

    def test_failure_inputs(self):
        for dataset, retrieval_method in failure_inputs:
            with self.subTest(dataset=dataset, retrieval_method=retrieval_method):
                with self.assertRaises(ValueError):
                    PyseriniRetriever(dataset, retrieval_method)

        # Unsupported dense configurations are absent from the encoded-query map.
        for dataset, retrieval_method in [
            ("dl21", RetrievalMethod.D_BERT_KD_TASB),
            ("covid", RetrievalMethod.OPEN_AI_ADA2),
        ]:
            with self.subTest(dataset=dataset, retrieval_method=retrieval_method):
                with self.assertRaises(KeyError):
                    PyseriniRetriever(dataset, retrieval_method)

    def test_get_index(self):
        # Creating PyseriniRetriever instance
        retriever = PyseriniRetriever("dl19", RetrievalMethod.BM25)

        # Testing for a valid dataset
        index = retriever._get_index()
        self.assertEqual(index, "msmarco-v1-passage")

        # Testing for an invalid dataset
        with self.assertRaises(ValueError):
            retriever._dataset = "invalid_dataset"
            retriever._retrieval_method = RetrievalMethod.BM25_RM3
            retriever._get_index()

    @patch("rank_llm.retrieve.pyserini_retriever.LuceneIndexReader")
    @patch("rank_llm.retrieve.pyserini_retriever.json.loads")
    def test_retrieve_query(self, mock_json_loads, mock_index_reader):
        # Mocking json.loads to return a predefined content
        mock_json_loads.return_value = {"title": "Sample Title", "text": "Sample Text"}

        # Mocking LuceneIndexReader
        mock_index_reader_instance = MagicMock()
        mock_index_reader.from_prebuilt_index.return_value = mock_index_reader_instance

        # Mocking hits
        mock_hits = MagicMock(spec=list[MockHit])
        mock_hits.__iter__.return_value = [
            MockHit("d1", 1, 0.5, "q1"),
            MockHit("d2", 2, 0.4, "q1"),
        ]
        # Setting up PyseriniRetriever instance
        retriever = PyseriniRetriever("dl19", RetrievalMethod.BM25)

        # Mocking the search method to return mock_hits
        retriever._searcher.search = MagicMock(return_value=mock_hits)

        # Creating lists to store expected and actual results
        expected_results = [
            from_dict(
                data_class=Request,
                data={
                    "query": {"text": "Sample Query", "qid": "q1"},
                    "candidates": [
                        {
                            "doc": {"title": "Sample Title", "text": "Sample Text"},
                            "docid": "d1",
                            "score": 0.5,
                        },
                        {
                            "doc": {"title": "Sample Title", "text": "Sample Text"},
                            "docid": "d2",
                            "score": 0.4,
                        },
                    ],
                },
            )
        ]
        actual_results = []

        # Calling the _retrieve_query method
        retriever._retrieve_query("Sample Query", actual_results, 2, "q1")

        # Asserting that Hits object is called with the correct query and k
        retriever._searcher.search.assert_called_once_with("Sample Query", k=2)

        # Asserting the actual results match the expected results
        self.assertEqual(actual_results.__repr__(), expected_results.__repr__())

        # Reset the mocks for clean-up
        mock_json_loads.reset_mock()
        retriever._searcher.search.reset_mock()

    @patch("rank_llm.retrieve.pyserini_retriever.get_topics")
    def test_num_queries(self, mock_get_topics):
        # Mocking get_topics method to return a predefined number of queries
        mock_get_topics.return_value = {
            "query1": {"title": "Sample Title 1"},
            "query2": {"title": "Sample Title 2"},
            "query3": {"title": "Sample Title 3"},
        }

        # Creating PyseriniRetriever instance
        retriever = PyseriniRetriever("dl19", RetrievalMethod.BM25)

        # Asserting the number of queries
        self.assertEqual(retriever.num_queries(), 3)

        # Reset the mock for clean-up
        mock_get_topics.reset_mock()


if __name__ == "__main__":
    unittest.main()
