import argparse
import ast
import json
import os
import re
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
parent = os.path.dirname(SCRIPT_DIR)
parent = os.path.dirname(parent)
sys.path.append(parent)

from rank_llm.data import Result


class ResponseAnalyzer:
    def __init__(
        self,
        data: list[str] | list[Result],
        use_alpha: bool = False,
    ) -> None:
        self._data = data
        self._use_alpha = use_alpha

    @staticmethod
    def from_inline_results(
        results: list[Result],
        use_alpha: bool = False,
    ) -> "ResponseAnalyzer":
        """
        Method to create a ResponseAnalyzer instance from a list of Result objects.

        Args:
            results (List[Result]): A list of Result objects.
            use_alpha (bool): Whether to evaluate the alphabetical list instead of the numerical one, defaults to False.

        Returns:
            ResponseAnalyzer: An instance of the ResponseAnalyzer.
        """
        return ResponseAnalyzer(data=results, use_alpha=use_alpha)

    @staticmethod
    def from_stored_files(
        filenames: list[str],
        use_alpha: bool = False,
    ) -> "ResponseAnalyzer":
        """
        Method to create to create a ResponseAnalyzer instance from a list of filenames.

        Args:
            filenames (List[str]): A list of filenames where each file contains data to be analyzed.
            use_alpha (bool): Whether to evaluate the alphabetical list instead of the numerical one, defaults to False.

        Returns:
            ResponseAnalyzer: An instance of the ResponseAnalyzer.
        """
        return ResponseAnalyzer(data=filenames, use_alpha=use_alpha)

    def read_results_responses(self) -> tuple[list[str], list[int], str, str]:
        """
        Reads responses from the specified list of Result objects and produces the total number of passages.

        Returns:
            Tuple[List[str], List[int]]: A tuple object containing a list of responses and a list of corresponding numbers of passages.
        """
        responses, num_passages, _, validation, extraction = self._collect_results_responses()
        return responses, num_passages, validation, extraction

    def read_saved_responses(self) -> tuple[list[str], list[int], str, str]:
        """
        Reads responses from the specified list of files and produces the total number of passages.

        Returns:
            Tuple[List[str], List[int]]: A tuple object containing a list of responses and a list of corresponding numbers of passages.
        """
        responses, num_passages, _, validation, extraction = self._collect_saved_responses()
        return responses, num_passages, validation, extraction

    def read_responses(self) -> tuple[list[str], list[int], str, str]:
        """
        Selects what read response class method to call depending on the input type.

        Returns:
            Tuple[List[str], List[int]]: A tuple object containing a list of responses and a list of corresponding numbers of passages.
        """
        responses, num_passages, _, validation, extraction = self._collect_responses()
        return responses, num_passages, validation, extraction

    def _collect_responses(self) -> tuple[list[str], list[int], list[bool], str, str]:
        """Like read_responses, plus each call's subset_selection flag."""
        if all(isinstance(item, str) for item in self._data):
            return self._collect_saved_responses()
        elif all(isinstance(item, Result) for item in self._data):
            return self._collect_results_responses()
        else:
            raise ValueError("Input data must be a list of file paths or a list of Result objects.")

    def _collect_results_responses(
        self,
    ) -> tuple[list[str], list[int], list[bool], str, str]:
        num_passages = []
        responses = []
        subset_selection = []
        # A result without candidates has no invocations, so take the regexes
        # from the first result that has any.
        first_invocation = next(
            (invocation for result in self._data for invocation in result.invocations_history),
            None,
        )
        if first_invocation is None:
            return [], [], [], "", ""
        output_validation_regex = first_invocation.output_validation_regex
        output_extraction_regex = first_invocation.output_extraction_regex
        for result in self._data:
            for inference_invocation in result.invocations_history:
                responses.append(inference_invocation.response)
                num_passage = inference_invocation.num_candidates
                if num_passage is None:
                    num_passage = self._get_num_passages(
                        inference_invocation.prompt, output_extraction_regex
                    )
                num_passages.append(int(num_passage))
                subset_selection.append(bool(inference_invocation.subset_selection))
        return (
            responses,
            num_passages,
            subset_selection,
            output_validation_regex,
            output_extraction_regex,
        )

    def _collect_saved_responses(
        self,
    ) -> tuple[list[str], list[int], list[bool], str, str]:
        num_passages = []
        responses = []
        subset_selection = []
        output_validation_regex = output_extraction_regex = None
        for result in self._data:
            with open(result) as f:
                invocations_histories = json.load(f)
            for entry in invocations_histories:
                for inference_invocation in entry["invocations_history"]:
                    if output_validation_regex is None:
                        output_validation_regex = inference_invocation["output_validation_regex"]
                        output_extraction_regex = inference_invocation["output_extraction_regex"]
                    responses.append(inference_invocation["response"])
                    # Both are absent in files from templates that rank the
                    # whole window.
                    num_passage = inference_invocation.get("num_candidates")
                    if num_passage is None:
                        num_passage = self._get_num_passages(
                            inference_invocation["prompt"], output_extraction_regex
                        )
                    num_passages.append(int(num_passage))
                    subset_selection.append(bool(inference_invocation.get("subset_selection")))
        return (
            responses,
            num_passages,
            subset_selection,
            output_validation_regex or "",
            output_extraction_regex or "",
        )

    def _validate_format(self, response: str, output_validation_regex: str) -> bool:
        output_validation_regex = ast.literal_eval(output_validation_regex)
        return bool(re.fullmatch(output_validation_regex, response.strip()))

    def _get_num_passages(
        self, prompt: str | list[str | dict[str, str]], rank_id_pattern: str
    ) -> int:
        """
        Count unique passage identifiers in prompt.

        Parameters
        ----------
        prompt
            One of:
            • A single string.
            • A list of dicts with "role" and "content" keys (RankGPT style).
            • A list of strings that contain the substring "text" (LiT-5 style).
        rank_id_pattern
            Regex that captures passage IDs.

        Returns
        -------
        int
            Number of **unique** passage IDs.

        Raises
        ------
        ValueError
            If the prompt format is unsupported or no identifiers are found.
        """
        if not prompt:
            return 0

        # Convert remaining prompt types to a single search string
        if isinstance(prompt, str):
            search_text = prompt
        elif isinstance(prompt, list) and isinstance(prompt[0], dict):  # RankGPT style
            if "text" in prompt[0]:  # LiT-5 style
                return len(prompt)

            # RankGPT style (list of dict): extract user messages only
            user_msgs = [msg["content"] for msg in prompt if msg.get("role") == "user"]
            search_text = " ".join(user_msgs)
        else:
            raise ValueError("Unsupported prompt format.")

        # Extract and count unique rank IDs
        rank_id_pattern = ast.literal_eval(rank_id_pattern)
        ids = re.findall(rank_id_pattern, search_text)
        if not ids:
            raise ValueError(
                "No passage identifiers found in prompt; please fix the prompt template."
            )

        return len(set(ids))

    def _process_response(
        self,
        response: str,
        num_passage: int,
        verbose: bool,
        stats_dict: dict[str, int],
        output_validation_regex: str,
        output_extraction_regex: str,
        is_alphabetical: bool = False,
        subset_selection: bool = False,
    ):
        """Adds one response to stats_dict.

        A response from a selector template (``subset_selection``) names a
        subset of the window, so leaving candidates out is not counted as
        missing documents: it is ok when it names each identifier at most once
        (otherwise repetition) and only identifiers shown in the prompt
        (otherwise wrong_format).
        """
        if response is None:
            stats_dict["wrong_format"] += 1
            return
        resp = response.strip()
        if "</think>" in resp:
            parts = resp.split("</think>")
            resp = parts[-1]

        if not self._validate_format(resp, output_validation_regex):
            if verbose:
                print(resp)
            stats_dict["wrong_format"] += 1
            return
        output_extraction_regex = ast.literal_eval(output_extraction_regex)
        matches = re.findall(output_extraction_regex, resp)
        if is_alphabetical:
            ranks = [ord(rank) - ord("A") for rank in matches]
        else:
            ranks = [int(num) for num in matches]
        if not ranks:
            if verbose:
                print(resp)
            stats_dict["wrong_format"] += 1
            return
        if subset_selection:
            first = 0 if is_alphabetical else 1
            if len(set(ranks)) < len(ranks):
                stats_dict["repetition"] += 1
            elif any(rank < first or rank >= first + num_passage for rank in ranks):
                if verbose:
                    print(resp)
                stats_dict["wrong_format"] += 1
            else:
                stats_dict["ok"] += 1
            return
        if len(ranks) < num_passage:
            stats_dict["missing_documents"] += 1
            return
        if len(ranks) > num_passage or len(set(ranks)) < num_passage:
            stats_dict["repetition"] += 1
            return
        for i in range(num_passage):
            rank = i if is_alphabetical else i + 1
            if rank not in set(ranks):
                stats_dict["missing_documents"] += 1
                return
        stats_dict["ok"] += 1

    def count_errors(
        self, verbose: bool = False, normalize: bool = False
    ) -> dict[str, int | float]:
        """
        Counts an array of different types of errors in the given responses.

        Args:
        verbose (bool, optional): When enabled, the analyzer will print out the malformed responses. Defaults to False.
        normalize (bool, optional): When enabled, the returned dictionary will be normalized. Defaults to False.

        Returns:
            Dict[str, Union[int, float]]: A dictionary object containing (normalized) counts of different types of errors.
        """
        (
            responses,
            num_passages,
            subset_selection,
            output_validation_regex,
            output_extraction_regex,
        ) = self._collect_responses()

        stats_dict = {
            "ok": 0,
            "wrong_format": 0,
            "repetition": 0,
            "missing_documents": 0,
        }
        for resp, num_passage, selects in zip(
            responses, num_passages, subset_selection, strict=True
        ):
            self._process_response(
                response=resp,
                num_passage=num_passage,
                verbose=verbose,
                stats_dict=stats_dict,
                output_validation_regex=output_validation_regex,
                output_extraction_regex=output_extraction_regex,
                is_alphabetical=self._use_alpha,
                subset_selection=selects,
            )
        if not normalize:
            return stats_dict

        # Create normalized dicts
        normalized_stats_dict = {}
        for key in stats_dict:
            normalized_stats_dict[key] = (stats_dict[key] / max(len(responses), 1)) * 100.0
            # Round to two decimal places
            normalized_stats_dict[key] = round(normalized_stats_dict[key], 2)
        return normalized_stats_dict


def main(args):
    if args.files:
        response_analyzer = ResponseAnalyzer.from_stored_files(args.files, use_alpha=args.use_alpha)
    else:
        print("Error: Please specify the files containing ranking summaries.")
        sys.exit(1)

    error_counts = response_analyzer.count_errors(verbose=args.verbose, normalize=args.normalize)
    print("Normalized scores:", error_counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--files", nargs="+", help="Filenames of ranking summaries", required=False)
    parser.add_argument(
        "--use-alpha",
        action="store_true",
        help="Use alphabetical identifiers instead of the numerical ids",
    )
    parser.add_argument("--verbose", action="store_true", help="Verbose output of errors")
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="Normalize the output dictionary of errors",
    )
    args = parser.parse_args()

    main(args)
