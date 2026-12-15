from typing import Any

from rank_llm.data import Result, TemplateSectionConfig
from rank_llm.rerank.listwise.listwise_inference_handler import ListwiseInferenceHandler

# Optional template key: the fewest tokens the model must generate. Without it
# a backend that enforces a minimum (in-process vLLM) asks for a complete
# permutation of the window. A template whose model returns a subset of the
# window, such as a selector answering "[4] [2] [7]", sets a small value so the
# model can stop after its selection.
MIN_OUTPUT_TOKENS_KEY = "min_output_tokens"

# Optional template key, true for a selector: the model names the candidates it
# keeps and every candidate it leaves out is dropped. Sliding windows then
# carry only the selection to the next window, which takes in as many new
# candidates as the window dropped, and the result holds only the final
# window's selection. See ListwiseRankLLM.sliding_windows.
SUBSET_SELECTION_KEY = "subset_selection"


class SingleTurnListwiseInferenceHandler(ListwiseInferenceHandler):
    def __init__(self, template: dict[str, str]):
        super().__init__(template)

    def _validate_template(self, template: dict[str, str], strict: bool = False):
        if MIN_OUTPUT_TOKENS_KEY in template:
            value = template[MIN_OUTPUT_TOKENS_KEY]
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(
                    f"'{MIN_OUTPUT_TOKENS_KEY}' must be a positive integer, got {value!r}"
                )
            # A number, not a format string: checked here, not as a section.
            template = {k: v for k, v in template.items() if k != MIN_OUTPUT_TOKENS_KEY}
        if SUBSET_SELECTION_KEY in template:
            value = template[SUBSET_SELECTION_KEY]
            if not isinstance(value, bool):
                raise ValueError(f"'{SUBSET_SELECTION_KEY}' must be true or false, got {value!r}")
            template = {k: v for k, v in template.items() if k != SUBSET_SELECTION_KEY}
        TEMPLATE_SECTIONS: dict[str, TemplateSectionConfig] = {
            "method": TemplateSectionConfig(
                required=True,
                required_placeholders=set(),
                allowed_placeholders=set(),
            ),
            "body": TemplateSectionConfig(
                required=True,
                required_placeholders={"rank", "candidate"},
                allowed_placeholders={"score"},
            ),
            "system_message": TemplateSectionConfig(
                required=False,
                required_placeholders=set(),
                allowed_placeholders=set(),
            ),
            "prefix": TemplateSectionConfig(
                required=False,
                required_placeholders=set(),
                allowed_placeholders={"query", "num"},
                accepts_extra_fields=True,
            ),
            "suffix": TemplateSectionConfig(
                required=False,
                required_placeholders=set(),
                allowed_placeholders={"query", "num", "psg_ids"},
                accepts_extra_fields=True,
            ),
            "output_validation_regex": TemplateSectionConfig(
                required=True,
                required_placeholders=set(),
                allowed_placeholders=set(),
            ),
            "output_extraction_regex": TemplateSectionConfig(
                required=True,
                required_placeholders=set(),
                allowed_placeholders=set(),
            ),
        }

        # Validate the method value
        if template["method"] != "singleturn_listwise":
            raise ValueError(
                f'Incorrect method type, expected "singleturn_listwise", got {template["method"]}'
            )

        self._general_validation(
            template=template,
            template_section=TEMPLATE_SECTIONS,
            strict=strict,
            check_query=True,
        )

    def _generate_prefix_suffix(self, num: int, query: str, **kwargs: Any) -> tuple[str, str]:
        suffix_placeholders = [
            name
            for _, name, _, _ in self._formatter.parse(self.template.get("suffix", ""))
            if name is not None
        ]

        extra_field_values = kwargs.get("extra_field_values", {})
        prefix_fmt_values = {"num": num, "query": query, **extra_field_values}
        suffix_fmt_values = {"num": num, "query": query, **extra_field_values}

        if "psg_ids" in suffix_placeholders:  # Used in RankLRL prompt mode
            rank_start = kwargs["rank_start"]
            rank_end = kwargs["rank_end"]
            psg_ids = []
            for rank in range(rank_end - rank_start):
                psg_ids.append(f"PASSAGE{rank + 1}")
            psg_ids_str = "[" + ", ".join(psg_ids) + "]"
            suffix_fmt_values["psg_ids"] = psg_ids_str

        prefix_text = self._format_template(template_key="prefix", fmt_values=prefix_fmt_values)
        suffix_text = self._format_template(template_key="suffix", fmt_values=suffix_fmt_values)

        return prefix_text, suffix_text

    def _generate_body(
        self,
        result: Result,
        rank_start: int,
        rank_end: int,
        max_length: int,
        use_alpha: bool,
    ) -> str:
        body_text = ""
        rank = 0
        for cand in result.candidates[rank_start:rank_end]:
            rank += 1

            content = self._convert_doc_to_prompt_content(cand.doc, max_length)
            identifier = chr(self.ALPH_START_IDX + rank) if use_alpha else str(rank)
            score = f"{cand.score:.3f}"

            fmt_values = {"rank": identifier, "candidate": content, "score": score}
            single_text = self._format_template(template_key="body", fmt_values=fmt_values)

            body_text += single_text

        return body_text

    def generate_prompt(self, result: Result, **kwargs: Any) -> list[dict[str, str]]:
        try:
            rank_start = kwargs["rank_start"]
            rank_end = kwargs["rank_end"]
            max_length = kwargs["max_length"]
            use_alpha = kwargs.get("use_alpha", False)
            num_fewshot_examples = kwargs.get("num_fewshot_examples", 0)
            fewshot_examples = kwargs.get("fewshot_examples", [])
        except KeyError as err:
            raise ValueError(f"Missing required parameter: {err}") from err

        query = result.query.text
        query = self._replace_number(query)
        num = len(result.candidates[rank_start:rank_end])

        prompt_messages = [
            {"role": "system", "content": system_message}
            for system_message in [self.template.get("system_message", "")]
            if system_message
        ]

        if num_fewshot_examples > 0 and fewshot_examples:
            examples = self._generate_fewshot_prompt(
                num_examples=num_fewshot_examples,
                examples=fewshot_examples,
            )
            prompt_messages.extend(examples)

        prefix_text, suffix_text = self._generate_prefix_suffix(
            num=num,
            query=query,
            rank_start=rank_start,
            rank_end=rank_end,
            # Like the query, so "[1]" in context is not mistaken for a passage id.
            extra_field_values={
                name: self._replace_number(value) if isinstance(value, str) else value
                for name, value in self._extra_field_values(result).items()
            },
        )
        body_text = self._generate_body(
            result=result,
            rank_start=rank_start,
            rank_end=rank_end,
            max_length=max_length,
            use_alpha=use_alpha,
        )
        prompt_text = ""

        if prefix_text:
            prompt_text += prefix_text
        prompt_text += body_text
        if suffix_text:
            prompt_text += suffix_text

        prompt_messages.append({"role": "user", "content": prompt_text})

        return prompt_messages
