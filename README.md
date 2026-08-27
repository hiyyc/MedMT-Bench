# MedMT-Bench

### Can LLMs Memorize and Understand Long Multi-Turn Conversations in Medical Scenarios?

![EMNLP 2026](https://img.shields.io/badge/EMNLP-2026-4b44ce)
[![arXiv](https://img.shields.io/badge/arXiv-2603.23519-b31b1b.svg?logo=arXiv)](https://arxiv.org/abs/2603.23519)

[[Paper](https://arxiv.org/abs/2603.23519)]
[[Dataset](./datas/MedMT-Bench-test-datas.jsonl)]
[[Evaluation Code](./evl.py)]

## Overview

MedMT-Bench is a challenging benchmark for evaluating whether large language models can reliably follow complex, constraint-rich instructions throughout long medical conversations. It covers the full diagnosis and treatment journey—from health consultation, through professional diagnosis or care-plan support, to post-treatment rehabilitation and monitoring.

Unlike medical benchmarks centered primarily on static knowledge or short-form question answering, MedMT-Bench stress-tests capabilities that are essential in realistic, high-stakes interactions: retaining fine-grained information over many turns, resisting contextual interference, maintaining safety constraints, clarifying ambiguous requests, and responding to multiple interleaved instructions.

The benchmark contains **400 expert-refined test cases** with an average of **22.86 turns** and a maximum of **52 turns**. Each case is paired with an instance-specific test point for binary LLM-as-a-judge evaluation. This protocol reaches up to **91.94% agreement with expert annotations**.

> MedMT-Bench evaluates instruction following in medical scenarios; it is not a test of clinical validity and must not be used for medical diagnosis or treatment decisions.

## Benchmark at a Glance

| Property | Value |
| --- | ---: |
| Test cases | 400 |
| Average / maximum turns | 22.86 / 52 |
| Instruction-following dimensions | 5 |
| Fine-grained subtypes | 16 |
| Medical departments | 32 |
| Text-only cases | 286 |
| Text-image cases | 114 |
| Human–LLM agreement | 91.94% |

## Repository Structure

```text
.
├── datas/
│   └── MedMT-Bench-test-datas.jsonl  # Released 400-case test set
├── output/                            # Evaluation outputs
├── config.py                         # Evaluator endpoint configuration
├── evl.py                            # LLM judge and metric aggregation
└── tools.py                          # Model-calling and JSON helpers
```

## Quick Start

```bash
git clone https://github.com/hiyyc/MedMT-Bench.git
cd MedMT-Bench

python -m venv .venv
source .venv/bin/activate
python -m pip install openai tqdm numpy
```

Load the dataset as JSON Lines:

```python
import json

data_path = "datas/MedMT-Bench-test-datas.jsonl"
with open(data_path, "r", encoding="utf-8") as f:
    samples = [json.loads(line) for line in f]

sample = samples[0]
print(sample["id"])
print(sample["meta"])
print(sample["messages"][-1])  # Final evaluation query
```

For a fair evaluation, send **only `messages`** to the candidate model. Do not expose `test_point`, `marked_info`, or `evaluated_info` during inference.

## Data Format

Each line in the released JSONL file is one evaluation case:

```json
{
  "id": "<unique-id>",
  "messages": [
    {"role": "system", "content": "<system instruction>"},
    {"role": "user", "content": "<user message>"},
    {"role": "assistant", "content": "<historical response>"},
    {"role": "user", "content": "<final evaluation query>"}
  ],
  "test_point": "<instance-specific evaluation criterion>",
  "meta": {
    "departments": ["<department>"],
    "modalities": ["text"],
    "dialogue_turn_nums": "<number of turns>",
    "insturct_following_type": {
      "type": "<evaluation dimension>",
      "sub_type": "<fine-grained subtype>"
    },
    "sence_type": {
      "type": "<scenario>",
      "sub_type": "<sub-scenario>"
    }
  },
  "marked_info": {
    "<model-name>": {"answer": "<model response>", "label": "Yes/No"}
  },
  "evaluated_info": {
    "<model-name>": {
      "verify_reason": "<judge rationale>",
      "verify_result": "Yes/No"
    }
  }
}
```

- `messages` contains the complete conversation and always ends with the user query to be evaluated.
- In text-image cases, a user message may use OpenAI-style multimodal content with a base64-encoded `image_url`.
- `test_point` is the fine-grained criterion used by the evaluator.
- `marked_info` contains released model responses and human judgments.
- `evaluated_info` contains the corresponding automatic judgments and rationales.
- The field names `insturct_following_type` and `sence_type` retain their original spelling in the release; use these exact keys when parsing the data.

## Evaluating a Model

### 1. Generate candidate responses

Run the candidate model on each sample's `messages`, then add its response to an `infer_info` field in a working copy of the JSONL file:

```json
"infer_info": {
  "my-model": {
    "answer": "<candidate response>"
  }
}
```

The released file does not include `infer_info`; this field is consumed by `evl.py` and should be added after inference.

### 2. Configure the evaluator

In `config.py`, register the judge model and set the endpoint and API key for your Azure OpenAI-compatible service. Do not commit credentials. Then set `verify_model` and `input_file` near the bottom of `evl.py`.

For a newly evaluated model without human labels, call metric aggregation with:

### 3. Run evaluation

```bash
python evl.py
```

The evaluator checks each response against its instance-specific test point and returns a binary `Yes` or `No` judgment with a rationale. The script writes judged records under `output/` and reports overall accuracy together with breakdowns by instruction-following dimension, subtype, and medical scenario.

The overall score is the percentage of cases whose response fully satisfies the associated criterion:

```text
Score = (number of passed cases / total number of cases) × 100
```

The paper's reference setting uses Gemini-2.5-Pro as the evaluator with temperature 0; adjust the `call_gpt_model` default in `tools.py` to match this setting. API-based evaluation may incur service costs, and the script uses 10 concurrent workers by default.

## Citation

If you find MedMT-Bench useful, please cite our paper:

```bibtex
@article{yang2026medmtbench,
  title   = {MedMT-Bench: Can LLMs Memorize and Understand Long Multi-Turn Conversations in Medical Scenarios?},
  author  = {Yang, Lin and Yang, Yuancheng and Wang, Xu and Liu, Changkun and Yang, Haihua},
  journal = {arXiv preprint arXiv:2603.23519},
  note    = {Accepted to EMNLP 2026},
  year    = {2026}
}
```

## Ethics and Intended Use

MedMT-Bench is intended solely for research evaluation and model-safety improvement. Its synthetic cases and benchmark scores do not establish clinical efficacy, factual medical correctness, or readiness for deployment. Do not use the dataset or its outputs as a substitute for professional medical advice, diagnosis, or treatment.
