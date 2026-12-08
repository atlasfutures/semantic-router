# Embedding model training

The multilingual MoM embedding collection has five artifacts. One of them has
an in-tree owner:

| Artifact | Local owner |
| --- | --- |
| `llm-semantic-router/multi-modal-embed-small` | `multimodal/small/` |

The training code for `mmbert-32k-yarn`, `mmbert-embed-32k-2d-matryoshka`,
`mmbert-rerank-32k-2d-matryoshka` and `multi-modal-embed-large` is not part of
this tree; it is maintained in the upstream
[vllm-project/semantic-router](https://github.com/vllm-project/semantic-router)
repository.

The owner contains its public artifact manifest, production configuration,
training/evaluation entrypoints, dependency contract, and lightweight tests.
The older `cache_embeddings/` and `domain_adapted_embeddings/` directories are
research utilities rather than owners of these artifacts.

Use [`../model_artifacts.json`](../model_artifacts.json) for the classifier and
embedding artifacts that have an in-tree owner.
