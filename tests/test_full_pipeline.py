import json
import sys
from pathlib import Path
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "data_processing"))

import full_pipeline  # noqa: E402


def _sample_chunks():
    return [
        {"datapoint_id": "dp-1", "chunk": "first chunk"},
        {"datapoint_id": "dp-2", "chunk": "second chunk"},
    ]


def test_main_skips_bigquery_when_vectorstore_fails():
    chunks = _sample_chunks()
    embeddings = [{"id": "dp-1", "embedding": [0.1]}, {"id": "dp-2", "embedding": [0.2]}]

    with (
        patch.object(full_pipeline, "run_preprocessing_scripts", return_value=True),
        patch.object(full_pipeline, "process_chunks", return_value=True),
        patch.object(full_pipeline, "get_existing_ids_from_bigquery", return_value=set()),
        patch.object(full_pipeline, "identify_new_chunks", return_value=chunks),
        patch.object(full_pipeline, "generate_embeddings_for_new_chunks", return_value=embeddings),
        patch.object(full_pipeline, "upsert_to_vectorstore", return_value=False),
        patch.object(full_pipeline, "upsert_to_bigquery") as mock_bq,
        patch.object(full_pipeline, "cleanup_local_files") as mock_cleanup,
    ):
        result = full_pipeline.main()

    assert result is False
    mock_bq.assert_not_called()
    mock_cleanup.assert_not_called()


def test_main_upserts_bigquery_when_vectorstore_succeeds():
    chunks = _sample_chunks()
    embeddings = [{"id": "dp-1", "embedding": [0.1]}, {"id": "dp-2", "embedding": [0.2]}]

    with (
        patch.object(full_pipeline, "run_preprocessing_scripts", return_value=True),
        patch.object(full_pipeline, "process_chunks", return_value=True),
        patch.object(full_pipeline, "get_existing_ids_from_bigquery", return_value=set()),
        patch.object(full_pipeline, "identify_new_chunks", return_value=chunks),
        patch.object(full_pipeline, "generate_embeddings_for_new_chunks", return_value=embeddings),
        patch.object(full_pipeline, "upsert_to_vectorstore", return_value=True),
        patch.object(full_pipeline, "upsert_to_bigquery", return_value=True) as mock_bq,
        patch.object(full_pipeline, "cleanup_local_files") as mock_cleanup,
    ):
        result = full_pipeline.main()

    assert result is True
    mock_bq.assert_called_once_with(chunks)
    mock_cleanup.assert_called_once()


def test_failed_vectorstore_leaves_chunks_eligible_for_retry(tmp_path):
    chunks_file = tmp_path / "all_chunks.jsonl"
    records = _sample_chunks()
    chunks_file.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    with patch.object(full_pipeline, "ALL_CHUNKS_FILE", chunks_file):
        new_chunks = full_pipeline.identify_new_chunks(existing_ids=set())

    assert [c["datapoint_id"] for c in new_chunks] == ["dp-1", "dp-2"]
