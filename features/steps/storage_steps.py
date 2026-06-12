import os
import shutil
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

from behave import given, then, when

from inference import storage


@given('the S3 bucket is configured as "{bucket}"')
def step_set_bucket(context, bucket):
    os.environ["S3_BUCKET_NAME"] = bucket
    context.add_cleanup(os.environ.pop, "S3_BUCKET_NAME", None)


@given("the S3 bucket is not configured")
def step_unset_bucket(context):
    os.environ.pop("S3_BUCKET_NAME", None)


@when('I build the model S3 URI for version "{version}"')
def step_build_model_uri(context, version):
    context.result = storage.model_s3_uri(version)


@when('I try to build the model S3 URI for version "{version}"')
def step_try_build_model_uri(context, version):
    try:
        context.result = storage.model_s3_uri(version)
    except RuntimeError as exc:
        context.error = exc


@when('I build the dataset S3 URI for version "{version}"')
def step_build_dataset_uri(context, version):
    context.result = storage.dataset_s3_uri(version)


@then('the result is "{expected}"')
def step_check_result(context, expected):
    assert context.result == expected, context.result


@then("a RuntimeError is raised")
def step_runtime_error_raised(context):
    assert isinstance(context.error, RuntimeError), context.error


@given('a local directory containing files "{file_a}" and "{file_b}"')
def step_local_directory(context, file_a, file_b):
    tmp_dir = tempfile.mkdtemp(prefix="storage-upload-")
    context.add_cleanup(shutil.rmtree, tmp_dir, ignore_errors=True)
    for relative in (file_a, file_b):
        path = Path(tmp_dir) / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("data")
    context.local_dir = tmp_dir


@when('I upload the directory to "{s3_uri}"')
def step_upload_directory(context, s3_uri):
    context.mock_client = MagicMock()
    with patch.object(storage, "_client", return_value=context.mock_client):
        storage.upload_directory(context.local_dir, s3_uri)


@then('the S3 client uploaded "{relative}" to key "{key}"')
def step_check_uploaded(context, relative, key):
    expected_path = str(Path(context.local_dir) / relative)
    calls = context.mock_client.upload_file.call_args_list
    matching = [c for c in calls if c.args[0] == expected_path and c.args[2] == key]
    assert matching, calls


@given('the S3 bucket contains "{key_a}" and "{key_b}" under prefix "{prefix}"')
def step_s3_contains(context, key_a, key_b, prefix):
    context.s3_objects = [{"Key": key_a}, {"Key": key_b}]


@when('I download "{s3_uri}" to a local directory')
def step_download_directory(context, s3_uri):
    tmp_dir = tempfile.mkdtemp(prefix="storage-download-")
    context.add_cleanup(shutil.rmtree, tmp_dir, ignore_errors=True)
    context.local_dir = tmp_dir

    mock_client = MagicMock()
    paginator = MagicMock()
    paginator.paginate.return_value = [{"Contents": context.s3_objects}]
    mock_client.get_paginator.return_value = paginator

    def fake_download_file(bucket, key, target_path):
        Path(target_path).parent.mkdir(parents=True, exist_ok=True)
        Path(target_path).write_text("data")

    mock_client.download_file.side_effect = fake_download_file

    with patch.object(storage, "_client", return_value=mock_client):
        storage.download_directory(s3_uri, context.local_dir)


@then('the local directory contains files "{file_a}" and "{file_b}"')
def step_check_local_files(context, file_a, file_b):
    for relative in (file_a, file_b):
        path = Path(context.local_dir) / relative
        assert path.exists(), f"{path} does not exist"
