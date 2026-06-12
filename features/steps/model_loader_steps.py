import shutil
from unittest.mock import patch

from behave import given, then, when

from inference import model_loader, storage


@given('the local model cache for "{version}" is empty')
def step_cache_empty(context, version):
    shutil.rmtree(model_loader.model_dir(version), ignore_errors=True)


@given('the local model cache for "{version}" is populated')
def step_cache_populated(context, version):
    cache_dir = model_loader.model_dir(version)
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "config.json").write_text("{}")


@when("I load the live model bundle")
def step_load_live_bundle(context):
    context.error = None
    with patch.object(storage, "download_directory") as mock_download:
        context.mock_download = mock_download
        try:
            context.bundle = model_loader.load_live_bundle()
        except RuntimeError as exc:
            context.error = exc


@when("I load the shadow model bundle")
def step_load_shadow_bundle(context):
    context.error = None
    with patch.object(storage, "download_directory") as mock_download:
        context.mock_download = mock_download
        try:
            context.bundle = model_loader.load_shadow_bundle()
        except RuntimeError as exc:
            context.error = exc


@then("the model is downloaded from S3")
def step_check_downloaded(context):
    assert context.mock_download.called, "expected download_directory to be called"


@then("the model is not downloaded from S3")
def step_check_not_downloaded(context):
    assert not context.mock_download.called, "expected download_directory not to be called"


@then('the loaded bundle name is "{name}"')
def step_check_bundle_name(context, name):
    assert context.bundle.name == name, context.bundle.name
