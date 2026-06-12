from unittest.mock import patch

from behave import then, when

from inference import registry
from scripts import seed_registry


@when("I run the registry seeder")
def step_run_seeder(context):
    with patch.object(seed_registry.storage, "upload_directory") as mock_upload:
        context.mock_upload = mock_upload
        seed_registry.main()


@then('the registry has a "{status}" model with version "{version}"')
def step_check_registry_has(context, status, version):
    versions = [m["version"] for m in registry.list_models(status=status)]
    assert version in versions, versions


@then("the seeder uploaded {count:d} model directories to S3")
def step_check_upload_count(context, count):
    assert context.mock_upload.call_count == count, context.mock_upload.call_args_list
