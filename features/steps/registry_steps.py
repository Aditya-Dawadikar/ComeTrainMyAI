from behave import given, then, when

from inference import registry


def _storage_path(version):
    return f"s3://bucket/models/model_{version}/"


@given('model version "{version}" is registered with status "{status}"')
def step_register_model_given(context, version, status):
    model_id = registry.register_model(version, _storage_path(version), status=status)
    context.model_ids[version] = model_id


@when('I register model version "{version}" with no status specified')
def step_register_model_default_status(context, version):
    context.error = None
    model_id = registry.register_model(version, _storage_path(version))
    context.model_ids[version] = model_id


@when('I register model version "{version}" with status "{status}"')
def step_register_model_with_status(context, version, status):
    context.error = None
    try:
        model_id = registry.register_model(version, _storage_path(version), status=status)
        context.model_ids[version] = model_id
    except ValueError as exc:
        context.error = exc


@then("a ValueError is raised")
def step_value_error_raised(context):
    assert isinstance(context.error, ValueError), context.error


@then('the model "{version}" has status "{status}"')
def step_check_status(context, version, status):
    model = registry.get_model(context.model_ids[version])
    assert model["status"] == status, model


@when('I list models with status "{status}"')
def step_list_models(context, status):
    context.listed = registry.list_models(status=status)


@then('the listed versions are "{versions}"')
def step_check_listed_versions(context, versions):
    expected = [v.strip() for v in versions.split(",")]
    actual = [m["version"] for m in context.listed]
    assert actual == expected, actual


@when("I get the live model")
def step_get_live_model(context):
    context.live_model = registry.get_live_model()


@then('the live model version is "{version}"')
def step_check_live_model_version(context, version):
    assert context.live_model is not None
    assert context.live_model["version"] == version, context.live_model


@then("there is no live model")
def step_no_live_model(context):
    assert context.live_model is None, context.live_model


@when('I promote model "{version}"')
def step_promote_model(context, version):
    context.promote_result = registry.promote(context.model_ids[version])


@when("I promote model id {model_id:d}")
def step_promote_model_id(context, model_id):
    context.error = None
    try:
        context.promote_result = registry.promote(model_id)
    except ValueError as exc:
        context.error = exc


@when('I update metrics for model "{version}" with accuracy {accuracy:f} and f1_score {f1:f}')
def step_update_metrics(context, version, accuracy, f1):
    registry.update_metrics(context.model_ids[version], accuracy=accuracy, f1_score=f1)


@then('the model "{version}" has accuracy {accuracy:f} and f1_score {f1:f}')
def step_check_metrics(context, version, accuracy, f1):
    model = registry.get_model(context.model_ids[version])
    assert model["accuracy"] == accuracy, model
    assert model["f1_score"] == f1, model


@when('I mark model "{version}" as failed with reason "{reason}"')
def step_mark_failed(context, version, reason):
    registry.mark_failed(context.model_ids[version], reason)


@then('the activity log has a "{event_type}" entry for model "{version}"')
def step_check_activity_log(context, event_type, version):
    model_id = context.model_ids[version]
    entries = registry.list_activity(model_id=model_id)
    assert any(e["event_type"] == event_type for e in entries), entries


@when("I list all activity")
def step_list_all_activity(context):
    context.activity = registry.list_activity()


@then('the activity log includes "{event_type}" entries for "{versions}"')
def step_check_activity_includes(context, event_type, versions):
    expected_ids = {context.model_ids[v.strip()] for v in versions.split(",")}
    matching_ids = {
        e["model_id"] for e in context.activity if e["event_type"] == event_type
    }
    assert expected_ids.issubset(matching_ids), context.activity


@when("I get the latest shadow model")
def step_get_latest_shadow_model(context):
    context.latest_shadow_model = registry.get_latest_shadow_model()


@then('the latest shadow model version is "{version}"')
def step_check_latest_shadow_model_version(context, version):
    assert context.latest_shadow_model is not None
    assert context.latest_shadow_model["version"] == version, context.latest_shadow_model


@then("there is no latest shadow model")
def step_no_latest_shadow_model(context):
    assert context.latest_shadow_model is None, context.latest_shadow_model


@given("the registry is empty")
def step_registry_is_empty(context):
    pass
