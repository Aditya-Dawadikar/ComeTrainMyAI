import io

from behave import given, then, when
from PIL import Image


def make_png_bytes(color=(0, 255, 0), size=(8, 8)):
    image = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


@given("a prediction has been created from a valid image")
def step_create_prediction(context):
    files = {"file": ("test.png", make_png_bytes(), "image/png")}
    response = context.client.post("/predict", files=files)
    assert response.status_code == 200, response.text
    context.prediction_id = response.json()["id"]


@when('I submit feedback with correct label "{label}" and notes "{notes}"')
def step_submit_feedback(context, label, notes):
    context.response = context.client.post(
        f"/feedback/{context.prediction_id}",
        json={"correct_label": label, "notes": notes},
    )


@when('I submit feedback for prediction id {prediction_id:d} with correct label "{label}"')
def step_submit_feedback_for_id(context, prediction_id, label):
    context.response = context.client.post(
        f"/feedback/{prediction_id}", json={"correct_label": label}
    )


@then('the stored feedback shows correct label "{label}" and notes "{notes}"')
def step_check_feedback(context, label, notes):
    response = context.client.get(f"/feedback/{context.prediction_id}")
    assert response.status_code == 200, response.text
    feedback = response.json()["feedback"]
    assert feedback["correct_label"] == label, feedback
    assert feedback["notes"] == notes, feedback


@when("I list feedback filtered to has_feedback={value}")
def step_list_feedback(context, value):
    context.response = context.client.get(f"/feedback?has_feedback={value}")


@then("the response includes the created prediction id")
def step_response_includes_id(context):
    ids = [item["id"] for item in context.response.json()]
    assert context.prediction_id in ids, context.response.json()


@then("the response does not include the created prediction id")
def step_response_excludes_id(context):
    ids = [item["id"] for item in context.response.json()]
    assert context.prediction_id not in ids, context.response.json()


@when("I submit batch feedback for the created prediction id and id {other_id:d}")
def step_batch_feedback(context, other_id):
    context.other_id = other_id
    context.response = context.client.post(
        "/feedback/batch",
        json={
            "items": [
                {"id": context.prediction_id, "correct_label": "cat"},
                {"id": other_id, "correct_label": "dog"},
            ]
        },
    )


@then('the batch response shows "{status}" for the created prediction id')
def step_check_batch_status_created(context, status):
    results = {r["id"]: r["status"] for r in context.response.json()["results"]}
    assert results[context.prediction_id] == status, results


@then('the batch response shows "{status}" for id {other_id:d}')
def step_check_batch_status_other(context, status, other_id):
    results = {r["id"]: r["status"] for r in context.response.json()["results"]}
    assert results[other_id] == status, results


@when("I delete the created prediction")
def step_delete_prediction(context):
    context.response = context.client.delete(f"/feedback/{context.prediction_id}")


@when("I fetch feedback for the created prediction")
def step_fetch_feedback(context):
    context.response = context.client.get(f"/feedback/{context.prediction_id}")
