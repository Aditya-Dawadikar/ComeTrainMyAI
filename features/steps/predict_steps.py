import io

from behave import given, then, when
from PIL import Image


def make_png_bytes(color=(255, 0, 0), size=(8, 8)):
    image = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


@given("a valid PNG image")
def step_valid_png(context):
    context.upload_files = {"file": ("test.png", make_png_bytes(), "image/png")}


@given("a plain text file")
def step_text_file(context):
    context.upload_files = {"file": ("test.txt", b"hello world", "text/plain")}


@given("a file with image content type but invalid image bytes")
def step_corrupt_image(context):
    context.upload_files = {"file": ("test.png", b"not a real image", "image/png")}


@when("I POST it to /predict")
def step_post_predict(context):
    context.response = context.client.post("/predict", files=context.upload_files)


@then('the response has "live" and "shadow" prediction results')
def step_check_predict_body(context):
    body = context.response.json()
    for key in ("id", "live", "shadow"):
        assert key in body, f"missing '{key}' in response: {body}"
    for side in ("live", "shadow"):
        for field in ("class", "confidence", "model"):
            assert field in body[side], f"missing '{field}' in {side}: {body[side]}"
    context.prediction_id = body["id"]
