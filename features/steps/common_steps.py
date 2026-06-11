from behave import then


@then("the response status code is {status_code:d}")
def step_check_status_code(context, status_code):
    actual = context.response.status_code
    assert actual == status_code, (
        f"expected {status_code}, got {actual}: {context.response.text}"
    )
