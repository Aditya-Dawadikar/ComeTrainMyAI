Feature: Image prediction

  Scenario: Predicting on a valid image returns live and shadow results
    Given a valid PNG image
    When I POST it to /predict
    Then the response status code is 200
    And the response has "live" and "shadow" prediction results

  Scenario: Predicting on a non-image file is rejected
    Given a plain text file
    When I POST it to /predict
    Then the response status code is 400

  Scenario: Predicting on corrupt image data is rejected
    Given a file with image content type but invalid image bytes
    When I POST it to /predict
    Then the response status code is 400
