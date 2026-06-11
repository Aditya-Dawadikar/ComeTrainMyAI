Feature: Feedback CRUD and batch operations

  Background:
    Given a prediction has been created from a valid image

  Scenario: Submitting feedback for an existing prediction
    When I submit feedback with correct label "golden_retriever" and notes "good catch"
    Then the response status code is 200
    And the stored feedback shows correct label "golden_retriever" and notes "good catch"

  Scenario: Submitting feedback for a non-existent prediction
    When I submit feedback for prediction id 999999 with correct label "cat"
    Then the response status code is 404

  Scenario: Listing predictions filtered by feedback status
    When I list feedback filtered to has_feedback=false
    Then the response includes the created prediction id
    When I submit feedback with correct label "golden_retriever" and notes "good catch"
    And I list feedback filtered to has_feedback=true
    Then the response includes the created prediction id
    When I list feedback filtered to has_feedback=false
    Then the response does not include the created prediction id

  Scenario: Batch feedback applies per item
    When I submit batch feedback for the created prediction id and id 999999
    Then the batch response shows "ok" for the created prediction id
    And the batch response shows "not_found" for id 999999

  Scenario: Deleting a prediction removes the record and its image
    When I delete the created prediction
    Then the response status code is 200
    When I fetch feedback for the created prediction
    Then the response status code is 404
