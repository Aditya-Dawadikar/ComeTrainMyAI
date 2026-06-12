Feature: Model registry

  Scenario: Registering a model defaults to SHADOW and logs the event
    When I register model version "v1" with no status specified
    Then the model "v1" has status "SHADOW"
    And the activity log has a "MODEL_REGISTERED" entry for model "v1"

  Scenario: Only one model may be live at a time
    Given model version "v1" is registered with status "LIVE"
    When I register model version "v2" with status "LIVE"
    Then a ValueError is raised

  Scenario: Listing models filtered by status
    Given model version "v1" is registered with status "LIVE"
    And model version "v2" is registered with status "SHADOW"
    And model version "v3" is registered with status "SHADOW"
    When I list models with status "SHADOW"
    Then the listed versions are "v2, v3"

  Scenario: Getting the live model
    Given model version "v1" is registered with status "LIVE"
    And model version "v2" is registered with status "SHADOW"
    When I get the live model
    Then the live model version is "v1"

  Scenario: Getting the live model when none exists
    Given model version "v1" is registered with status "SHADOW"
    When I get the live model
    Then there is no live model

  Scenario: Promoting a shadow model archives the previous live model
    Given model version "v1" is registered with status "LIVE"
    And model version "v2" is registered with status "SHADOW"
    When I promote model "v2"
    Then the model "v2" has status "LIVE"
    And the model "v1" has status "ARCHIVED"
    And the activity log has a "MODEL_PROMOTED" entry for model "v2"
    And the activity log has a "MODEL_ARCHIVED" entry for model "v1"

  Scenario: Promoting an already-live model is a no-op
    Given model version "v1" is registered with status "LIVE"
    When I promote model "v1"
    Then the model "v1" has status "LIVE"

  Scenario: Promoting a non-existent model raises an error
    When I promote model id 9999
    Then a ValueError is raised

  Scenario: Updating model metrics
    Given model version "v1" is registered with status "SHADOW"
    When I update metrics for model "v1" with accuracy 0.92 and f1_score 0.88
    Then the model "v1" has accuracy 0.92 and f1_score 0.88
    And the activity log has a "METRICS_UPDATED" entry for model "v1"

  Scenario: Marking a model as failed
    Given model version "v1" is registered with status "SHADOW"
    When I mark model "v1" as failed with reason "training crashed"
    Then the model "v1" has status "FAILED"
    And the activity log has a "MODEL_FAILED" entry for model "v1"

  Scenario: Listing activity across all models
    Given model version "v1" is registered with status "SHADOW"
    And model version "v2" is registered with status "SHADOW"
    When I list all activity
    Then the activity log includes "MODEL_REGISTERED" entries for "v1, v2"

  Scenario: Getting the most recently registered shadow model
    Given model version "v1" is registered with status "LIVE"
    And model version "v2" is registered with status "SHADOW"
    And model version "v3" is registered with status "SHADOW"
    When I get the latest shadow model
    Then the latest shadow model version is "v3"

  Scenario: Getting the latest shadow model when none exists
    Given model version "v1" is registered with status "LIVE"
    When I get the latest shadow model
    Then there is no latest shadow model
