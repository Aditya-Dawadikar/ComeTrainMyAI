Feature: Model loader

  Scenario: Loading the live model bundle when no LIVE model is registered
    Given the registry is empty
    When I load the live model bundle
    Then a RuntimeError is raised

  Scenario: Loading the shadow model bundle when no SHADOW model is registered
    Given model version "v1" is registered with status "LIVE"
    When I load the shadow model bundle
    Then a RuntimeError is raised

  Scenario: Loading a registered live model downloads it when the local cache is empty
    Given model version "v1" is registered with status "LIVE"
    And the local model cache for "v1" is empty
    When I load the live model bundle
    Then the model is downloaded from S3
    And the loaded bundle name is "v1"

  Scenario: Loading a registered live model skips the download when the local cache is populated
    Given model version "v1" is registered with status "LIVE"
    And the local model cache for "v1" is populated
    When I load the live model bundle
    Then the model is not downloaded from S3
    And the loaded bundle name is "v1"
