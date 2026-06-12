Feature: Registry seeder script

  Background:
    Given the S3 bucket is configured as "test-bucket"

  Scenario: Seeding an empty registry registers the default LIVE and SHADOW models
    Given the registry is empty
    When I run the registry seeder
    Then the registry has a "LIVE" model with version "v1"
    And the registry has a "SHADOW" model with version "v2"
    And the seeder uploaded 2 model directories to S3

  Scenario: Seeding a registry that already has a LIVE model is a no-op
    Given model version "v0" is registered with status "LIVE"
    When I run the registry seeder
    Then the seeder uploaded 0 model directories to S3
    And the registry has a "LIVE" model with version "v0"
