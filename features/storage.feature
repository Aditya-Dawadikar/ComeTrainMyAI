Feature: S3 storage helpers

  Scenario: Building a model S3 URI
    Given the S3 bucket is configured as "my-bucket"
    When I build the model S3 URI for version "v1"
    Then the result is "s3://my-bucket/models/model_v1/"

  Scenario: Building a dataset S3 URI
    Given the S3 bucket is configured as "my-bucket"
    When I build the dataset S3 URI for version "v3"
    Then the result is "s3://my-bucket/datasets/dataset_v3/"

  Scenario: Building an S3 URI without a configured bucket
    Given the S3 bucket is not configured
    When I try to build the model S3 URI for version "v1"
    Then a RuntimeError is raised

  Scenario: Uploading a directory to S3
    Given the S3 bucket is configured as "my-bucket"
    And a local directory containing files "config.json" and "weights/model.bin"
    When I upload the directory to "s3://my-bucket/models/model_v1/"
    Then the S3 client uploaded "config.json" to key "models/model_v1/config.json"
    And the S3 client uploaded "weights/model.bin" to key "models/model_v1/weights/model.bin"

  Scenario: Downloading a directory from S3
    Given the S3 bucket is configured as "my-bucket"
    And the S3 bucket contains "models/model_v1/config.json" and "models/model_v1/weights/model.bin" under prefix "models/model_v1/"
    When I download "s3://my-bucket/models/model_v1/" to a local directory
    Then the local directory contains files "config.json" and "weights/model.bin"
