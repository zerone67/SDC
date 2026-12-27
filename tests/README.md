# Tests

From the repository root, run `python -m unittest discover -s tests -v`.

The tests cover WeatherBench zero initialization, gradient flow and aggregation, together with validation of the SWE cache manifest. They use synthetic inputs and do not require datasets or checkpoints. Full training and dataset preparation are outside their scope.
