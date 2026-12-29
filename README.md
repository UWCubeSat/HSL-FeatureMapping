# Running coverage

From the repository root on Windows, install the test dependencies and run the suite.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
.\.venv\Scripts\python.exe -m coverage run -m unittest discover -s tests
.\.venv\Scripts\python.exe -m coverage report
.\.venv\Scripts\python.exe -m coverage html
```

The report tracks statements and branches in the root and `experimentation` Python modules. Tests, local environments, and `v1` and `v2` are excluded. Notebook cells are outside coverage.py's Python module measurement.

To check the full-coverage target, run

```powershell
.\.venv\Scripts\python.exe -m coverage report --fail-under=100
```

The suite uses local fixtures and mocks for external services and optional model inference. Real Earth Engine access and model downloads are not required for these tests. See [TEST_PLAN.md](TEST_PLAN.md) for the remaining cases.
