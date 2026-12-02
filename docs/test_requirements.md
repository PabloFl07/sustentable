# Test quality requirements

**Applies to** column:

- **All**: any automated test, whether unit, integration or system.
- **Unit**: unit tests in `tests/core/`.
- **Integration**: tests that join the project's own modules with real infrastructure (files, disk).
- **System**: end-to-end tests of the GUI (Playwright).
- **Process**: rules for running and merging, not for the test code.

---

## Test levels and distribution

| ID | Requirement | Applies to |
|---|---|---|
| T-01 | Effort follows the pyramid: many unit tests, fewer integration tests, few system and acceptance tests | All |
| T-02 | Higher levels do not replace lower ones | All |
| T-03 | Each test is written at the lowest level that can detect its *Case* | All |
| T-04 | A failure that can be detected at a lower level is not tested at a higher one | System |
| T-05 | Unit: tests an isolated unit (typical cases, limits, invalid inputs, error paths) and simulates everything external: other modules, files, network, database, clock, randomness | Unit |
| T-06 | Integration: tests the joins between the project's own modules; only infrastructure is simulated, never the project's own code | Integration |
| T-07 | System: complete end-to-end flows with realistic data, without simulating anything | System |
| T-08 | Acceptance: checks the acceptance criteria in real usage scenarios, without simulating anything | System |
| T-09 | Non-functional tests (performance, load, robustness) are a separate category run on the complete system | System |
| T-10 | There are at least some system tests, focused on the critical flows | System |
| T-11 | No inverted pyramid: if there are many system tests, their *Case* is moved down to the lowest possible level | All |
| T-12 | A "unit" test that touches real files, network or database is simulated or moved to integration | Unit |
| T-13 | An integration test does not simulate the project's own modules | Integration |

## Common rules

| ID | Requirement | Applies to |
|---|---|---|
| T-14 | Deterministic: same inputs, same result; randomness, dates and identifiers are fixed or simulated | All |
| T-15 | Independent: no test depends on another one running first | All |
| T-16 | One test, one behavior: if it fails, the cause is clear at once | All |
| T-17 | Minimal data at lower levels; realistic data at higher levels | All |

## Documenting each test

Each test is documented in its docstring with a fixed format. If every field can be filled in, the test is well defined. If one cannot be filled in, it is a sign that the test is unnecessary or badly designed.

```
<Expected behavior, seen from outside, in one sentence.>

Case: <The specific failure this test detects.>
Affects: <Modules / functions it covers.>
How: <Scenario it runs.>
```

- **First line:** what should happen, written as observable behavior and not as implementation. It is the first thing read when the test fails.
- **Case:** the plausible failure the test is meant to detect. It is the most important field: it forces a justification for why the test exists. If no realistic *Case* can be written, the test detects nothing and is unnecessary.
- **Affects:** the code the test covers, at module or function level (not line level), so that it does not go out of date with every change. It tells where to look when the test fails and helps to spot repeated tests.
- **How:** the specific scenario: input data and steps.

Example (unit test of the split):

```python
def test_split_same_seed_same_subsets():
    """With the same dataset, percentage and seed, the split returns the same subsets.

    Case: the split does not use the seed it receives, and each run gives different rows.
    Affects: core.processing.data_split.split_dataset
    How: DataFrame of 10 rows, test 0.2, seed 42, split twice; the indices are compared.
    """
```

In system tests (Playwright), *Affects* also names the test plan case it mirrors (for example, `CP-12`), because the test does not target a specific function but a flow of the interface.

When reviewing the tests, the fields allow applying this table:

| Signal | Diagnosis | Action |
|---|---|---|
| No realistic *Case* can be written | The test detects no plausible failure | Remove |
| Same *Case* and same *Affects* in two tests | Repeated tests | Merge or parametrize |
| Same *How* with a different *Case* | May be valid (one scenario, several failures) | Review |
| *Affects* too broad | The test is imprecise: when it fails, it is unclear where to look | Split or narrow |

| ID | Requirement | Applies to |
|---|---|---|
| T-18 | Each test has a docstring with a fixed format: a first line with the expected behavior seen from outside, and the fields `Case`, `Affects` and `How` | All |
| T-19 | The first line describes observable behavior, not implementation | All |
| T-20 | `Case`: the plausible, specific failure it detects | All |
| T-21 | `Affects`: modules or functions covered, not lines | All |
| T-22 | `How`: input data and steps of the scenario | All |
| T-23 | Every field is required; in simple or parametrized tests one line per field is enough | All |
| T-24 | Review: no realistic *Case* → remove; same *Case* and *Affects* → merge or parametrize; *Affects* too broad → split | All |
| T-25 | `Affects` is reviewed in every refactor of the code it mentions | All |
| T-26 | Tests written by AI follow this format and are reviewed with the table above | All |

## Infrastructure

| ID | Requirement | Applies to |
|---|---|---|
| T-30 | All tests run with `uv run pytest` from the repository root | All |
| T-31 | Unit tests do not open the GUI | Unit |
| T-32 | Tests do not use files from the repository or from `data/` | Unit |
| T-33 | Data is defined in the test itself: few rows, known values, special cases (missing values, non-numeric columns) | Unit |
| T-34 | Any files needed are created in `tmp_path` | Unit, Integration |
| T-35 | Same result on any machine | All |
