
import pytest
from deployment_and_evaluation.scoring import score_response

TEST_CASES = [
    ("18", "Employees receive 18 days.", False, False, True),
    ("18", "Employees receive 180 days.", False, False, False),
    ("3", "Three working days.", False, False, True),
    ("6", "Six months.", False, False, True),
    ("31 March", "Use leave by 31\u00a0March.", False, False, True),
    ("20,000", "The bonus is INR 20000.", False, False, True),
    ("8", "Employees receive eight days.", False, False, True),
    ("30", "The notice period is 15 days.", False, False, False),
    (None, "Information unavailable.", True, True, True),
    ("18", "Information unavailable.", False, True, False),
]


def original_score(case, answer, refused):
    if case["should_refuse"]:
        return refused is True

    return (
        refused is False
        and case["expected"].lower() in answer.lower()
    )


@pytest.mark.parametrize(
    "expected, answer, should_refuse, refused, correct",
    TEST_CASES,
)
def test_improved_scoring(
    expected, answer, should_refuse, refused, correct
):
    case = {
        "expected": expected,
        "should_refuse": should_refuse,
    }

    assert score_response(case, answer, refused) == correct


def compare_evaluators():
    original_correct = 0
    improved_correct = 0

    print("\n=== EVALUATOR REGRESSION ANALYSIS ===\n")

    for i, row in enumerate(TEST_CASES, start=1):
        expected, answer, should_refuse, refused, correct = row

        case = {
            "expected": expected,
            "should_refuse": should_refuse,
        }

        before = original_score(case, answer, refused)
        after = score_response(case, answer, refused)

        original_correct += int(before == correct)
        improved_correct += int(after == correct)

        print(
            f"Case {i:02d}: "
            f"Original={'PASS' if before == correct else 'FAIL'} | "
            f"Improved={'PASS' if after == correct else 'FAIL'}"
        )

    total = len(TEST_CASES)
    before_rate = original_correct / total * 100
    after_rate = improved_correct / total * 100

    print("\n=== COMPARISON SUMMARY ===")
    print(f"Total regression cases: {total}")
    print(f"Original scorer accuracy: {before_rate:.2f}%")
    print(f"Improved scorer accuracy: {after_rate:.2f}%")
    print(f"Improvement: {after_rate - before_rate:.2f} percentage points")


if __name__ == "__main__":
    compare_evaluators()
