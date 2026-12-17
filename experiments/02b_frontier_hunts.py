"""Frontier probes with independent nested tuning and null-locked permutation tests."""

from phonebooth import io
from phonebooth.discovery import BASE, dt, save, setup
from phonebooth.frontier import defensive, offensive
from phonebooth.micro import audit


def main():
    db, people, _tracks, reps = setup()
    io.clean_snaps(db, require_pass_result=False)
    results = defensive(db, people, reps)
    results["ol"] = offensive(db, people)

    results["micro"] = audit(db, dt(people), BASE)
    results["protocol"] = {
        "permutations": 1000,
        "seed": 2027,
        "controls": BASE,
        "test_statistic": "LOCO delta milli-nats with nested control penalty shared across paired fits. Within-class row permutations.",
        "prediction_statistic": "LOCO delta milli-nats with separately tuned penalties.",
        "micro": "Player means on still-live snaps at each landmark. No play-level model fitted.",
        "availability": "Active games out of 17 per elapsed season through 2025.",
        "peak": "Fractional logistic loss on observed probabilities. Squared error uses the observed second moment.",
    }
    save(results, "02b_frontier_hunts")


if __name__ == "__main__":
    main()
