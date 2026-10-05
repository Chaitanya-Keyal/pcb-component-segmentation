"""Choose the final Exercise 2 configuration from validation results.

    python -m scripts.pick_final_seg screen    # trainer arguments of the runs each step still needs
    python -m scripts.pick_final_seg combine
    python -m scripts.pick_final_seg cv
    python -m scripts.pick_final_seg round2
    python -m scripts.pick_final_seg round2cv
    python -m scripts.pick_final_seg round3
    python -m scripts.pick_final_seg round3cv
    python -m scripts.pick_final_seg final

1. Screen: each change in CHANGES is trained once (seed 1337) on the fixed 28-board split.
2. Combine: every change that beat the baseline by at least BAND, at most one per group (the
   better one), trained together once. Skipped if fewer than two changes qualify.
3. Cross-validation: the TOP best of steps 1 and 2 by that score are trained on the 5 folds
   of data/cv_folds.json, as Model 1's close calls were: the fixed split alone once ranked
   Model 1's runner-up first.
4. Round 1's winner: the highest 5-fold mean among the configurations with all 5 folds
   (the top TOP, and any other combination of CHANGES cross-validated earlier, so no
   trained run is wasted), except that a candidate with fewer changes within BAND of it is
   preferred (a gain that small is inside the noise).
5. Round 2: settings around that winner (tunes(): learning rate halved and doubled, and a
   stronger version of each of its changes that has one), each trained once on the fixed
   split. The best, if it beats the winner there by at least BAND, gets the 5 folds, and
   replaces the winner only if its 5-fold mean is higher by at least BAND too.
6. Round 3, the last: every round-2 setting that beat the winner by BAND on the fixed split,
   together (the best learning rate only), trained once; and, if doubling the learning rate
   was among them, the same with it doubled again. The best gets the 5 folds if it beats
   the configuration in front after round 2 by BAND there, and replaces it only if its
   5-fold mean is higher by BAND too.
7. Final: the final run trains the configuration in front on every training board, stops at
   the median of its folds' best epochs and uses the mean of their thresholds. It waits
   until every run the rounds above asked for has at least been attempted.

A run that failed (no row in the log) counts as not qualifying.

Only validation numbers are read. The scores and the choice are written to
results/segmentation/final_choice.json.
"""

import argparse
import collections
import json
import pathlib
import statistics
import sys

BASELINE = "maskrcnn_v2"
CHANGES = {  # name suffix: (group, trainer settings); one change per group is combined
    "graphf": ("graph_w", ["box_only_supervision=graph_f_only"]),
    "naive": ("graph_w", ["box_only_supervision=both_naive"]),
    "rfs": ("imbalance", ["repeat_threshold=0.1"]),
    "cw": ("imbalance", ["class_weight=0.5"]),
    "jitter": ("scale", ["scale_jitter=0.25"]),
    "24ep": ("schedule", ["epochs=24"]),
}
SEED = 1337
FOLDS = 5
TOP = 2
BAND = 0.005
RESULTS = pathlib.Path("results/segmentation")


def name(changes):
    return "_".join([BASELINE, *changes])


def load(stats_path):
    """{config name: trial} on the fixed split, and {config name: {fold: trial}}."""
    split, folds = {}, collections.defaultdict(dict)
    for t in json.loads(pathlib.Path(stats_path).read_text())["trials"]:
        base, _, fold = t["config_name"].rpartition("_fold")
        if base and fold.isdigit():
            folds[base][int(fold)] = t
        elif t["seed"] == SEED:
            split[t["config_name"]] = t
    return split, folds


def score(trial):
    return trial["val_metrics"]["score"]


def screened(split):
    """{changes: fixed-split score} for the baseline and each single change run so far."""
    return {
        cs: score(split[name(cs)])
        for cs in [()] + [(c,) for c in CHANGES]
        if name(cs) in split
    }


def combined(split):
    """Per group, the best change if it beats the baseline by at least BAND."""
    scores = screened(split)
    best = {}
    for c, (group, _) in CHANGES.items():
        if (c,) not in scores:
            continue
        gain = scores[(c,)] - scores[()]
        if gain >= BAND and gain > best.get(group, (None, 0.0))[1]:
            best[group] = (c, gain)
    chosen = {c for c, _ in best.values()}
    return tuple(c for c in CHANGES if c in chosen)


def finalists(split):
    scores = screened(split)
    combo = combined(split)
    if len(combo) > 1:
        scores[combo] = score(split[name(combo)])
    return sorted(scores, key=scores.get, reverse=True)[:TOP]


def trainer_args(run_name, changes, *extra):
    sets = [x for c in changes for x in CHANGES[c][1]] + list(extra)
    return " ".join([f"--name {run_name} --seed {SEED}"] + [f"--set {x}" for x in sets])


def tunes(winner):
    """Round 2: {name suffix: trainer settings} tried on top of round 1's winner."""
    out = {"lrhalf": ["lr=0.0025"], "lrdouble": ["lr=0.01"]}
    stronger = {
        "24ep": ("36ep", "epochs=36"),
        "rfs": ("rfs02", "repeat_threshold=0.2"),
        "cw": ("cw075", "class_weight=0.75"),
        "jitter": ("jitter05", "scale_jitter=0.5"),
    }
    for c in winner:
        if c in stronger:
            key, setting = stronger[c]
            out[key] = [setting]
    return out


def round2_best(split, winner):
    """The round-2 run with the best fixed-split score, if it beats the winner by BAND."""
    runs = {
        k: split[f"{name(winner)}_{k}"]
        for k in tunes(winner)
        if f"{name(winner)}_{k}" in split
    }
    if not runs:
        return None
    key = max(runs, key=lambda k: score(runs[k]))
    return key if score(runs[key]) >= score(split[name(winner)]) + BAND else None


LR_TUNES = ("lrhalf", "lrdouble")


def round3(split, winner):
    """Round 3: {run name: trainer settings} built from round 2's runs (see the docstring)."""
    base = score(split[name(winner)])
    good = [
        k
        for k in tunes(winner)
        if f"{name(winner)}_{k}" in split
        and score(split[f"{name(winner)}_{k}"]) >= base + BAND
    ]
    lrs = [k for k in good if k in LR_TUNES]
    lr = max(lrs, key=lambda k: score(split[f"{name(winner)}_{k}"])) if lrs else None
    others = [k for k in good if k not in LR_TUNES]
    sets = {k: tunes(winner)[k] for k in others}
    out = {}
    keys = ([lr] if lr else []) + others
    if len(keys) > 1:
        lr_sets = tunes(winner)[lr] if lr else []
        out[f"{name(winner)}_{'_'.join(keys)}"] = lr_sets + [
            x for k in others for x in sets[k]
        ]
    if lr == "lrdouble":
        out[f"{name(winner)}_{'_'.join(['lrquad', *others])}"] = ["lr=0.02"] + [
            x for k in others for x in sets[k]
        ]
    return out


def attempted(run_name):
    """A run the job has started, whether or not it finished: its results folder exists."""
    return (RESULTS / f"{run_name}_s{SEED}").exists()


def best_of(split, candidates, against):
    """The candidate with the best fixed-split score, if it beats `against` by BAND."""
    done = [r for r in candidates if r in split]
    if not done:
        return None
    best = max(done, key=lambda r: score(split[r]))
    return best if score(split[best]) >= score(split[against]) + BAND else None


def after_round2(split, folds, winner):
    """(run name, extra trainer settings) of the configuration in front after round 2."""
    key = round2_best(split, winner)
    if key and len(folds[f"{name(winner)}_{key}"]) == FOLDS:
        tuned = f"{name(winner)}_{key}"
        if cv_mean(folds, tuned) >= cv_mean(folds, name(winner)) + BAND:
            return tuned, tunes(winner)[key]
    return name(winner), []


def cv_mean(folds, run_name):
    return statistics.mean(score(t) for t in folds[run_name].values())


def changes_of(run_name):
    """The CHANGES behind a configuration's name, or None if it is not one of them."""
    if run_name == BASELINE:
        return ()
    parts = run_name.removeprefix(BASELINE + "_").split("_")
    if not run_name.startswith(BASELINE + "_") or not set(parts) <= set(CHANGES):
        return None
    return tuple(c for c in CHANGES if c in parts)


def cross_validated(split, folds):
    """The top TOP, and every other combination of CHANGES with all of its folds."""
    done = {
        changes_of(n)
        for n, f in folds.items()
        if len(f) == FOLDS and changes_of(n) is not None
    }
    return list(dict.fromkeys(finalists(split) + sorted(done, key=name)))


def choose(split, folds):
    """Round 1's winner and the record of how it was chosen."""
    cv = {
        cs: [score(t) for t in folds[name(cs)].values()]
        for cs in cross_validated(split, folds)
        if len(folds[name(cs)]) == FOLDS
    }
    mean = {cs: statistics.mean(v) for cs, v in cv.items()}
    best = max(mean.values())
    winner = min(
        (cs for cs in mean if mean[cs] >= best - BAND),
        key=lambda cs: (len(cs), -mean[cs]),
    )
    runs = list(folds[name(winner)].values())
    record = {
        "rule": f"screen each change once (seed {SEED}); combine those beating the "
        f"baseline by {BAND}, one per group; {FOLDS}-fold CV for the top {TOP}; the "
        f"highest CV mean among every configuration with all {FOLDS} folds wins, fewer "
        f"changes preferred within {BAND}; round 2: "
        f"settings around the winner screened once, the best gets {FOLDS}-fold CV if "
        f"it beats the winner by {BAND} and replaces it if its CV mean does too; round 3, "
        "the last: the round-2 settings that qualified, together, at the best learning "
        "rate and, if doubling it qualified, doubled again, under the same two-step rule; "
        "the final run stops at the folds' median best epoch, with their mean t*",
        "fixed_split": {name(cs): round(s, 4) for cs, s in screened(split).items()},
        "combined": name(combined(split)),
        "cv_mean": {name(cs): round(m, 4) for cs, m in mean.items()},
        "cv_std": {name(cs): round(statistics.stdev(v), 4) for cs, v in cv.items()},
        "winner": name(winner),
        "stop_epoch": int(
            statistics.median(t["val_metrics"]["best_epoch"] for t in runs)
        ),
        "threshold": round(statistics.mean(t["threshold"] for t in runs), 2),
    }
    return winner, record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "step",
        choices=(
            "screen",
            "combine",
            "cv",
            "round2",
            "round2cv",
            "round3",
            "round3cv",
            "final",
        ),
    )
    parser.add_argument("--stats", default="segmentation_stats.json")
    args = parser.parse_args()
    split, folds = load(args.stats)

    if args.step == "screen":
        for cs in [()] + [(c,) for c in CHANGES]:
            if name(cs) not in split:
                print(trainer_args(name(cs), cs))
    elif args.step == "combine":
        combo = combined(split)
        if len(combo) > 1 and name(combo) not in split:
            print(trainer_args(name(combo), combo))
    elif args.step == "cv":
        for cs in finalists(split):
            for k in range(FOLDS):
                if k not in folds[name(cs)]:
                    print(trainer_args(name(cs), cs, f"fold={k}"))
    elif args.step == "round2":
        winner, _ = choose(split, folds)
        for key, sets in tunes(winner).items():
            if f"{name(winner)}_{key}" not in split:
                print(trainer_args(f"{name(winner)}_{key}", winner, *sets))
    elif args.step == "round2cv":
        winner, _ = choose(split, folds)
        key = round2_best(split, winner)
        if key:
            run_name = f"{name(winner)}_{key}"
            for k in range(FOLDS):
                if k not in folds[run_name]:
                    print(
                        trainer_args(run_name, winner, *tunes(winner)[key], f"fold={k}")
                    )
    elif args.step in ("round3", "round3cv"):
        winner, _ = choose(split, folds)
        candidates = round3(split, winner)
        if args.step == "round3":
            for run_name, sets in candidates.items():
                if run_name not in split:
                    print(trainer_args(run_name, winner, *sets))
        else:
            front, _ = after_round2(split, folds, winner)
            best = best_of(split, candidates, front)
            if best:
                for k in range(FOLDS):
                    if k not in folds[best]:
                        print(
                            trainer_args(best, winner, *candidates[best], f"fold={k}")
                        )
    else:
        winner, record = choose(split, folds)
        key = round2_best(split, winner)
        candidates = round3(split, winner)
        waiting = [r for r in candidates if not attempted(r)]
        for r in [f"{name(winner)}_{key}"] if key else []:
            waiting += [
                f"{r}_fold{k}" for k in range(FOLDS) if not attempted(f"{r}_fold{k}")
            ]
        front, sets = after_round2(split, folds, winner)
        best = best_of(split, candidates, front)
        if best:
            waiting += [
                f"{best}_fold{k}"
                for k in range(FOLDS)
                if not attempted(f"{best}_fold{k}")
            ]
        if waiting:
            print(f"final waits for {waiting}", file=sys.stderr)
            return
        record["round2"] = {
            f"{name(winner)}_{k}": round(score(split[f"{name(winner)}_{k}"]), 4)
            for k in tunes(winner)
            if f"{name(winner)}_{k}" in split
        }
        if key and len(folds[f"{name(winner)}_{key}"]) == FOLDS:
            record["round2_cv_mean"] = {
                n: round(cv_mean(folds, n), 4)
                for n in (name(winner), f"{name(winner)}_{key}")
            }
        record["round3"] = {
            r: round(score(split[r]), 4) for r in candidates if r in split
        }
        if best and len(folds[best]) == FOLDS:
            record["round3_cv_mean"] = {
                front: round(cv_mean(folds, front), 4),
                best: round(cv_mean(folds, best), 4),
            }
            if cv_mean(folds, best) >= cv_mean(folds, front) + BAND:
                front, sets = best, candidates[best]
        runs = list(folds[front].values())
        record.update(
            winner=front,
            stop_epoch=int(
                statistics.median(t["val_metrics"]["best_epoch"] for t in runs)
            ),
            threshold=round(statistics.mean(t["threshold"] for t in runs), 2),
        )
        (RESULTS / "final_choice.json").write_text(json.dumps(record, indent=2) + "\n")
        extra = [*sets, "final=true", f"stop_epoch={record['stop_epoch']}"]
        extra.append(f"threshold={record['threshold']}")
        print(trainer_args(f"{front}_final", winner, *extra))


if __name__ == "__main__":
    main()
