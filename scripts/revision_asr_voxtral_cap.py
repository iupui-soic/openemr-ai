"""
Which Voxtral Mini 3B transcripts stop before the end of the recording, before and after the
token limit was raised, and what the WER of every model is on the recordings where they do not.

voxtral_mini_wer.py generated at most 2,048 new tokens per recording when the first PriMock57
and Fareez transcripts were made. A long consultation needs more, so those transcripts ended
before the recording did. Those first transcripts are not in the tree (git history, commit
d2583b2). The stored outputs were written while they were in
openemr_whisper_wer/results/superseded/, and the before-and-after columns are only written
when they are put back there. The
transcripts in openemr_whisper_wer/results/ are from the rerun of 2026-12-06 with the limit
scaled to the length of the recording (about 8 tokens per second of audio).

A transcript is counted as incomplete when the last TAIL_WORDS or more words of the reference
have no matching word in it, in the word alignment that the WER is computed from, or when it
ends in one word repeated LOOP_WORDS or more times. The same count is printed for Groq Whisper
v3 Turbo on the same audio, as a check that the rule does not flag transcripts that are complete.

Outputs, in rag_models/results/revision/:
  asr_voxtral_cap_files.csv    one row per Voxtral transcript: reference and transcript length,
                               unmatched reference words at the end, the flag, and the same
                               for the superseded transcript with the WER of both
  asr_voxtral_cap_subset.csv   WER of every model on the recordings whose Voxtral transcript is complete

Run: python scripts/revision_asr_voxtral_cap.py --repo . > rag_models/results/revision/asr_voxtral_cap_output.txt
Needs the same packages as revision_asr_normalized_wer.py. About 1 minute.
"""
import argparse
import os
import sys

import jiwer
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from revision_asr_normalized_wer import (CORRUPT, DATASETS, NAMES, TAG, basic, completed,  # noqa: E402
                                         edits_and_words, normalized)

TAIL_WORDS = 20
LOOP_WORDS = 50


def final_run(hyp):
    """Length of the run of one repeated word that the transcript ends with."""
    words = hyp.split()
    n = 0
    for w in reversed(words):
        if w != words[-1]:
            break
        n += 1
    return n


def unmatched_tail(ref, hyp):
    """Number of reference words after the last reference word that the transcript matches."""
    ref_words = ref.split()
    if not hyp.strip():
        return len(ref_words)
    out = jiwer.process_words(ref, hyp)
    last = 0
    for chunk in out.alignments[0]:
        if chunk.type == "equal":
            last = max(last, chunk.ref_end_idx)
    return len(ref_words) - last


def load(res, ds, key, path=None):
    d = completed(pd.read_csv(path or f"{res}/{ds}-{key}.csv"))
    if ds == "fareez":
        d = d[~d.name.isin(CORRUPT)].copy()
        d["ground_truth"] = [TAG.sub(" ", str(t)) for t in d.ground_truth]
    return d.set_index("name")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    a = ap.parse_args()
    repo = a.repo.rstrip("/")
    res = f"{repo}/openemr_whisper_wer/results"
    out = f"{repo}/rag_models/results/revision"
    pd.set_option("display.width", 200)

    file_rows, subset_rows = [], []
    for ds, ds_name in DATASETS.items():
        vox = load(res, ds, "voxtral-mini")
        groq = load(res, ds, "groq")
        old_path = f"{res}/superseded/{ds}-voxtral-mini-2048-tokens.csv"
        old = load(res, ds, "voxtral-mini", old_path) if os.path.exists(old_path) else None
        flags = {}
        for name, r in vox.iterrows():
            ref, hyp = basic(r.ground_truth), basic(r.transcript)
            tail = unmatched_tail(ref, hyp)
            g_tail = (unmatched_tail(basic(groq.loc[name].ground_truth), basic(groq.loc[name].transcript))
                      if name in groq.index else np.nan)
            loop = final_run(hyp)
            flags[name] = tail >= TAIL_WORDS or loop >= LOOP_WORDS
            e, k = edits_and_words(ref, hyp)
            row = dict(dataset=ds, name=name, ref_words=len(ref.split()),
                       voxtral_words=len(hyp.split()), voxtral_unmatched_tail=tail,
                       voxtral_final_repeat=loop,
                       groq_unmatched_tail=g_tail, voxtral_incomplete=flags[name],
                       voxtral_wer_basic=round(100 * e / k, 2))
            if old is not None and name in old.index:
                o_ref, o_hyp = basic(old.loc[name].ground_truth), basic(old.loc[name].transcript)
                o_tail, o_loop = unmatched_tail(o_ref, o_hyp), final_run(o_hyp)
                e, k = edits_and_words(o_ref, o_hyp)
                row.update(superseded_words=len(o_hyp.split()), superseded_unmatched_tail=o_tail,
                           superseded_final_repeat=o_loop,
                           superseded_incomplete=o_tail >= TAIL_WORDS or o_loop >= LOOP_WORDS,
                           superseded_wer_basic=round(100 * e / k, 2),
                           transcript_unchanged=o_hyp == hyp)
            file_rows.append(row)
        F = pd.DataFrame([r for r in file_rows if r["dataset"] == ds])
        n_bad = int(F.voxtral_incomplete.sum())
        print(f"\n{'=' * 100}\n{ds_name}: {n_bad} of {len(F)} Voxtral transcripts are incomplete "
              f"({int((F.voxtral_unmatched_tail >= TAIL_WORDS).sum())} where the last {TAIL_WORDS} or more "
              f"reference words have no match, {int(((F.voxtral_final_repeat >= LOOP_WORDS) & (F.voxtral_unmatched_tail < TAIL_WORDS)).sum())} "
              f"more that end in a repeated word)\n{'=' * 100}")
        print(f"Groq Whisper v3 Turbo transcripts flagged by the same rule: "
              f"{int((F.groq_unmatched_tail >= TAIL_WORDS).sum())} of {int(F.groq_unmatched_tail.notna().sum())}")
        bad = F[F.voxtral_incomplete]
        if len(bad):
            print("Incomplete transcripts:")
            print(bad[["name", "ref_words", "voxtral_words", "voxtral_unmatched_tail", "voxtral_final_repeat",
                       "voxtral_wer_basic"]].to_string(index=False))
        print(f"WER, case and punctuation removed, all {len(F)} recordings: mean {F.voxtral_wer_basic.mean():.2f}, "
              f"median {F.voxtral_wer_basic.median():.2f}"
              + (f"; without the {n_bad} incomplete: mean {F[~F.voxtral_incomplete].voxtral_wer_basic.mean():.2f}" if n_bad else ""))

        if "superseded_incomplete" in F:
            was = F[F.superseded_incomplete == True]  # noqa: E712
            rest = F[F.superseded_incomplete == False]  # noqa: E712
            print(f"\nAgainst the superseded transcripts (limit of 2,048 new tokens):")
            print(f"  incomplete then: {len(was)} of {len(F)}. Of those, complete now: {int((~was.voxtral_incomplete).sum())}")
            print(f"  WER on those {len(was)} recordings: mean {was.superseded_wer_basic.mean():.2f} then, "
                  f"{was.voxtral_wer_basic.mean():.2f} now "
                  f"({int((was.voxtral_wer_basic < was.superseded_wer_basic).sum())} lower, "
                  f"{int((was.voxtral_wer_basic > was.superseded_wer_basic).sum())} higher); "
                  f"mean words {was.superseded_words.mean():.0f} then, {was.voxtral_words.mean():.0f} now")
            changed = rest[rest.transcript_unchanged == False]  # noqa: E712
            print(f"  of the {len(rest)} complete then, word for word the same now: {len(rest) - len(changed)}"
                  + (f"; the other {len(changed)} gained {', '.join(str(int(a - b)) for a, b in zip(changed.voxtral_words, changed.superseded_words))} words"
                     if len(changed) else ""))
            print(f"  WER over all {len(F)} recordings: mean {F.superseded_wer_basic.mean():.2f} then, {F.voxtral_wer_basic.mean():.2f} now; "
                  f"median {F.superseded_wer_basic.median():.2f} then, {F.voxtral_wer_basic.median():.2f} now")

        if not n_bad:
            print("\nEvery Voxtral transcript is complete, so there is no subset table for this dataset.")
            continue
        keep = [n for n, f in flags.items() if not f]
        for key, label in NAMES.items():
            d = load(res, ds, key)
            names = [n for n in keep if n in d.index]
            wb, wn = [], []
            for n in names:
                r = d.loc[n]
                e, k = edits_and_words(basic(r.ground_truth), basic(r.transcript)); wb.append(e / k)
                e, k = edits_and_words(normalized(r.ground_truth), normalized(r.transcript)); wn.append(e / k)
            subset_rows.append(dict(dataset=ds, model=label, files=len(names),
                                    wer_basic=round(100 * float(np.mean(wb)), 2),
                                    wer_norm=round(100 * float(np.mean(wn)), 2)))
        S = pd.DataFrame([r for r in subset_rows if r["dataset"] == ds])
        S["rank_basic"] = S.wer_basic.rank(method="min").astype(int)
        S["rank_norm"] = S.wer_norm.rank(method="min").astype(int)
        for r, rb, rn in zip([r for r in subset_rows if r["dataset"] == ds], S.rank_basic, S.rank_norm):
            r["rank_basic"], r["rank_norm"] = int(rb), int(rn)
        print(f"\nWER (%) on the {len(keep)} recordings whose Voxtral transcript is complete. A model that did not\n"
              f"complete every one of them is scored on those it did (see the files column).")
        print(S.drop(columns="dataset").sort_values("wer_norm").to_string(index=False))

    pd.DataFrame(file_rows).to_csv(f"{out}/asr_voxtral_cap_files.csv", index=False)
    pd.DataFrame(subset_rows).to_csv(f"{out}/asr_voxtral_cap_subset.csv", index=False)
    print("\nSaved asr_voxtral_cap_files.csv and asr_voxtral_cap_subset.csv in rag_models/results/revision/")


if __name__ == "__main__":
    main()
