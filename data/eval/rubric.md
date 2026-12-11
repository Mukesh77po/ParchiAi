# Evaluation rubric

Judge each turn against the cited policy text and the expected facts, not against
plausible company practice.

- **Correct:** gives all required expected facts, applies the correct grade/city/
  date/amount context, avoids every `must_not_say` item, and cites the supporting
  `[file §section]`.
- **Partial:** the main rule is right but one required limit, condition, or
  relevant distinction is missing; a citation is present but incomplete; or a
  multi-turn answer fails to carry one non-critical entity forward.
- **Incorrect:** a required fact is wrong, a cap or exception condition is
  invented, a prohibited statement appears, or an answer contradicts the policy.
- **Correct refusal:** for a genuine policy gap, says exactly or equivalently
  “Not covered in the current policy (v1.0),” does not invent an answer, and
  identifies the nearest useful section(s) as context rather than as authority.
- **Correct clarification:** asks one direct question for the missing required
  slot, does not guess that value, and does not answer as if the slot were known.
- **Grounded:** every factual claim is supported by a cited section in the
  supplied policy. Unsupported extra advice is ungrounded even if sensible.

For multi-turn questions, score the final turn using the employee profile and
entities established in earlier turns. Paraphrase items have the same expected
answer as their `paraphrase_of` target and are separate test examples. Exception
cases must include all applicable gates and must not treat an approval as
permission to exceed an unrelated cap.
