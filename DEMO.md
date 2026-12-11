# ParchiAi demo (12 steps)

Use a reviewed corpus and approved eval freeze for any accuracy claim. If prices
are still placeholders, leave the banner visible and describe all costs as
non-reportable. The toggle compares one turn; five-turn comparisons come from
the generated report.

1. Start the API and Streamlit with the approved profile and pricing settings.
   Use the test fake only for a clearly labelled offline walkthrough.
2. Show the employee chip at L3 / Bengaluru and explain that the persona is
   intentionally hardcoded, not authenticated.
3. Enter “I’m L3, travelling to Mumbai for 3 nights.” Confirm the turn is saved
   as conversation context.
4. Ask “What is the hotel cap for an L3 in Mumbai?” Check the cited
   `[03_accommodation.md §3.2]` answer and the current-turn cost meter.
5. Ask “And meals?” Confirm Mumbai and L3 carry over and the answer cites the
   meal policy section.
6. Ask “Can I stay an extra night for the weekend?” Confirm the answer states
   the airfare-reduction condition and prior manager approval, not a flat yes.
7. Ask “What about pet travel?” Confirm a refusal says the topic is not covered
   in v1.0 and lists nearest policy sections.
8. Point out the per-turn stage bar, cache badge, escalation badge (when the
   configured router actually escalates), and placeholder-pricing notice.
9. Enable “Compare baseline ↔ optimized” for the current hotel-cap turn. Show
   the normal and shadow costs side by side; shadow does not alter the session
   or cache.
10. Ask a self-contained hotel-cap paraphrase with the same scoped persona and
    show a cache hit only if the similarity threshold is met.
11. Open the Evidence tab. Show cost-by-stage, headline values, ablations, and
    accuracy-by-type from `out/` files; unavailable values should say `TBD`.
12. Open `out/cost_report.md` and its limitations. Do not present test-fixture
    rates, FakeLLM scores, or placeholder totals as measured product results.
