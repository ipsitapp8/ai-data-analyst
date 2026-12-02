"""Plain-English investigation of a dataset, with or without dates.

    catalog   what the dataset holds: roles, metrics, dimensions, dates, what can and cannot be analysed
    planner   a question in ordinary English -> a validated plan, a focused clarification, or "not answerable"
    study     one investigation in progress: what was computed, found, tested and left open
    groups    group comparisons, rankings, segments, controlled and stratified differences, interactions
    drivers   which columns are associated with an outcome, alone and together
    relations how two columns move together, including paired measurements and Simpson reversals
    describe  distributions, unusual records, contributions to a total, single aggregates
    quality   whether the data can be trusted
    temporal  analyses of a series over time (trend, change point, seasonality, spikes)
    cohorts   cohort retention and funnels, when identifiers / stages exist
    hypotheses  candidate explanations proposed by a model, validated and tested in code
    engine    runs a plan and assembles one report
    reference headline figures recomputed independently from the file

Comparisons between two periods stay in `app.investigator`; statistical methods stay in `app.stats`. No module
here lets a model produce a number: a model may only propose what to test.
"""
