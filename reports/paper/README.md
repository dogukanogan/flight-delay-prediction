# IEEE report draft

Issue #15. The source is IEEEtran conference format (two columns), pending confirmation of instructor requirements. The separate official proposal and instructor-specific templates were not found in the available checkout or relevant local files; the project blueprint, overview, written specifications and Issue #15 request were used. The document uses aggregate 2022 evidence and explicit pending-final fields.

## Build

From the repository root:

    python reports/paper/score_families.py --artifacts artifacts --processed data/processed
    python reports/paper/generate_tables.py
    python reports/paper/generate_figures.py --artifacts artifacts --processed data/processed
    cd reports/paper
    tectonic main.tex

`score_families.py` writes `reports/holdout-2023/families.json` (post hoc: all three families on 2023; needs the run artifacts and data). `generate_tables.py` reads only committed files (`reports/holdout-2023/` and `frozen/`). `generate_figures.py` also needs the ignored run artifacts and processed data, so its figures and tables are committed. Alternatively to Tectonic, with TeX Live:

    latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

Rebuild and commit `main.pdf` after changing the text.

## Open items

Marked in the text with `[Pending: ...]`: SHAP on the frozen Set C and Set D models, and the dashboard with those models. Confirm the instructor's page limit, template and author formatting.

## Bibliography verification

Cross-checked paper titles, publication venue/year and authors against the following reliable records. DOI or official proceedings links appear in references.bib. Optional page ranges are omitted where not confirmed.

- Rebollo and Balakrishnan: MIT Open Scholarship, [2014 article and DOI](https://dspace.mit.edu/entities/publication/22abdfa1-acdc-428b-beec-36f0643099e4), vol. 44, pp. 231–241.
- Choi, Kim, Briceno and Mavris: [IEEE DASC paper](https://ieeexplore.ieee.org/abstract/document/7777956/) and archived author PDF, DOI 10.1109/DASC.2016.7777956. IEEE full metadata was inaccessible on direct open; the paper header and searchable conference listing supplied author and venue information.
- Chen and Guestrin: [KDD 2016 paper](https://www.kdd.org/kdd2016/papers/files/rfp0697-chenAemb.pdf), DOI 10.1145/2939672.2939785.
- Ke et al.: [NeurIPS 2017 LightGBM](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html).
- Prokhorenkova et al.: [NeurIPS 2018 CatBoost](https://proceedings.neurips.cc/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html).
- Lundberg and Lee: [NeurIPS 2017 SHAP](https://papers.nips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html).
- Saito and Rehmsmeier: [PLOS ONE, 2015](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0118432).
- Akiba et al.: [Optuna paper record](https://arxiv.org/abs/1907.10902), accepted KDD 2019.
- [Kaggle dataset listing](https://www.kaggle.com/datasets/patrickzel/flight-delay-and-cancellation-dataset-2019-2023) title/URL verified. Detailed page metadata did not render; author, version and license wording are from the audited repository documentation. Recheck license description before redistribution.
- [BTS Reporting Carrier On-Time Performance fields](https://www.transtats.bts.gov/Fields.asp?gnoyr_VQ=FGJ).
- [Arimancy dataset](https://huggingface.co/datasets/Arimancy/bts-flights-weather), [license and source credits](https://huggingface.co/datasets/Arimancy/bts-flights-weather/blob/main/LICENSE.txt), [NOAA ISD](https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database), [OPM holidays](https://www.opm.gov/policy-data-oversight/pay-leave/federal-holidays/).
- [FAA ASPM](https://www.aspm.faa.gov/), [OPSNET](https://www.aspm.faa.gov/opsnet/sys/main.asp), [aircraft registry download](https://www.faa.gov/licenses_certificates/aircraft_certification/aircraft_registry/releasable_aircraft_download/index.cfm). These are cited as optional sources only.

## Remaining before final report

1. Confirm original proposal, instructor template, title and author/affiliation formatting. Doğukan reviews the data and processing sections.
2. Close the freeze review; obtain matching final model/score archives and approved one-time evaluation. Replace the prominent pending fields and synchronize abstract, tables, figures, limitations, and conclusions.
3. Use the real diagnostic and SHAP CLI outputs and verified subgroup/uncertainty tables. Remeasure inference, explanation and frozen replay.
4. Align the editable slide outline in ../presentation/OUTLINE.md with the final results and delivery guidelines. The expanded checklist is ../../docs/PROPOSAL_TRACEABILITY.md.
