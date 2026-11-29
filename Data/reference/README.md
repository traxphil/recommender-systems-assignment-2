# Reference data (kept in git)

`hs92_atlas_classification.csv`: HS 1992 product names, sectors and natural-resource flags
as used in the Atlas of Economic Complexity (levels: section, 2digit, 4digit, 6digit).
Source: Growth Lab at Harvard University, https://github.com/cid-harvard/classifications,
file `product/HS/IntlAtlas/out/hs92_atlas.csv` (last updated July 2023).
Redistributed under the repository's BSD license, see `LICENSE_growthlab_classifications.txt`.

`country_metadata.csv`: ISO3 code, name, centroid (latitude, longitude), region, subregion and
land borders for 250 countries and territories. Extracted from `countries.json` of
https://github.com/mledoze/countries (Mohammed Le Doze, version of November 2026).
Made available under the Open Database License (ODbL), see `LICENSE_country_metadata_ODbL.txt`;
this derived file is shared under the same license.

`previous_run_task1_metrics_by_year.csv`: the Section 1 test and walk-forward metrics of the run of 29 November 2026
(125 countries with at least $1bn of exports a year, before the ideas from the literature were added), for a few
models. `assignment.ipynb` compares the current run with it on the same 125 countries (H16).
