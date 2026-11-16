# GLP-1 FAERS data

The report reads `adverse_events.csv` from version 1 of [GLP-1 Weight Loss
Drugs Master Dataset 2017–2026](https://www.kaggle.com/datasets/devtayyabsajjad/glp-1-weight-loss-drugs-master-dataset-2017-2026),
published by Tayyab Sajjad on Kaggle on April 26, 2026. Kaggle lists the
dataset as CC0; this example uses only the U.S. FDA FAERS data. The downloaded
archive and extracted files are kept in temporary storage rather than in this
repository.

To reproduce the report, extract the public version-1 archive to
`/tmp/p9beeswarm-glp1-v1`, or set `P9BEESWARM_GLP1_DIR` to the directory
containing `adverse_events.csv`. The Quarto document contains direct download
instructions and creates its sample in memory.

The source file has one row per reaction, not necessarily one row per report.
The report retains ages recorded in years from 18 through 100, removes
duplicate report IDs within each drug, and samples 120 reports per generic
name with `random_state=2026`. Before sampling, there are 5,944 eligible
liraglutide reports, 8,134 semaglutide reports, and 7,519 tirzepatide reports.
The displayed data exclude report IDs and reaction details. Equal group sizes
are intentional and do not represent reporting frequency.

FAERS reports are not a representative sample of people taking these drugs,
and a report does not establish that a drug caused an event. Reports may also
refer to the same patient or multiple drugs. The sample illustrates plot
layouts; it is not suitable for comparing drug safety or patient populations.
