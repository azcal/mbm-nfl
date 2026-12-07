# Manual prop lines (4codds exports)

Drop 4codds "Export CSV" files here when the Odds API has no credits. The paper ledger
(`props_raw_ledger.py`) reads them on its next run and uses them for any player the API
pull did not price. Nothing else in the repo reads this folder.

- Use the files exactly as 4codds names them, for example
  `4codds-nfl-props-receiving-yards-2026-11-27-0810.csv`. The date and time in the name
  are read as the time the lines were taken (Alberta time).
- Only **receiving yards** and **receptions** files are used. Others are ignored.
- The newest file for each stat wins. Files more than 4 days old are ignored.
- Old files can stay. They do no harm.

## Line shopping check

`props_consensus.py` also reads the newest export here. It compares each receiving yards and
receptions price against the no-juice consensus of the books in the Odds API pull and writes
`logs/props_shop.csv`. A combined all-stats export works. Paper only.
