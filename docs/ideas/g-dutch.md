# Dutch accent and code-switching (w/s3-g-dutch)

Candidate keys for a Dutch speaker dictating English, Dutch, and mixed code talk.
No model is loaded. The rules are `data/lexicon/dutch_accent_rules.json`, applied by
`contextvoice.lexicon.dutch_accent`.

## What is modeled

- **th-stopping.** `th` → `d`/`t` (`the`→`de`, `thread`→`tread`/`dread`).
- **Final devoicing.** `b d g v z` → `p t k f s` (`node`→`note`, `load`→`loat`, `bug`→`buk`).
- **w/v.** Dutch /ʋ/ between English v and w (`view`→`wiew`, `vite`→`wite`/`wide`, `server`→`serwer`).
- **Guttural g.** Initial `g`→`ch`/`gh`/`h`, final `g`→`ch` (`git`→`chit`, `log`→`loch`).
- **Vowels.** Short trap `a`→`e`, short kit `i`→`ie`; long `oo`→`oe`, `ee`→`ie`, silent-e lengthening (`branch`→`brench`, `git`→`giet`, `loop`→`loep`, `state`→`steet`, `code`→`coat`).
- **Dutch ASR spelling.** Dutch orthography for an English term inside a Dutch sentence (`commit`→`kommit`, `push`→`poesj`, `schema`→`skema`, `query`→`kwerie`, `queue`→`kjoe`, `branch`→`bransj`).
- **Code-switch inflection.** Allowlisted dev verbs only: `committen`, `gecommit`, `puschen`, `gepusht`, `gedeployed`, `pullen`, `mergen`, `fixen`, `refactoren`, plus `useState-hook`.

## API

```python
accent_variants("thread")               # tread, dread, ...
accent_index_keys("the")                # drops Dutch words such as de
normalize_dutch_inflection("gecommit")  # commit
normalize_dutch_inflection("geven")     # None
normalize_dutch_inflection("commit")    # None, already the stem
```

`normalize_dutch_inflection` matches an explicit paradigm, not a bare `-en` / `ge-` rule.
Real Dutch (`geven`, `werken`, `merken`, `komen`, `nood`, `hoek`, `klonen`) returns `None`.
Loan inflections on the verb list (`fixen`, `pullen`) are intentional.

`accent_variants` still shows collisions (`the`→`de`, `hook`→`hoek`, `git`→`giet`) so the
mishearing is visible. `accent_index_keys` removes `index_blocklist` before those strings
become reverse keys.

## Plug-in for w/s3-c-spoken

That branch adds `spoken_forms`, `SoundAlikeIndex`, and `sound_distance` under
`contextvoice.lexicon`. Those modules are not on this branch. After both land, expand
forms before the index slices them:

```python
from contextvoice.lexicon.dutch_accent import expand_for_sound_index
from contextvoice.lexicon.spoken import spoken_forms

forms = expand_for_sound_index(spoken_forms(term))[:max_forms]
```

Use the same wrapper in `sound_distance` before `_pair_distance`. A corrector that sees
`gepusht` should take the stem `push` and look that up, instead of rewriting the token
into English `pushed`.

## Tests

```powershell
$env:PYTHONPATH="C:\Users\senni\contextvoice-wt\s3-g-dutch\src"
& D:\contextvoice-data\venv\Scripts\python.exe -m pytest tests/lexicon_dutch -q --basetemp D:\contextvoice-data\tmp\s3-g-dutch-pytest
```
