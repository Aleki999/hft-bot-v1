# Review of 20 repositories, 25 December 2026

The latest version of each was downloaded and scanned **without running it**. The scan covered source files for:
hidden or encoded code, code run at install time, stolen-data destinations, wallet and key theft, shell commands,
unsafe file loading, leaked keys, compiled programs and invisible characters. Everything it flagged outside tests
and examples was looked at, and PyPI was checked for known vulnerabilities.

**No sign of deliberate malware was found in any of them. Two should still not be run: Qbot and MetaGPT.**

This is a scan, not a full audit: these projects hold tens of thousands of files, compiled programs can't be read
this way, some very large files were skipped, and the packages they depend on weren't reviewed.

| Repository | Licence | Safety | What was done with it |
|---|---|---|---|
| pandas | BSD-3 | Clean | **Used** already: tables and time series. |
| SciPy | BSD-3 | Clean | **Used** already: option maths and statistics. |
| binance-public-data | None given | Clean | **Used** the idea: every download is now checked against Binance's checksum. With no licence, no code was copied. |
| CatBoost | Apache-2.0 | Clean | **Tested** as a filter and as a trader. Not adopted. |
| mlforecast | Apache-2.0 | Clean | **Tested**: supplies the lag features. Not adopted. |
| tsfresh | MIT | Clean; don't open its sample pickle file | **Tested**: automatic features. Not adopted. |
| Time-Series-Library | MIT | Clean; loads model files in a way that can run code, so only load your own | **Tested** DLinear, its simplest model, rewritten without PyTorch. Not adopted. The larger networks need far more data than two coins give. |
| finta | LGPL-3 | Clean, but no updates since 2022, and some functions call a pandas method that no longer exists | **Tested** three of its indicators, rewritten from public formulas. Not adopted. |
| FinancePy | GPL-3 | Clean; don't open its sample pickle files | **Used as an outside check** of the option maths. Not included, because GPL would then cover this repository. |
| coinbase-advanced-py | Apache-2.0 | Clean | Not yet. Its public price feed covers the exact contracts the bot trades, which would test the biggest assumption in these results. |
| pybit | MIT | Clean | Left out: a client for Bybit, not for the broker used here. |
| FinanceDataReader | MIT | Clean | Left out: mostly Korean and US share prices. |
| Gymnasium | MIT | Clean | Left out: for training agents by trial and error, which overfits badly on one price history. |
| Keras | Apache-2.0 | Clean | Left out: same reason as the larger networks. |
| Google ADK | Apache-2.0 | Clean | Left out: see below. |
| Haystack | Apache-2.0 | Clean; sends usage statistics unless HAYSTACK_TELEMETRY_ENABLED is False | Left out: see below. |
| gpt-researcher | Apache-2.0 | Caution: downloads PDFs without checking the site's certificate | Left out: see below. |
| CAMEL | Apache-2.0 | Caution: its tools run shell commands and code written by a language model | Left out: see below. |
| MetaGPT | MIT | **Avoid**: runs code written by a language model, and PyPI lists 4 known vulnerabilities with no fixed version | Left out. |
| Qbot | MIT, with GPL parts | **Avoid**: see below | Left out. |

## Why Qbot should not be run

- It ships programs with no source to check, including a 35 MB `base.exe` that it runs with your broker password.
- It has someone's GitHub access token written into the code.
- One of its screens loads pages from a bare, unencrypted internet address.

## Why the language-model frameworks were left out

Google ADK, Haystack, gpt-researcher, CAMEL and MetaGPT build assistants around a language model. This bot's
decisions are fixed rules, which is what makes them testable: a language model can't be backtested on years it has
already read about. Several of these frameworks also run commands the model writes, on the machine that would hold
the broker login.
