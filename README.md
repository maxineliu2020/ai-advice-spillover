# When AI Advice Spills Over

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24764513.svg)](https://doi.org/10.5281/zenodo.24764513)

**Yuanyuan Liu** · CISC 670 Artificial Intelligence, Fall 2026 · Nova Southeastern University, College of
Computing, AI, and Cybersecurity · Instructor: Prof. Wei Li

## What this project does

In a published experiment, radiologists read chest X-rays and rated how likely each of 104 possible findings
was. For some reads, chosen at random, they also saw an AI tool's estimates for 15 of those findings. This
project re-analyses the public data to answer one question: **when doctors see the AI's estimates, do their
answers also change for the findings the AI said nothing about?**

The code runs every analysis from the raw public data and writes the result tables, six figures, and a results
page (`results/index.html`) that explains the findings.

## What you need

- A Windows computer with about 4 GB of free memory and 1 GB of free disk space.
- **Python 3.13** (tested with 3.13.14). Other versions may change the last digit of some p-values.
- About **30 to 40 minutes** in total: 5 minutes to set up, then 20 to 30 minutes of running with no input needed.

## Step 1. Install Python (only once per computer)

1. Go to https://www.python.org/downloads/windows/ and download the latest **Python 3.13** "Windows installer
   (64-bit)".
2. Run it. On the first screen, **tick "Add python.exe to PATH"**, then click **Install Now**.
3. Check it worked: open **PowerShell** (Start menu, type `PowerShell`) and run:

```powershell
py -3.13 --version
```

You should see `Python 3.13.x`. If PowerShell says `py` is not recognized but `python --version` shows
`Python 3.13.x` (for example, Python installed from the Microsoft Store), use `python` wherever this guide says
`py -3.13`.

## Step 2. Open PowerShell in this folder

Open this folder in File Explorer, click the address bar at the top, type `powershell`, and press Enter.
A PowerShell window opens already inside the folder.

Or open PowerShell anywhere and move into the folder, replacing the path with where you saved it (keep the
quotes if the path has spaces):

```powershell
Set-Location -LiteralPath "C:\path\to\ai-advice-spillover"
```

## Step 3. Create the Python environment and install the packages

```powershell
py -3.13 -m venv .venv
```

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

This takes 1 to 2 minutes. All package versions are fixed in `requirements.txt`.

## Step 4. Run everything

```powershell
.venv\Scripts\python.exe src\run_all.py
```

The program first checks the data, then runs the experiments one after another. It prints a line such as
`E1 done in 88s` after each part. Some parts print nothing for several minutes; that is normal. Keep the window
open and the computer awake. The last line is `total ... s`.

Steps 3 and 4 can also be done with one command:

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

## Step 5. Look at the results

```powershell
Invoke-Item results\index.html
```

| Where | What |
|---|---|
| `results/index.html` | The results page: overview, main results, figures, all tables. Opens in any browser. |
| `results/results_tables.md` | Every result number in one file (Tables 1 to 12). |
| `figures/` | The six figures as PNG files. |
| `results/*.csv`, `results/*.json` | Detailed outputs of each analysis. |

## Check your numbers

With Python 3.13 and the package versions in `requirements.txt`, these numbers in
`results/results_tables.md` should match exactly:

| What it measures | Table | Expected |
|---|---|---|
| AI-silent findings, Design 1: omnibus test | 1 | chi2 436.7, p 0.0005 |
| AI-silent findings, Design 2: omnibus test | 1 | chi2 246.4, p 0.0005 |
| Same test, shuffling whole blocks of reads (D1; D2) | 12 | chi2 297.7, p 0.0002; chi2 183.5, p 0.0005 |
| Unrelated findings (U), Design 1: mean effect | 1 | −0.00240, p 0.0005 |
| AI value on the related finding, given truth (E5a) | 6 | D1 +0.03093 (t 7.35); D2 +0.02506 (t 7.18) |
| AI error carried over (E5b) | 6 | D1 +0.01840 (t 4.56); D2 +0.01402 (t 4.59) |
| Same tests under four other truth standards (E8) | 8 | all 16 rows p 0.0005 |
| Reading time with AI (E11) | 11 | D1 +0.0301 (p 0.0030); D2 +0.0372 (p 0.0010) |
| Second dataset, dermatology (E10) | 10 | difference +0.0084, p 0.6907 |


## What each script does

| Script | Purpose |
|---|---|
| `src/run_all.py` | Entry point: checks the data, runs everything below, writes the tables, figures and results page. |
| `src/common.py` | Loads the Collab-CXR file into one row per read and one column per finding; infers which finding sits under which. |
| `src/e1_silent_spillover.py` | Main test: does showing the AI change answers on the 89 findings it does not rate? |
| `src/e1_block_permutation.py` | The main test again, shuffling whole blocks of reads, because the experiment assigned conditions in blocks. |
| `src/e2_breakdown.py` | How much spillover would overturn a published finding-by-finding display rule. |
| `src/e3_mechanism.py` | Size of the spillover and a fake-label check of the test. |
| `src/e4_dose_response.py` | Does the spillover grow with what the AI shows? |
| `src/e5_channels.py` | AI value versus image content, AI errors carried over, and the role of the screen layout. |
| `src/e8_e9_robustness.py` | Same tests under other truth standards; re-checks the published rule with spillover. |
| `src/e10_tschandl.py` | Attempted replication on a second, dermatology dataset. |
| `src/e11_e13_moderators.py` | Reading time and clicks, clinical history, accuracy incentive, early vs late rounds. |
| `src/figures.py`, `src/report_page.py` | The six figures and the results page. |

All random seeds are fixed, so every run gives the same numbers.

## Data

The data are not stored in this repository. On the first run the program downloads them into `data/` and checks
each file against the SHA-256 below; later runs reuse the checked copies. It stops if a checksum does not match.

| File | Source | SHA-256 |
|---|---|---|
| `data/data_public.txt.gz` (about 36 MB) | Collab-CXR, https://osf.io/download/g9rxd/ (DOI 10.17605/OSF.IO/Z7APQ) | `dc510cb01da6d1eaf00f12d73d987867a6985381b5abe0446eeda4ed3e52f0a9` |
| `data/tschandl/interaction.tab` | Harvard Dataverse doi:10.7910/DVN/DBW86T, file 3864681 | `3d133a9272807888780aec36f8429800e7978cfa64d8fbc4d52de51e21fc26f1` |
| `data/tschandl/test_groundtruth.tab` | Harvard Dataverse doi:10.7910/DVN/DBW86T, file 6924466 | `40ec93c1a1264586cd1a3b636b2fbc2c46c7c4c17eb5c05115939c045ffa7896` |

To download the main file yourself, save https://osf.io/download/g9rxd/ as `data\data_public.txt.gz`, then check it:

```powershell
Get-FileHash data\data_public.txt.gz -Algorithm SHA256
```

The data are not part of this repository's license and are not committed to version control. See
`THIRD_PARTY_NOTICES.md` for sources, licenses and how to cite them.

## If something goes wrong

| Message | What to do |
|---|---|
| `py` is not recognized | Python is not installed or was installed without the PATH option. Re-run the installer, choose **Modify**, and tick "Add Python to environment variables". Then close and reopen PowerShell. |
| `running scripts is disabled on this system` | Use the `powershell -ExecutionPolicy Bypass -File .\run.ps1` form shown above, or run the Step 3 and Step 4 commands one by one. |
| `data_public.txt.gz hash mismatch` or `SHA-256 mismatch` | The file is incomplete: the download was interrupted, or a cloud-sync folder (such as OneDrive) has not finished syncing it. Let the sync finish, or delete that file so the program downloads it again, then run again. |
| `download attempt ... failed` or `HTTP Error 503` | The data website is temporarily down. This only happens if the local data file is missing. Copy the file into `data\` or try again later. |
| `No module named ...` | The packages are not installed in `.venv`. Run the Step 3 install command again. |
| `MemoryError` | Close other programs. The run needs about 4 GB of free memory. |
| A font warning about Cambria | Harmless. The figures fall back to another serif font. |

To start completely fresh, delete the `.venv`, `results` and `figures` folders and repeat from Step 3.

## License

Code: MIT License, see `LICENSE`. Data and third-party code: see `THIRD_PARTY_NOTICES.md`.
