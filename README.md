# HRfunc
HRfunc is a Python library for estimating hemodynamic response functions and neural activity from hemoglobin concentration in functional near infrared spectroscopy (fNIRS), through modeling hemodynamic response functions through the brain recorded from fNIRS signals and deconvolving neural activity. Toeplitz deconvolution with Tikhonov regularization is employed for HRF and neural activity estimation. For more guidance on using the HRfunc tool, visit www.hrfunc.org for in-depth guides and demo videos.

---

## Table of Contents

- [Features](#features)
- [Installation](#installation)
- [Desktop GUI](#desktop-gui)
- [Quickstart](#quickstart)
- [Documentation](#documentation)
- [Contributing](#contributing)
- [License](#license)

---

## Features
- ✅ HRF and neural activity estimation for fNIRS
- ✅ Estimation through Toeplitz deconvolution with Tikhonov Reg.
- ✅ Community sourced HRF estimates stored in the HRtree
- ✅ Easy-to-use API compatible with MNE
- ✅ Fast computations with NumPy + SciPy
- ✅ Supports group-level aggregation
- ✅ Neural activity estimation for block task and resting state scans
- ✅ Native desktop GUI for point-and-click workflows (v1.3.0+)

---

## Installation

You can easily install hrfunc via pip, as long as you have Python version 3.8 or higher.

```bash
pip install hrfunc
```

If you need to install Python, check out this great guide for installing it on your operating system
-> https://realpython.com/installing-python/

To install the optional desktop GUI alongside the library:

```bash
pip install hrfunc[gui]
```

---

## Desktop GUI ##

v1.3.0 ships a NiceGUI-based desktop app for researchers who prefer
point-and-click over Python. The same library powers the GUI under the
hood, so analyses produced from the GUI are equivalent to those from
the programmatic API.

Launch the GUI:

```bash
hrfunc                          # opens the welcome screen
hrfunc /path/to/study           # preloads a folder of scans
hrfunc subject_01.snirf         # preloads a single scan
```

On first launch HRfunc offers to add itself to your system menu
(Spotlight on macOS, Start menu on Windows, Activities on Linux) so
you can open it without the terminal afterward. You can also run the
install manually at any time:

```bash
hrfunc install-shortcut         # add HRfunc to your system menu
hrfunc uninstall-shortcut       # remove it
```

The workspace exposes seven tabs that mirror the analysis pipeline:

1. **Inspect** — preview channel list, 2D probe layout, and event
   annotations for the selected scan.
2. **Preprocess** — run `preprocess_fnirs` with the canonical pipeline
   (OD → SCI → bad-channel interpolation → TDDR → Beer-Lambert →
   baseline correct → bandpass) plus optional diagnostic toggles.
3. **HRFs** — estimate per-channel HRFs via toeplitz deconvolution, or
   render an SPM-style canonical reference.
4. **Activity** — deconvolve neural-activity time series from the
   preprocessed scan using either your estimated HRFs or the bundled
   canonical library.
5. **Quality** — per-scan SNR / skewness / kurtosis / SCI metrics plus
   a dataset-wide aggregate that walks the full manifest.
6. **HRtree (`/library`)** — plotly 3D scatter of the bundled
   literature HRF database, with a context filter sidebar (task, doi,
   study, demographics, stimulus, conditions) and a per-HRF detail
   pane with trace preview.
7. **Export** — saves preprocessed Raw, activity Raw, montage HRFs
   JSON, per-channel HRF PNGs, and quality metrics CSV.

A 3-pane workspace with a BIDS-aware dataset tree on the left, tabbed
analysis surface in the middle, and a manifest summary on the right.

For the full walkthrough — including installation troubleshooting,
caching behavior, scan-mismatch guards, and tab-by-tab usage — see
[docs/external/gui_guide.md](docs/external/gui_guide.md).

---

## Quickstart ##

You can estimate channel-wise hemodynamic response functions and neural activity directly within your subjects fNIRS data through the hrfunc library. The hrfunc.montage() object orchestrates these estimations through 5 steps: 

1. Prepare your fNIRS and event data
2. Initialize an HRfunc montage
3. Estimate subject-level HRFs
4. Calculate a subject-pool wide HRF distribution
5. Estimate neural activity in each subjects scans

[![Watch a tutorial video here!](https://raw.githubusercontent.com/dennys246/hrfunc-flask-app/main/static/img/hrfunc_guide_thumbnail.png)](https://www.hrfunc.org/hrfunc_guide)


## 1. Preparing Data for HRfunc ##

HRfunc leverages the MNE Python libraries standard fNIRS scan objects
to estimate HRFs and neural activity. To prepare you're data, simply
load each raw fNIRS scan through MNE and create an event impulse timeseries
representing when events occured in the scan.

```python

# - - - -  1. Prepare Your fNIRS Data - - - - #
# Load in your raw fNIRS data through the MNE library
# and append to a list of scans for easy access and iteration

# NOTE: This is just an example of how you can load your fNIRS
# data and events, in the end all you need is fNIRS data loaded
# through MNE and a list of 0's and 1's representing when events
# occured during your scan.

import mne

# - Create a List of All of Your Subject Filepaths

scan_paths = ['path/to/sub-1.snirf', 
    'path/to/another/sub_2.snirf',
    'path/to/yet/another/sub_3.snirf']

# (Optional hack) use glob to grab them all! 

from glob import glob
# Use *, **, or ? (wildcards) to define ambiguous file patterns
scan_paths = sorted(glob("path/**/sub*.snirf", recursive=True)) # and grab all your files in one pass

#  - Load Raw fNIRS Data through MNE -

raw_scans = []
for path in scan_paths: # Load through you're datatypes mne.io read call
    raw_scans.append(mne.io.read_raw_snirf(path)) # All MNE fNIRS formats will work


# - - - -  Prepare Your Events - - - - #
# Load/create a list of 0's and 1's representing when events occur
# in your fNIRS data, one value per sample. This list must be at most the
# same length as the scan. Here every scan shares the same event timing; if
# yours don't, load one list per scan

with open("task_events.txt", "r") as file:
    events = [int(line) for line in file if line.strip()]

```

## HRfunc Usage Example ##

Once you're data is loaded, you can start to estimate HRFs
and neural activity through HRfunc!

```python

# - - - - 2. Initialize an HRfunc montage - - - - #
# Pass in one of your scans into the hrf.montage() to intialize
# an HRF estimation node for each of your montages optodes.

import hrfunc as hrf

montage = hrf.montage(raw_scans[0])


# - - - - 3. Estimate Subject Level HRFs - - - - #
# Pass each of your scans and their corresponding events
# into the estimate_hrf() function to estimate subject level 
# channel-wise estimates.

for scan in raw_scans:
    montage.estimate_hrf(scan, events, duration = 30.0)


# - - - - 4. Generate a Subject-Pool HRF Distribution - - - - #
# Generate channel-wise HRF estimates across the subject pool

montage.generate_distribution()
montage.save("study_HRFs.json")


# - - - - 5. Estimate Neural Activity - - - - # 
# Use the subject-pool wide HRF estimates to estimate
# channel wise neural activity for each subject

from pathlib import Path

for path, scan in zip(scan_paths, raw_scans):
    # Keep the returned scan: the scan you pass in is not changed
    activity = montage.estimate_activity(scan)

    # None means every channel failed the signal quality check
    if activity is None:
        print(f"Skipping {path}, no usable channels")
        continue

    # Save the neural activity
    activity.save(f"neural_activity_{Path(path).stem}_raw.fif")

```

After estimating HRF's and publishing a paper detailing how your dataset was collecting you can submit you're estimated HRFs to be added to the HRtree for the wider neuroimaging community to use in their own work. For guides on uploading neural activity, visit [HRfunc.org/hrf_upload](https://www.hrfunc.org/hrf_upload)


## HRtree Usage Example ##
WARNING: The HRtree is currently very limited in the HRF's available and
you may need to estimate your own HRF's or rely on a canonical HRF for
estimating neural activity

HRfunc can only estimate HRFs from fNIRS data with events occuring during
the scan. In these situations you could skip straight to estimating neural
activity and rely on a canonical HRF.

Alternatively you could use HRFs from the HRtree that were estimated close
to your optodes, or HRFs you saved from an earlier study.

```python

import hrfunc as hrf

# - - - - Option 1: Use a Canonical HRF - - - - #
montage = hrf.montage(scan)
activity = montage.estimate_activity(scan, hrf_model = "canonical")

# - - - - Option 2: Use Nearby HRFs from the HRtree - - - - #
# Finds the closest HRF within max_distance (in meters) of each channel, and
# uses a canonical HRF for channels where none is found.
# NOTE: HRFs are matched by location only. Context such as task or age is not
# used in this search, so check that the HRtree's studies suit your data
montage = hrf.localize_hrfs(scan, max_distance = 0.01)
activity = montage.estimate_activity(scan)

```

You can also pick channels by experimental context from a montage you saved,
as long as its channels carry that context:

```python

montage = hrf.load_montage("montage_hrfs.json").branch(task = ["flanker", "gonogo"])

```

---

## Documentation ##
For more comprehensive documentation on the tool, visit www.hrfunc.org.

## Contributing ##
Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## License ##
Distributed under the BSD-3 License. See [LICENSE](LICENSE) for details.

## Citation ##
If you use `hrfunc` in your research, please cite:
