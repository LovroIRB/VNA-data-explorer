# VNA Data Explorer

A standalone Streamlit app for exploring VNA CSV measurements. The `data\`
folder is kept on the Windows host for reference; the app loads its active
datasets from the shared `datasets\` folder.

## Run on Windows

From PowerShell in this folder:

```powershell
uv venv .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The app opens in a browser. Use the sidebar to select datasets and the first
and second electrodes independently. The selected dataset is combined with
the selected `S1` and `S2` values to filter the plotted data. Choose graph
types and frequency range in the sidebar. The **Traces** box contains the
dataset and electrode-pair selectors. The **Download xlsx** and **Download
pdf** buttons beside the upload control save directly into the shared `xlsx\`
and `pdf\` folders without opening a browser download prompt. XLSX exports
contain selected graph data within the plotted frequency range, sorted by
frequency. PDFs contain one page for each selected graph. Both use the lowest
available numbered name (for example, `xlsx\VNA_data_00.xlsx` and
`pdf\VNA_graphs_00.pdf`); the app displays the saved path after each export.

CSV uploads have an editable legend label in the sidebar. Labels use
the form `"<dataset> <S1><S2>"`, for example `Workshop H+H-`: the app parses
the final two electrode tokens and uses the preceding text as the dataset
name. Both electrode columns start with all choices selected. New dataset
names appear in the sidebar automatically. Labels without
that ending appear as individual checkboxes in the **Datasets** section.
Re-uploading a CSV file already loaded opens a blank label field and requires a
unique label. XLSX uploads retain their contained labels and skip matching
datasets already loaded. Existing data is never replaced by an upload.
Single-trace exports with `Frequency, Formatted Data, Formatted Data` columns
are treated as S11 log magnitude and shown in the Reflection amplitude graph.
**Line colors and styles** sets a consistent color and
solid, dashed, dotted, or dash-dot style for each selected dataset across the
graphs, plus a shared style for LIPAc mode lines. LIPAc mode frequencies are
shown as vertical lines. Each graph has a visibility checkbox, an automatic
y-scaling option, and a manual y-range slider. The amplitude sliders run from
0 to -100 dB; the phase sliders run from 180 to -180 degrees. Turning off
**Auto scale** starts from the current auto-scaled range. Each line has an
adjustable width. Each color popover contains the custom picker and
recent-color square swatches together; selected colors are saved in
`settings\color_palette.json`. Choose a profile in the **Profiles** panel, then
press **Load** to apply it; changing the dropdown alone does not update the
graphs. Profile name entry and saving do not redraw the graphs. Profiles restore
dataset and S1/S2 selections, line settings, frequency range, graph visibility,
auto-scaling, and manual y-ranges. Older profiles that stored electrode pairs
are converted to independent S1/S2 selections; this can include additional
available electrode combinations. Profiles are stored in
`settings\profiles\`.
The **Axes** expander contains frequency and graph controls. **Show all**
changes only the plotted x-axis limits; the manual frequency range remains
unchanged. Exact frequency and graph y-range values can also be entered
numerically. The amplitude sliders use a nonlinear dB mapping with -10 dB at
the slider midpoint; phase ranges are in degrees. XLSX files downloaded from
the app can be uploaded to restore their datasets.

The app automatically loads CSVs from `datasets\<dataset>\<S1><S2>.csv`, such as
`datasets\Workshop\V-H-.csv`. Uploads with matching labels are saved there
without overwriting different existing files. Use **Delete data** to
permanently delete selected CSVs from `datasets\`; the host's reference `data\`
folder is not changed.

## Run with Docker on Windows 11

Install and start Docker Desktop, then open PowerShell in this folder and run:

```powershell
docker compose up --build
```

Open [http://localhost:8501](http://localhost:8501) in your browser. Press
`Ctrl+C` in PowerShell to stop the app. Run `docker compose down` to remove its
container. Docker Compose mounts the project `datasets\`, `xlsx\`, and `pdf\` folders into the app;
its CSVs load automatically and new uploads are saved there. Exports are saved
directly into the mounted `xlsx\` and `pdf\` folders. The host `data\`
reference folder is not copied into the image or changed by the app. Docker
Compose keeps saved colors and profiles in a named volume across restarts and
rebuilds. Removing that volume with `docker compose down --volumes` removes the
saved colors and profiles, but not the host `datasets\` folder.
