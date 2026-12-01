from brainrecon.openneuro import select

KEYS = [
    ("ds/sub-01/ses-a/anat/x_inplaneT2.nii.gz", 5),
    ("ds/sub-01/ses-a/func/r1_bold.json", 1),
    ("ds/sub-01/ses-a/func/r1_bold.nii.gz", 100),
    ("ds/sub-01/ses-a/func/r1_events.tsv", 2),
    ("ds/sub-01/ses-a/func/r2_bold.json", 1),
    ("ds/sub-01/ses-a/func/r2_bold.nii.gz", 100),
    ("ds/sub-01/ses-a/func/r2_events.tsv", 2),
]


def test_select_functional_files_only():
    assert len(select(KEYS, None, False)) == 6


def test_select_caps_runs_and_skips_nifti():
    picked = [k for k, _ in select(KEYS, 1, True)]
    assert picked == ["ds/sub-01/ses-a/func/r1_bold.json", "ds/sub-01/ses-a/func/r1_events.tsv"]
