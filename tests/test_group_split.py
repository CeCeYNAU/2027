from mushroom_ai.data.split import group_split, validate_no_leakage
from mushroom_ai.models import Specimen


def _specimen(specimen_id, species_id):
    return Specimen(
        specimen_id=specimen_id,
        species_id=species_id,
        species_name=f"Species {species_id}",
        image_path=f"{specimen_id}.jpg",
    )


def test_group_split_never_splits_species_across_sets():
    specimens = [
        _specimen("s1-a", "sp1"),
        _specimen("s1-b", "sp1"),
        _specimen("s2-a", "sp2"),
        _specimen("s3-a", "sp3"),
        _specimen("s4-a", "sp4"),
    ]
    splits = group_split(
        specimens,
        seed=7,
        test_ratio=0.25,
        validation_ratio=0.25,
    )
    valid, message = validate_no_leakage(splits)
    assert valid, message
    for rows in splits.values():
        assert all(row.species_id for row in rows)


def test_validation_rejects_cross_split_specimen():
    train = [_specimen("shared", "sp1")]
    test = [_specimen("shared", "sp2")]
    splits = {"train": train, "validation": [], "test": test}
    valid, message = validate_no_leakage(splits)
    assert not valid
    assert "shared" in message
