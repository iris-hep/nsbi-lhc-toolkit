"""Region/sample applicability of NormFactors and Systematics in WorkspaceBuilder."""
from types import SimpleNamespace

import pytest

from nsbi_common_utils.workspace_builder import WorkspaceBuilder


def make_builder(config_dict):
    builder = WorkspaceBuilder.__new__(WorkspaceBuilder)
    builder.config = SimpleNamespace(config=config_dict)
    builder.config_dict = config_dict
    # stand in for the histogramming step: report which systematic was applied
    builder.normplusshape_modifiers = (
        lambda dataset, region, sample, syst, nominal, fit: [syst["Name"]]
    )
    return builder


def normfactor_names(config, region, sample):
    return [m["name"] for m in make_builder(config).normfactor_modifiers(region, sample)]


def syst_names(config, region, sample):
    return make_builder(config).sys_modifiers(
        None, {"Name": region}, {"Name": sample}, None
    )


@pytest.mark.parametrize("block, names", [
    ("NormFactors", normfactor_names),
    ("Systematics", syst_names),
])
class TestApplicability:
    def entry(self, block, **kw):
        base = {"Name": "x"}
        if block == "Systematics":
            base.update(Type="NormPlusShape", Up={}, Dn={})
        base.update(kw)
        return {block: [base]}

    def test_unset_samples_applies_to_all_samples(self, block, names):
        config = self.entry(block)
        assert names(config, "SR", "htautau") == ["x"]
        assert names(config, "SR", "ztautau") == ["x"]

    def test_listed_samples(self, block, names):
        config = self.entry(block, Samples=["htautau", "ttbar"])
        assert names(config, "SR", "htautau") == ["x"]
        assert names(config, "SR", "ztautau") == []

    def test_single_sample_string_is_exact_match(self, block, names):
        config = self.entry(block, Samples="htautau")
        assert names(config, "SR", "htautau") == ["x"]
        assert names(config, "SR", "tautau") == []

    def test_regions_restriction(self, block, names):
        config = self.entry(block, Regions=["CR"], Samples="htautau")
        assert names(config, "CR", "htautau") == ["x"]
        assert names(config, "SR", "htautau") == []

    def test_single_region_string_is_exact_match(self, block, names):
        config = self.entry(block, Regions="SR_high")
        assert names(config, "SR_high", "htautau") == ["x"]
        assert names(config, "SR", "htautau") == []


def test_unsupported_systematic_type_still_raises():
    config = {"Systematics": [{"Name": "x", "Type": "Norm", "Up": {}, "Dn": {}}]}
    with pytest.raises(NotImplementedError):
        syst_names(config, "SR", "htautau")
