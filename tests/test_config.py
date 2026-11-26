"""Config loading: removed options and unknown keys."""

import pytest

from hr2d.config import load_config


def write_config(tmp_path, text):
    path = tmp_path / "config.yaml"
    path.write_text("star: particles.star\n" + text)
    return str(path)


@pytest.mark.parametrize(
    "text",
    [
        "reseed_empty: false\n",
        "tau2_regularization: false\n",
        "search:\n  template_smoothing: none\n",
    ],
)
def test_removed_options_still_load_at_their_current_value(tmp_path, text):
    load_config(write_config(tmp_path, text))


@pytest.mark.parametrize(
    "text",
    [
        "reseed_empty: true\n",
        "tau2_regularization: true\n",
        "search:\n  template_smoothing: tent\n",
    ],
)
def test_removed_options_refuse_their_old_behaviour(tmp_path, text):
    with pytest.raises(ValueError, match="was removed"):
        load_config(write_config(tmp_path, text))


def test_removed_option_from_the_command_line(tmp_path):
    load_config(write_config(tmp_path, ""), ["reseed_empty=false"])
    with pytest.raises(ValueError, match="outside the minibatch schedule"):
        load_config(write_config(tmp_path, ""), ["reseed_empty=true"])


def test_unknown_option_is_an_error(tmp_path):
    with pytest.raises(KeyError, match="psi_stepp"):
        load_config(write_config(tmp_path, "search:\n  psi_stepp: 6\n"))
