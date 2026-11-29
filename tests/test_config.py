import json
import pickle

import numpy as np
import pytest

from dynamical_mnist import Dynamics, generate


@pytest.mark.parametrize("kwargs", [
    {"system": "unknown"}, {"layout": "unknown"}, {"frames": 0}, {"frames": True},
    {"frames": 2.5}, {"dt": 0}, {"dt": np.nan}, {"dt": 1e100},
    {"substeps": 0}, {"burn_in": -1}, {"floor": 0}, {"floor": 1.1},
    {"frequencies": ()}, {"frequencies": (1, 2, 3, 4)}, {"frequencies": (-1,)},
    {"frequencies": (np.inf,)}, {"amplitudes": -1}, {"amplitudes": 1.1},
    {"frequencies": (1, 2, 3), "amplitudes": (1, 1)}, {"phases": np.nan},
    {"system": "lorenz", "scale": 0}, {"system": "lorenz", "scale": (1, -1, 1)},
    {"system": "lorenz", "center": (0, 0)}, {"grid": (0, 2)},
    {"system": "sinusoid", "layout": "patches"}, {"system": "local", "layout": "rgb"},
    {"frequencies": (1,), "layout": "halves"}, {"frequencies": (1, 2), "layout": "thirds"},
    {"frequencies": (1, 2), "layout": "rgb"}, {"system": "lorenz", "preset": "chaotic"},
    {"system": "rossler", "preset": "unknown"}, {"system": "lorenz", "parameters": {"a": .2}},
    {"system": "rossler", "parameters": {"rho": 28}}, {"system": "lorenz", "parameters": {"coupling": 1}},
    {"system": "lorenz", "parameters": {"sigma": np.inf}},
    {"class_parameters": {10: {"phases": 0}}}, {"class_parameters": {-1: {"phases": 0}}},
    {"class_parameters": {True: {"phases": 0}}}, {"class_parameters": {1: {"frequency": 1}}},
    {"frequencies": (1, 2), "class_parameters": {1: {"frequencies": (1, 2, 3)}}},
])
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises((ValueError, TypeError)):
        Dynamics(**kwargs)


@pytest.mark.parametrize("preset,a", [("periodic", .08), ("period2", .25), ("period4", .275), ("chaotic", .30)])
def test_rossler_presets_are_explicit_parameter_choices(preset, a):
    images, labels, initial = np.ones((1, 3, 3), np.float32), np.array([0]), np.ones((1, 3), np.float32)
    preset_sequence = generate(images, labels, Dynamics(system="rossler", preset=preset, frames=5, burn_in=0), initial_state=initial)
    manual_sequence = generate(images, labels, Dynamics(system="rossler", parameters={"a": a, "b": .3, "c": 4.9},
                               frames=5, burn_in=0), initial_state=initial)
    np.testing.assert_array_equal(preset_sequence.states, manual_sequence.states)
    # Equality checks the declared numerical setting, not a universal chaos guarantee.


def test_configuration_copies_nested_inputs_and_serializes_without_aliases():
    parameters = {"rho": 30.}
    per_class = {4: {"rho": 34.}}
    config = Dynamics(system="lorenz", parameters=parameters, class_parameters=per_class, frames=3, burn_in=0)
    encoded = config.to_dict()
    json.dumps(encoded)
    parameters["rho"] = 1.
    per_class[4]["rho"] = 2.
    encoded["parameters"]["rho"] = 3.
    images, labels = np.ones((2, 3, 3), np.float32), np.array([0, 4])
    initial = np.ones((2, 3), np.float32)
    actual = generate(images, labels, config, initial_state=initial)
    expected = generate(images, labels, Dynamics(system="lorenz", parameters={"rho": 30.},
                        class_parameters={4: {"rho": 34.}}, frames=3, burn_in=0), initial_state=initial)
    np.testing.assert_array_equal(actual.states, expected.states)
    restored_config = Dynamics(**json.loads(json.dumps(config.to_dict())))
    assert config == restored_config and hash(config) == hash(restored_config)
    assert pickle.loads(pickle.dumps(config)) == config
    restored = generate(images, labels, restored_config, initial_state=initial)
    np.testing.assert_array_equal(actual.states, restored.states)
    with pytest.raises(TypeError):
        config.class_parameters[4]["rho"] = 99.
    with pytest.raises(TypeError):
        config.parameters["rho"] = 99.


def test_equivalent_class_vector_configs_have_equal_hashes_independent_of_mapping_order():
    a = Dynamics(frequencies=(.5, 1), class_parameters={4: {"phases": .2, "amplitudes": .7}, 2: {"frequencies": .8}})
    b = Dynamics(frequencies=(.5, 1), class_parameters={2: {"frequencies": [.8, .8]}, 4: {"amplitudes": [.7, .7], "phases": [.2, .2]}})
    assert a == b and hash(a) == hash(b)


@pytest.mark.parametrize("problem", ["integer_images", "nan_images", "negative_images", "large_images", "rgb_input",
                                      "float_labels", "negative_label", "large_label", "wrong_label_count", "empty_batch"])
def test_invalid_generation_inputs_fail_before_returning_data(problem):
    images, labels = np.ones((2, 4, 4), np.float32), np.array([0, 4])
    if problem == "integer_images": images = images.astype(np.uint8)
    elif problem == "nan_images": images[0, 0, 0] = np.nan
    elif problem == "negative_images": images[0, 0, 0] = -.1
    elif problem == "large_images": images[0, 0, 0] = 1.1
    elif problem == "rgb_input": images = np.ones((2, 3, 4, 4), np.float32)
    elif problem == "float_labels": labels = labels.astype(np.float32)
    elif problem == "negative_label": labels[0] = -1
    elif problem == "large_label": labels[0] = 10
    elif problem == "wrong_label_count": labels = labels[:1]
    elif problem == "empty_batch": images, labels = images[:0], labels[:0]
    with pytest.raises((ValueError, TypeError)):
        generate(images, labels, Dynamics(frames=1))


@pytest.mark.parametrize("system,state", [
    ("sinusoid", np.zeros((1, 1), np.float32)),
    ("lorenz", np.zeros((1, 1, 3), np.float32)),
    ("rossler", np.zeros((1, 2), np.float32)),
    ("local", np.zeros((1, 3), np.float32)),
    ("lorenz", np.full((1, 3), np.nan, np.float32)),
])
def test_wrong_initial_state_is_rejected(system, state):
    with pytest.raises((ValueError, TypeError)):
        generate(np.ones((1, 4, 4), np.float32), np.array([0]), Dynamics(system=system, frames=1), initial_state=state)
