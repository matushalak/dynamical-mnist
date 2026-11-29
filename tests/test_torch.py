import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dynamical_mnist import Dynamics, generate as generate_numpy
from dynamical_mnist.torch import DynamicalMNIST, generate


def test_every_layout_and_system_matches_numpy_with_fixed_initial_state(templates, generation_case):
    images, labels = templates
    config, state = generation_case
    initial_copy = None if state is None else state.copy()
    expected = generate_numpy(images, labels, config, initial_state=state)
    actual = generate(torch.from_numpy(images), torch.from_numpy(labels), config,
                      initial_state=None if state is None else torch.from_numpy(state))
    for name in ("frames", "states", "observations", "gains", "times", "labels"):
        tensor = getattr(actual, name)
        assert isinstance(tensor, torch.Tensor)
        assert tensor.device.type == "cpu"
        np.testing.assert_allclose(tensor.detach().numpy(), getattr(expected, name), atol=2e-5, rtol=2e-5)
    assert actual.frames.dtype == actual.states.dtype == actual.gains.dtype == torch.float32
    if state is not None:
        np.testing.assert_array_equal(state, initial_copy)


@pytest.mark.parametrize("system", ["sinusoid", "lorenz", "rossler", "local", "hierarchical",
                                    "vanderpol", "fitzhugh_nagumo", "torus"])
def test_seed_reproducibility_without_global_rng_mutation(templates, system):
    images, labels = map(torch.from_numpy, templates)
    config = Dynamics(system=system, frames=1, burn_in=0, grid=(2, 2))
    torch.manual_seed(41)
    expected_random = torch.rand(4)
    torch.manual_seed(41)
    a, b = generate(images, labels, config, seed=17), generate(images, labels, config, seed=17)
    torch.testing.assert_close(a.frames, b.frames, rtol=0, atol=0)
    torch.testing.assert_close(a.states, b.states, rtol=0, atol=0)
    torch.testing.assert_close(torch.rand(4), expected_random, rtol=0, atol=0)
    assert a.frames.shape == (3, 1, 1, 8, 8)


def test_template_gradient_equals_the_rendered_unit_template(templates):
    images = torch.from_numpy(templates[0]).clone().requires_grad_()
    labels = torch.from_numpy(templates[1])
    config = Dynamics(system="lorenz", layout="rgb", frames=4, burn_in=1)
    state = torch.tensor([[1., -2., 13.]]).repeat(3, 1)
    generate(images, labels, config, initial_state=state).frames.sum().backward()
    expected = generate(torch.ones_like(images), labels, config, initial_state=state).frames.sum(dim=(1, 2))
    torch.testing.assert_close(images.grad, expected, atol=2e-6, rtol=1e-6)
    assert torch.all(images.grad > 0)


@pytest.mark.parametrize("system", ["lorenz", "rossler", "vanderpol", "fitzhugh_nagumo", "torus"])
def test_initial_state_autograd_matches_finite_difference(templates, system):
    images, labels = map(torch.from_numpy, templates)
    two_dimensional = system in {"vanderpol", "fitzhugh_nagumo"}
    config = Dynamics(system=system, layout="halves" if two_dimensional else "thirds", frames=4, burn_in=2)
    initial = [[1., -.5]] if two_dimensional or system == "torus" else [[1., -.5, 2.]]
    state = torch.tensor(initial).repeat(3, 1).requires_grad_()
    def objective(initial):
        result = generate(images, labels, config, initial_state=initial)
        return result.frames.mean() + .1*result.states[:, -1, 0].sum()
    gradient = torch.autograd.grad(objective(state), state)[0]
    step = 2e-3
    plus, minus = state.detach().clone(), state.detach().clone()
    plus[0, 0] += step
    minus[0, 0] -= step
    finite_difference = (objective(plus)-objective(minus))/(2*step)
    torch.testing.assert_close(gradient[0, 0], finite_difference, atol=2e-4, rtol=5e-3)
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0


def test_dataset_is_order_independent_and_dataloader_stacks_states_and_gains(templates):
    images, labels = templates
    config = Dynamics(system="local", frames=3, burn_in=1, grid=(2, 2))
    dataset = DynamicalMNIST(images, labels, config, seed=17)
    saved = [dataset[i] for i in range(len(dataset))]
    for index in reversed(range(len(dataset))):
        for key in ("frames", "states", "observations", "gains", "label", "times"):
            torch.testing.assert_close(dataset[index][key], saved[index][key], rtol=0, atol=0)
    batch = next(iter(torch.utils.data.DataLoader(dataset, batch_size=3)))
    assert batch["frames"].shape == (3, 3, 1, 8, 8)
    assert batch["states"].shape == (3, 3, 4, 3)
    assert batch["gains"].shape == (3, 3, 4)
    assert batch["observations"].shape == (3, 3, 4)
    np.testing.assert_array_equal(batch["label"].numpy(), labels)
    torch.testing.assert_close(dataset[-1]["frames"], saved[-1]["frames"], rtol=0, atol=0)
    with pytest.raises(IndexError):
        dataset[len(dataset)]


def test_eager_invalid_inputs_and_divergent_states_are_rejected():
    images, labels = torch.ones((1, 3, 3)), torch.tensor([0])
    with pytest.raises(ValueError):
        generate(images*2, labels)
    with pytest.raises(TypeError):
        generate(images, labels.float())
    with pytest.raises(ValueError):
        generate(images, labels, Dynamics(system="rossler"), initial_state=torch.full((1, 3), float("nan")))
    with pytest.raises(FloatingPointError):
        generate(images, labels, Dynamics(system="lorenz", parameters={"rho": 1e30}, frames=3, burn_in=0),
                 initial_state=torch.ones((1, 3)))


def test_class_rotated_states_observations_and_gains_match_numpy(templates, rotated_case):
    images, labels = templates
    config, initial = rotated_case
    expected = generate_numpy(images, labels, config, initial_state=initial)
    actual = generate(torch.from_numpy(images), torch.from_numpy(labels), config, initial_state=initial)
    for field in ("states", "observations", "gains", "frames"):
        np.testing.assert_allclose(getattr(actual, field).detach().numpy(), getattr(expected, field), atol=2e-5, rtol=2e-5)
    assert torch.all(actual.frames >= 0) and torch.all(actual.frames <= 1)


def test_rotation_chain_is_differentiable_and_dataset_exposes_observations(templates):
    images, labels = map(torch.from_numpy, templates)
    config = Dynamics(system="vanderpol", layout="halves", frames=3, burn_in=2,
                      class_rotations="random", rotation_seed=4)
    initial = torch.tensor([[.7, -.3]]).repeat(3, 1).requires_grad_()
    objective = lambda state: generate(images, labels, config, initial_state=state).frames.mean()
    derivative = torch.autograd.grad(objective(initial), initial)[0]
    plus, minus = initial.detach().clone(), initial.detach().clone()
    plus[1, 0] += .002
    minus[1, 0] -= .002
    numerical = (objective(plus)-objective(minus))/.004
    torch.testing.assert_close(derivative[1, 0], numerical, atol=2e-5, rtol=.01)
    dataset = DynamicalMNIST(images, labels, config, seed=12)
    batch = next(iter(torch.utils.data.DataLoader(dataset, batch_size=3)))
    assert batch["states"].shape == batch["observations"].shape == (3, 3, 2)
    assert not torch.equal(batch["states"], batch["observations"])
